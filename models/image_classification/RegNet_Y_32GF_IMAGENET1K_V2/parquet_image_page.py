"""Read one indexed Parquet image page without reading its full column chunk."""

from __future__ import annotations

import io
import struct
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from thrift.protocol.TCompactProtocol import TCompactProtocol


def _read_int_fields(
    protocol: TCompactProtocol,
    keys: set[int],
    structs: dict[int, set[int]] | None = None,
) -> dict:
    from thrift.Thrift import TType

    fields = {}
    protocol.readStructBegin()
    while True:
        _, wire_type, field = protocol.readFieldBegin()
        if wire_type == TType.STOP:
            break
        if field in keys and wire_type == TType.I32:
            fields[field] = protocol.readI32()
        elif structs and field in structs and wire_type == TType.STRUCT:
            fields[field] = _read_int_fields(protocol, structs[field])
        else:
            protocol.skip(wire_type)
        protocol.readFieldEnd()
    protocol.readStructEnd()
    return fields


def read_page_header_fields(stream) -> dict:
    """Read a compact PageHeader, leaving the stream at its encoded body."""
    from thrift.protocol.TCompactProtocol import TCompactProtocol
    from thrift.Thrift import TType
    from thrift.transport.TTransport import TFileObjectTransport

    class _ParquetProtocol(TCompactProtocol):
        def skip(self, wire_type):
            if wire_type == TType.STRING:
                self.readBinary()  # Parquet statistics are bytes, not UTF-8 strings.
            else:
                super().skip(wire_type)

    protocol = _ParquetProtocol(TFileObjectTransport(stream))
    return _read_int_fields(protocol, {1, 2, 3}, {5: {1, 2}, 7: {1}, 8: {1, 3, 4}})


def _page_header(page: bytes) -> tuple[int, dict, int]:
    stream = io.BytesIO(page)
    fields = read_page_header_fields(stream)
    header_bytes = stream.tell()
    if fields[3] != len(page) - header_bytes:
        raise ValueError("Indexed Parquet page size differs from its header")
    return fields[1], fields, header_bytes


def _write_fields(protocol: TCompactProtocol, fields: tuple) -> None:
    from thrift.Thrift import TType

    protocol.writeStructBegin("")
    for field, wire_type, value in fields:
        protocol.writeFieldBegin("", wire_type, field)
        if wire_type == TType.I32:
            protocol.writeI32(value)
        elif wire_type == TType.I64:
            protocol.writeI64(value)
        elif wire_type == TType.STRING:
            protocol.writeString(value)
        elif wire_type == TType.STRUCT:
            _write_fields(protocol, value)
        elif wire_type == TType.LIST:
            element_type, elements = value
            protocol.writeListBegin(element_type, len(elements))
            for element in elements:
                if element_type == TType.STRUCT:
                    _write_fields(protocol, element)
                elif element_type == TType.I32:
                    protocol.writeI32(element)
                elif element_type == TType.STRING:
                    protocol.writeString(element)
                else:
                    raise ValueError("Unsupported Parquet compact list type")
            protocol.writeListEnd()
        else:
            raise ValueError("Unsupported Parquet compact field type")
        protocol.writeFieldEnd()
    protocol.writeFieldStop()
    protocol.writeStructEnd()


def read_indexed_snappy_image_page(
    data_page: bytes, page_rows: int, read_dictionary: Callable[[], bytes]
) -> tuple[bytes, ...]:
    """Present an indexed optional image.bytes page to Arrow with a one-column footer."""
    import pyarrow.parquet
    from thrift.protocol.TCompactProtocol import TCompactProtocol
    from thrift.Thrift import TType
    from thrift.transport.TTransport import TMemoryBuffer

    page_type, header, header_size = _page_header(data_page)
    if page_type == 0:  # DATA_PAGE
        rows, encoding = header[5][1], header[5][2]
    elif page_type == 3:  # DATA_PAGE_V2
        rows, encoding = header[8][1], header[8][4]
    else:
        raise ValueError("Offset index did not select a Parquet data page")
    if rows != page_rows or encoding not in {0, 2, 8}:
        raise ValueError("Unsupported Parquet image page encoding or row count")

    dictionary = b""
    uncompressed_bytes = header[2] + header_size
    if encoding in {2, 8}:  # PLAIN_DICTIONARY or RLE_DICTIONARY
        dictionary = read_dictionary()
        dictionary_type, dictionary_header, dictionary_header_size = _page_header(
            dictionary
        )
        if dictionary_type != 2 or dictionary_header[7][1] <= 0:
            raise ValueError("Invalid Parquet image dictionary page")
        uncompressed_bytes += dictionary_header[2] + dictionary_header_size

    # Reuse Arrow for level/encoding decoding. Only the enclosing Parquet metadata
    # is reconstructed; the compressed Parquet dictionary and data are unchanged.
    i32, i64, string, sequence, nested = (
        TType.I32,
        TType.I64,
        TType.STRING,
        TType.LIST,
        TType.STRUCT,
    )
    fields = (
        ((4, string, "schema"), (5, i32, 1)),
        ((3, i32, 1), (4, string, "image"), (5, i32, 1)),
        ((1, i32, 6), (3, i32, 1), (4, string, "bytes")),  # BYTE_ARRAY
    )
    column_size = len(dictionary) + len(data_page)
    metadata = (
        (1, i32, 6),
        (2, sequence, (i32, (0, 3, encoding))),
        (3, sequence, (string, ("image", "bytes"))),
        (4, i32, 1),  # SNAPPY
        (5, i64, page_rows),
        (6, i64, uncompressed_bytes),
        (7, i64, column_size),
        (9, i64, 4 + len(dictionary)),
    )
    if dictionary:
        metadata += ((11, i64, 4),)
    column = ((2, i64, 4), (3, nested, metadata))
    row_group = (
        (1, sequence, (nested, (column,))),
        (2, i64, uncompressed_bytes),
        (3, i64, page_rows),
    )
    footer = TMemoryBuffer()
    _write_fields(
        TCompactProtocol(footer),
        (
            (1, i32, 2),
            (2, sequence, (nested, fields)),
            (3, i64, page_rows),
            (4, sequence, (nested, (row_group,))),
        ),
    )
    footer_bytes = footer.getvalue()
    parquet_bytes = (
        b"PAR1"
        + dictionary
        + data_page
        + footer_bytes
        + struct.pack("<I4s", len(footer_bytes), b"PAR1")
    )
    with pyarrow.parquet.ParquetFile(io.BytesIO(parquet_bytes)) as parquet:
        table = parquet.read_row_group(0, use_threads=False)
        values = tuple(
            row["bytes"] if isinstance(row, dict) else None
            for row in table.column(0).to_pylist()
        )
    if len(values) != page_rows or any(
        not isinstance(value, bytes) for value in values
    ):
        raise ValueError("Parquet image page contains invalid or missing image bytes")
    return values
