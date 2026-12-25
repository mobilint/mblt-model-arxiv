"""Extract only validated regular image/mask members, then publish atomically."""

import argparse
import hashlib
import re
import shutil
import tarfile
import tempfile
from pathlib import Path

from workflow import replace

from dataloader import validation_samples

ARCHIVE_SHA256 = "e14f763270cf193d0b5f74b169f44157a4b0c6efa708f4dd0ff78ee691763bcb"


def run(argv):
    parser = argparse.ArgumentParser(prog="python prepare.py")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    digest = hashlib.sha256()
    with args.archive.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Not the pinned official VOC2012 trainval archive")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="voc2012-", dir=args.out.parent) as scratch:
        staging = Path(scratch) / "eval"
        staging.mkdir()
        with tarfile.open(args.archive) as archive:

            def read_member(name):
                member = archive.getmember("VOCdevkit/VOC2012/" + name)
                if not member.isfile():
                    raise ValueError(f"Not a regular archive member: {name}")
                return archive.extractfile(member)

            with read_member("ImageSets/Segmentation/val.txt") as stream:
                listing = stream.read()
            ids = listing.decode().split()
            if (
                len(ids) != 1449
                or len(set(ids)) != 1449
                or any(re.fullmatch(r"[A-Za-z0-9_]+", key) is None for key in ids)
            ):
                raise ValueError("Invalid official validation list")
            for key in ids:
                for folder, suffix in [
                    ("JPEGImages", ".jpg"),
                    ("SegmentationClass", ".png"),
                ]:
                    name = f"{folder}/{key}{suffix}"
                    target = staging / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with read_member(name) as source, target.open("xb") as output:
                        shutil.copyfileobj(source, output)
            target = staging / "ImageSets/Segmentation/val.txt"
            target.parent.mkdir(parents=True)
            target.write_bytes(listing)
        validation_samples(staging)
        replace(staging, args.out)
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(run(sys.argv[1:]))
