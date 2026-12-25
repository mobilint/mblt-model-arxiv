"""timm network export forms that qbcompiler keeps on the NPU (timm 1.0.14, Torch 2.7.1).

Imported by exporter.py only after its checkpoint is verified. It builds the timm network
without downloading, loads the checkpoint state strictly, applies timm's deploy
reparameterization where the network has training branches, and replaces modules whose
traced form qbcompiler would place on CPU with numerically equivalent constant-operand
forms. Every replacement is chosen by module type, so a network without such modules is
exported as timm defines it.
"""

from __future__ import annotations

import timm
import torch
from timm.layers.bottleneck_attn import PosEmbedRel
from timm.layers.lambda_layer import LambdaLayer
from timm.layers.padding import get_same_padding
from timm.layers.pos_embed_rel import RelPosBiasTf
from timm.layers.std_conv import (
    ScaledStdConv2d,
    ScaledStdConv2dSame,
    StdConv2d,
    StdConv2dSame,
)
from timm.models.mobilevit import MobileVitV2Block
from timm.models.mvitv2 import MultiScaleAttention, reshape_post_pool, reshape_pre_pool
from timm.utils.model import reparameterize_model

IMAGENET_CLASS_COUNT = 1000
REPARAMETERIZING_METHODS = ("fuse", "reparameterize", "switch_to_deploy")


def _absolute_position_table(relative: torch.Tensor) -> torch.Tensor:
    """Map a (2n-1, d) relative table to (n, n, d) with [i, j] = relative[j - i + n - 1]."""
    size = (relative.shape[0] + 1) // 2
    positions = torch.arange(size)
    return relative[positions[None, :] - positions[:, None] + size - 1]


class PosEmbedRelAsMaskedMatMul(torch.nn.Module):
    """timm `PosEmbedRel` as `((q @ table) * mask) @ scatter` with constant operands.

    `PosEmbedRel` skews relative logits with pad-flatten-slice and tiles them with a 5-D
    expand; qbcompiler 1.4 places those ops on CPU, and `mblt_compile` keeps only the
    largest NPU subgraph, which then ends inside the first attention block. Here `table`
    holds every absolute height and width offset, `mask` keeps the block of the query's
    own row y and column x, and `scatter` adds both terms into key position y' * W + x'.
    """

    def __init__(self, source: PosEmbedRel):
        super().__init__()
        self.height, self.width = source.height, source.width
        height_table = _absolute_position_table(source.height_rel.detach())
        width_table = _absolute_position_table(source.width_rel.detach())
        query_rows = torch.arange(self.height * self.width) // self.width
        query_columns = torch.arange(self.height * self.width) % self.width
        rows, columns = torch.arange(self.height), torch.arange(self.width)
        self.register_buffer(
            "offset_table",
            torch.cat(
                [height_table.flatten(0, 1), width_table.flatten(0, 1)]
            ).T.contiguous(),
        )
        self.register_buffer(
            "query_block_mask",
            torch.cat(
                [
                    query_rows[:, None] == rows.repeat_interleave(self.height)[None],
                    query_columns[:, None]
                    == columns.repeat_interleave(self.width)[None],
                ],
                dim=1,
            ).float(),
        )
        self.register_buffer(
            "key_scatter",
            torch.cat(
                [
                    rows.repeat(self.height)[:, None] == query_rows[None],
                    columns.repeat(self.width)[:, None] == query_columns[None],
                ]
            ).float(),
        )

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        return ((q @ self.offset_table) * self.query_block_mask) @ self.key_scatter


class LambdaLayerAsMaskedMatMul(torch.nn.Module):
    """timm relative-position `LambdaLayer` with constant position lambdas and no head broadcast.

    timm gathers a (M, M, K) embedding, expands it into 5-D matmuls, and multiplies `q`
    against lambdas shared across heads; qbcompiler 1.4 places both on CPU. Here
    `position_table @ v` holds every query position's (K, V) lambda as rows i * K + k,
    `(q @ query_tile) * query_block_mask` keeps only the query's own K-block, and the
    heads are folded into rows so every MatMul has matching batch dimensions.
    """

    def __init__(self, source: LambdaLayer):
        super().__init__()
        self.qkv, self.norm_q, self.norm_v, self.pool = (
            source.qkv,
            source.norm_q,
            source.norm_v,
            source.pool,
        )
        self.num_heads, self.dim_qk, self.dim_v = (
            source.num_heads,
            source.dim_qk,
            source.dim_v,
        )
        embedding = source.pos_emb.detach()[
            source.rel_pos_indices[0], source.rel_pos_indices[1]
        ]
        positions = embedding.shape[0]
        self.register_buffer(
            "position_table",
            embedding.permute(0, 2, 1).reshape(positions * self.dim_qk, positions),
        )
        self.register_buffer("query_tile", torch.eye(self.dim_qk).repeat(1, positions))
        self.register_buffer(
            "query_block_mask",
            torch.eye(positions).repeat_interleave(self.dim_qk, dim=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        positions = height * width
        q, k, v = torch.split(
            self.qkv(x),
            [self.num_heads * self.dim_qk, self.dim_qk, self.dim_v],
            dim=1,
        )
        q = self.norm_q(q).reshape(batch, self.num_heads, self.dim_qk, positions)
        q = q.transpose(-1, -2)
        v = self.norm_v(v).reshape(batch, self.dim_v, positions).transpose(-1, -2)
        k = torch.softmax(k.reshape(batch, self.dim_qk, positions), dim=-1)
        rows = (batch, self.num_heads * positions)
        query_blocks = ((q @ self.query_tile) * self.query_block_mask).reshape(
            *rows, positions * self.dim_qk
        )
        out = q.reshape(*rows, self.dim_qk) @ (k @ v) + query_blocks @ (
            self.position_table @ v
        )
        out = out.reshape(batch, self.num_heads, positions, self.dim_v)
        return self.pool(out.transpose(-1, -2).reshape(batch, channels, height, width))


class RelPosBiasTfAsConstant(torch.nn.Module):
    """timm `RelPosBiasTf` with its einsum-reindexed bias stored as one constant.

    The two one-hot einsums depend only on weights, but qbcompiler 1.4 neither folds
    nor places Einsum on the NPU, which splits every attention block off to CPU.
    """

    def __init__(self, source: RelPosBiasTf):
        super().__init__()
        self.register_buffer("bias", source.get_bias().detach().clone())

    def forward(self, attn: torch.Tensor, shared_rel_pos=None) -> torch.Tensor:
        return attn + self.bias


def _relative_offset_table(
    relative: torch.Tensor, query_size: int, key_size: int
) -> torch.Tensor:
    """timm MViTv2 `cal_rel_pos_type` gather: (query_size, key_size, d), scaled when sizes differ."""
    query_ratio = max(key_size / query_size, 1.0)
    key_ratio = max(query_size / key_size, 1.0)
    distance = (
        torch.arange(query_size)[:, None] * query_ratio
        - torch.arange(key_size)[None] * key_ratio
        + (key_size - 1) * key_ratio
    )
    return relative.detach()[distance.long()]


class MultiScaleAttentionAsMaskedMatMul(torch.nn.Module):
    """timm MViTv2 `MultiScaleAttention` with its relative logits as constant-operand matmuls.

    `cal_rel_pos_type` gathers per-row tables into einsums and writes the 6-D broadcast sum
    back with a slice assignment; qbcompiler 1.4 places those on CPU. Here
    `(q @ offset_table) * query_block_mask` keeps each query's own row and column block,
    `block_sum` folds each block to (k_h + k_w) logits, and `key_scatter` adds them into
    key position y' * k_w + x'. Splitting `block_sum` from `key_scatter` keeps the extra
    MACs well below a single (q_h * k_h + q_w * k_w, k_h * k_w) scatter.
    """

    def __init__(self, source: MultiScaleAttention, feat_size: list[int]):
        super().__init__()
        if source.has_cls_token or source.rel_pos_type != "spatial":
            raise ValueError("only spatial relative position without a cls token")
        self.qkv, self.proj = source.qkv, source.proj
        self.pool_q, self.pool_k, self.pool_v = (
            source.pool_q,
            source.pool_k,
            source.pool_v,
        )
        self.norm_q, self.norm_k, self.norm_v = (
            source.norm_q,
            source.norm_k,
            source.norm_v,
        )
        self.num_heads, self.scale = source.num_heads, source.scale
        self.dim_out, self.residual_pooling = source.dim_out, source.residual_pooling
        self.query_size = self._pooled_size(source.pool_q, feat_size)
        (query_h, query_w), (key_h, key_w) = (
            self.query_size,
            self._pooled_size(source.pool_k, feat_size),
        )
        query_rows = torch.arange(query_h * query_w) // query_w
        query_columns = torch.arange(query_h * query_w) % query_w
        key_positions = torch.arange(key_h * key_w)
        self.register_buffer(
            "offset_table",
            torch.cat(
                [
                    _relative_offset_table(source.rel_pos_h, query_h, key_h).flatten(
                        0, 1
                    ),
                    _relative_offset_table(source.rel_pos_w, query_w, key_w).flatten(
                        0, 1
                    ),
                ]
            ).T.contiguous(),
        )
        self.register_buffer(
            "query_block_mask",
            torch.cat(
                [
                    query_rows[:, None]
                    == torch.arange(query_h).repeat_interleave(key_h)[None],
                    query_columns[:, None]
                    == torch.arange(query_w).repeat_interleave(key_w)[None],
                ],
                dim=1,
            ).float(),
        )
        self.register_buffer(
            "block_sum",
            torch.block_diag(
                torch.eye(key_h).repeat(query_h, 1), torch.eye(key_w).repeat(query_w, 1)
            ),
        )
        self.register_buffer(
            "key_scatter",
            torch.cat(
                [
                    torch.arange(key_h)[:, None] == key_positions[None] // key_w,
                    torch.arange(key_w)[:, None] == key_positions[None] % key_w,
                ]
            ).float(),
        )

    @staticmethod
    def _pooled_size(pool, feat_size: list[int]) -> list[int]:
        if pool is None:
            return list(feat_size)
        probe = torch.zeros(1, getattr(pool, "in_channels", 1), *feat_size)
        return list(pool(probe).shape[-2:])

    def _pool(self, x, pool, norm, feat_size):
        if pool is not None:
            x, _ = reshape_pre_pool(x, feat_size, has_cls_token=False)
            x, _ = reshape_post_pool(pool(x), self.num_heads)
        return x if norm is None else norm(x)

    def forward(self, x: torch.Tensor, feat_size: list[int]):
        batch, tokens, _ = x.shape
        q, k, v = (
            self.qkv(x)
            .reshape(batch, tokens, 3, self.num_heads, -1)
            .permute(2, 0, 3, 1, 4)
            .unbind(dim=0)
        )
        q = self._pool(q, self.pool_q, self.norm_q, feat_size)
        k = self._pool(k, self.pool_k, self.norm_k, feat_size)
        v = self._pool(v, self.pool_v, self.norm_v, feat_size)
        relative = (q @ self.offset_table) * self.query_block_mask
        attn = (q * self.scale) @ k.transpose(-2, -1) + (
            relative @ self.block_sum
        ) @ self.key_scatter
        x = attn.softmax(dim=-1) @ v
        if self.residual_pooling:
            x = x + q
        return self.proj(
            x.transpose(1, 2).reshape(batch, -1, self.dim_out)
        ), self.query_size


def _attention_feat_sizes(
    network: torch.nn.Module, input_size: tuple[int, int]
) -> dict[torch.nn.Module, list[int]]:
    attentions = [m for m in network.modules() if isinstance(m, MultiScaleAttention)]
    if not attentions:
        return {}
    feat_sizes = {}

    def record_feat_size(module, args) -> None:
        feat_sizes[module] = list(args[1])

    hooks = [m.register_forward_pre_hook(record_feat_size) for m in attentions]
    try:
        with torch.no_grad():
            network(torch.zeros(1, 3, *input_size))
    finally:
        for hook in hooks:
            hook.remove()
    return feat_sizes


def replace_relative_position_logits(
    network: torch.nn.Module, input_size: tuple[int, int]
) -> None:
    feat_sizes = _attention_feat_sizes(network, input_size)
    for name, module in list(network.named_modules()):
        if isinstance(module, MultiScaleAttention):
            replacement = MultiScaleAttentionAsMaskedMatMul(module, feat_sizes[module])
        elif isinstance(module, PosEmbedRel):
            replacement = PosEmbedRelAsMaskedMatMul(module)
        elif isinstance(module, LambdaLayer) and module.pos_emb is not None:
            replacement = LambdaLayerAsMaskedMatMul(module)
        elif isinstance(module, RelPosBiasTf):
            replacement = RelPosBiasTfAsConstant(module)
        else:
            continue
        parent_name, _, child_name = name.rpartition(".")
        setattr(network.get_submodule(parent_name), child_name, replacement)


SCALED_STD_CONVS = (ScaledStdConv2d, ScaledStdConv2dSame)
STANDARDIZED_CONVS = (*SCALED_STD_CONVS, StdConv2d, StdConv2dSame)
StandardizedConv = ScaledStdConv2d | ScaledStdConv2dSame | StdConv2d | StdConv2dSame


def _standardized_weight(conv: StandardizedConv) -> torch.Tensor:
    return torch.nn.functional.batch_norm(
        conv.weight.reshape(1, conv.out_channels, -1),
        None,
        None,
        weight=(conv.gain * conv.scale).view(-1)
        if isinstance(conv, SCALED_STD_CONVS)
        else None,
        training=True,
        momentum=0.0,
        eps=conv.eps,
    ).reshape_as(conv.weight)


def _plain_conv(conv: StandardizedConv, input_size: tuple[int, int]) -> torch.nn.Module:
    """Return a Conv2d with the standardized weight and ``pad_same`` widths for ``input_size``."""
    if conv.padding_mode != "zeros":
        raise ValueError(f"cannot fold padding_mode={conv.padding_mode!r} convolution")
    pad_h, pad_w = (
        get_same_padding(size, kernel, stride, dilation)
        if getattr(conv, "same_pad", False)
        else 0
        for size, kernel, stride, dilation in zip(
            input_size, conv.kernel_size, conv.stride, conv.dilation
        )
    )
    top, left = pad_h // 2, pad_w // 2
    bottom, right = pad_h - top, pad_w - left
    symmetric = top == bottom and left == right
    plain = torch.nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=(top, left) if symmetric and pad_h + pad_w else conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
    )
    plain.weight.copy_(_standardized_weight(conv))
    if conv.bias is not None:
        plain.bias.copy_(conv.bias)
    if symmetric:
        return plain
    return torch.nn.Sequential(torch.nn.ZeroPad2d((left, right, top, bottom)), plain)


@torch.no_grad()
def fold_weight_standardization(
    network: torch.nn.Module, input_size: tuple[int, int]
) -> None:
    """Replace each eval-mode (Scaled)StdConv2d(Same) with its constant-weight Conv2d.

    The export otherwise keeps a train-mode BatchNormalization over every weight, and
    ``pad_same`` widths computed from activation shapes. One probe forward at the pinned
    evaluation size records each convolution's input size, which fixes those widths.
    """
    names = {
        module: name
        for name, module in network.named_modules()
        if isinstance(module, STANDARDIZED_CONVS)
    }
    if not names:
        return
    input_sizes = {}

    def record_input_size(module, args) -> None:
        input_sizes[module] = tuple(args[0].shape[-2:])

    hooks = [module.register_forward_pre_hook(record_input_size) for module in names]
    try:
        network(torch.zeros(1, 3, *input_size))
    finally:
        for hook in hooks:
            hook.remove()
    for module, name in names.items():
        parent_name, _, child_name = name.rpartition(".")
        setattr(
            network.get_submodule(parent_name),
            child_name,
            _plain_conv(module, input_sizes[module]),
        )


def drop_saved_non_persistent_buffers(network, state: dict, timm_name: str) -> dict:
    """Drop checkpoint copies of buffers timm rebuilds and excludes from its state_dict.

    Swin Hub checkpoints still carry `attn_mask` (and v1 `relative_position_index`),
    which timm registers with persistent=False; timm's own loader filters them out.
    A copy is dropped only when it equals the rebuilt buffer, so strict loading
    still rejects every other unexpected or differing key.
    """
    persistent = set(network.state_dict())
    buffers = dict(network.named_buffers())
    saved = [key for key in state if key not in persistent and key in buffers]
    differing = [key for key in saved if not torch.equal(state[key], buffers[key])]
    if differing:
        raise ValueError(
            f"{timm_name} checkpoint non-persistent buffers differ from the network: {differing}"
        )
    return {key: value for key, value in state.items() if key not in saved}


def unfold_mobilevitv2_patches_by_reshape(network) -> None:
    """Export MobileViTv2 patch unfold/fold as reshape+permute instead of im2col+pixel_shuffle.

    `exportable=True` selects timm's CoreML form (`F.unfold`, `pixel_shuffle`), whose
    im2col Gathers qbcompiler 1.4 places on CPU, so `mblt_compile` drops the logits.
    """
    for module in network.modules():
        if isinstance(module, MobileVitV2Block):
            if not hasattr(module, "coreml_exportable"):
                raise ValueError(
                    "timm MobileVitV2Block has no coreml_exportable switch"
                )
            module.coreml_exportable = False


def build_imagenet_logits_network(
    timm_name: str, state: dict, input_size: tuple[int, int]
) -> torch.nn.Module:
    """Strictly load ``state`` into ``timm_name``, apply deploy fusion, then fold export-only forms."""
    network = timm.create_model(
        timm_name,
        pretrained=False,
        num_classes=IMAGENET_CLASS_COUNT,
        exportable=True,
    )
    network.load_state_dict(
        drop_saved_non_persistent_buffers(network, state, timm_name), strict=True
    )
    network.eval()
    if any(
        hasattr(module, method)
        for module in network.modules()
        for method in REPARAMETERIZING_METHODS
    ):
        network = reparameterize_model(network)
    replace_relative_position_logits(network, input_size)
    fold_weight_standardization(network, input_size)
    unfold_mobilevitv2_patches_by_reshape(network)
    return network
