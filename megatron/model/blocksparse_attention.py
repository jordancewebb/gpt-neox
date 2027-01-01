# Copyright (c) 2026, EleutherAI
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Local + vertical-stride block-sparse attention, as used by Phi-3-small.

Each query block attends causally to its last ``num_local_blocks`` key blocks
(its own included), plus every key block ``k`` with
``(k + head * head_sliding_step + 1) % vert_stride == 0``. This matches
``_get_sparse_attn_mask`` in Phi-3-small's ``triton_flash_blocksparse_attn.py``.

``mask_mod`` is the single definition of the pattern. The dense mask, the dense
SDPA reference and the FlexAttention ``BlockMask`` are all built from it.
"""

from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class BlockSparseConfig:
    block_size: int = 64
    num_local_blocks: int = 16
    vert_stride: int = 8
    homo_head_pattern: bool = False

    def __post_init__(self):
        for name in ("block_size", "num_local_blocks", "vert_stride"):
            if getattr(self, name) < 1:
                raise ValueError(
                    f"blocksparse {name} must be >= 1, got {getattr(self, name)}"
                )


def head_sliding_step(config: BlockSparseConfig, total_num_heads: int) -> int:
    """Stripe offset between consecutive heads.

    Uses the total number of query heads across tensor-parallel ranks, as HF does
    (``max(1, int(vert_stride / n_heads))``), so the pattern of a head does not
    depend on how heads are split over ranks.
    """
    if config.homo_head_pattern:
        return 0
    return max(1, config.vert_stride // total_num_heads)


def make_mask_mod(
    config: BlockSparseConfig,
    total_num_heads: int,
    head_offset: int = 0,
    q_offset: int = 0,
):
    """Return ``mask_mod(b, h, q_idx, kv_idx) -> bool`` for FlexAttention.

    Args:
        config: the block-sparse pattern.
        total_num_heads: number of query heads summed over all TP ranks.
        head_offset: global index of this rank's first query head
            (``tp_rank * heads_per_rank``), so ``h`` is a local head index.
        q_offset: absolute position of query 0, for decoding with a KV cache
            (``kv_len - q_len``). Queries are the last ``q_len`` positions.
    """
    block = config.block_size
    local = config.num_local_blocks
    stride = config.vert_stride
    step = head_sliding_step(config, total_num_heads)

    def mask_mod(b, h, q_idx, kv_idx):
        q_pos = q_idx + q_offset
        q_blk = q_pos // block
        kv_blk = kv_idx // block
        causal = q_pos >= kv_idx
        in_window = (q_blk - kv_blk) < local
        stripe = ((kv_blk + (h + head_offset) * step + 1) % stride) == 0
        return causal & (in_window | stripe)

    return mask_mod


def dense_blocksparse_mask(
    config: BlockSparseConfig,
    num_heads: int,
    q_len: int,
    kv_len: int | None = None,
    total_num_heads: int | None = None,
    head_offset: int = 0,
    device=None,
) -> torch.Tensor:
    """Boolean mask of shape ``[num_heads, q_len, kv_len]``; True means attend.

    ``num_heads`` is this rank's local head count. Memory is O(H * q * kv), so
    use it for tests and the reference path only.
    """
    kv_len = q_len if kv_len is None else kv_len
    if q_len > kv_len:
        raise ValueError(f"q_len ({q_len}) must be <= kv_len ({kv_len})")
    total_num_heads = num_heads if total_num_heads is None else total_num_heads
    mask_mod = make_mask_mod(
        config, total_num_heads, head_offset, q_offset=kv_len - q_len
    )
    h = torch.arange(num_heads, device=device)[:, None, None]
    q = torch.arange(q_len, device=device)[None, :, None]
    kv = torch.arange(kv_len, device=device)[None, None, :]
    return mask_mod(0, h, q, kv)


def _expand_kv_for_gqa(k: torch.Tensor, v: torch.Tensor, num_q_heads: int):
    num_kv_heads = k.shape[1]
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"query heads ({num_q_heads}) must be a multiple of kv heads ({num_kv_heads})"
        )
    rep = num_q_heads // num_kv_heads
    if rep == 1:
        return k, v
    return k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)


def blocksparse_attention_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    config: BlockSparseConfig,
    total_num_heads: int | None = None,
    head_offset: int = 0,
    scale: float | None = None,
) -> torch.Tensor:
    """Dense SDPA with the expanded block-sparse mask. Test oracle.

    Shapes: ``q [b, hq, sq, d]``, ``k``/``v`` ``[b, hkv, skv, d]`` with
    ``hq % hkv == 0`` (GQA). Returns ``[b, hq, sq, d]``.
    """
    num_q_heads, q_len, kv_len = q.shape[1], q.shape[2], k.shape[2]
    mask = dense_blocksparse_mask(
        config,
        num_q_heads,
        q_len,
        kv_len,
        total_num_heads=total_num_heads,
        head_offset=head_offset,
        device=q.device,
    )
    k, v = _expand_kv_for_gqa(k, v, num_q_heads)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None], scale=scale)


# Upper bound on mask elements evaluated at once while building a BlockMask.
_MASK_BUILD_CHUNK_ELEMENTS = 1 << 26


def _block_classes(
    config, total_num_heads, head_offset, num_heads, q_len, kv_len, device
):
    """Classify every (query tile, key block) pair as partial or full.

    Same result as ``create_block_mask``'s internals (positions past ``q_len`` or
    ``kv_len`` count as masked), but evaluated a few query tiles at a time with
    int32 indices. Eager ``create_block_mask`` materializes the whole
    ``[H, q, kv]`` mask with int64 intermediates: about 20 GB at 8k tokens and
    32 heads. Returns two bool tensors of shape ``[1, H, q_tiles, kv_blocks]``.
    """
    block = config.block_size
    nq, nkv = -(-q_len // block), -(-kv_len // block)
    rule = make_mask_mod(config, total_num_heads, head_offset, kv_len - q_len)
    h = torch.arange(num_heads, device=device, dtype=torch.int32)[:, None, None]
    kv = torch.arange(nkv * block, device=device, dtype=torch.int32)[None, None, :]
    # Causality already masks keys past kv_len for every valid query; kept so the
    # builder stays correct if the rule ever stops being causal.
    kv_valid = kv < kv_len
    tiles_per_chunk = max(
        1, _MASK_BUILD_CHUNK_ELEMENTS // (num_heads * block * nkv * block)
    )
    partial = torch.empty(num_heads, nq, nkv, dtype=torch.bool, device=device)
    full = torch.empty_like(partial)
    for t0 in range(0, nq, tiles_per_chunk):
        t1 = min(nq, t0 + tiles_per_chunk)
        q = torch.arange(t0 * block, t1 * block, device=device, dtype=torch.int32)
        q = q[None, :, None]
        allowed = rule(0, h, q, kv) & kv_valid & (q < q_len)
        counts = allowed.view(num_heads, t1 - t0, block, nkv, block).sum(
            dim=(2, 4), dtype=torch.int32
        )
        full[:, t0:t1] = counts == block * block
        partial[:, t0:t1] = (counts > 0) & (counts < block * block)
    return partial[None], full[None]


def _dense_to_ordered(dense: torch.Tensor):
    """``[..., rows, cols]`` bool -> (blocks per row, column indices, used first)."""
    dense = dense.to(torch.int32)
    num = dense.sum(dim=-1).to(torch.int32)
    indices = torch.argsort(dense, dim=-1, descending=True, stable=True)
    return num.contiguous(), indices.to(torch.int32).contiguous()


@lru_cache(maxsize=16)
def _cached_block_mask(
    config, total_num_heads, head_offset, num_heads, q_len, kv_len, device
):
    from torch.nn.attention.flex_attention import BlockMask

    partial, full = _block_classes(
        config, total_num_heads, head_offset, num_heads, q_len, kv_len, device
    )
    kv_num, kv_idx = _dense_to_ordered(partial)
    full_num, full_idx = _dense_to_ordered(full)
    return BlockMask.from_kv_blocks(
        kv_num,
        kv_idx,
        full_num,
        full_idx,
        BLOCK_SIZE=config.block_size,
        mask_mod=make_mask_mod(config, total_num_heads, head_offset, kv_len - q_len),
        seq_lengths=(q_len, kv_len),
    )


def _normalize_device(device) -> str:
    """Cache key for a device: ``"cuda"`` and ``"cuda:0"`` must be the same entry."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return str(device)


def get_block_mask(
    config: BlockSparseConfig,
    num_heads: int,
    q_len: int,
    kv_len: int | None = None,
    total_num_heads: int | None = None,
    head_offset: int = 0,
    device="cuda",
):
    """FlexAttention ``BlockMask`` for this rank's heads, cached by shape."""
    kv_len = q_len if kv_len is None else kv_len
    total_num_heads = num_heads if total_num_heads is None else total_num_heads
    return _cached_block_mask(
        config,
        total_num_heads,
        head_offset,
        num_heads,
        q_len,
        kv_len,
        _normalize_device(device),
    )


_compiled_flex_attention = None


def _flex_attention(q, k, v, block_mask, scale, enable_gqa):
    from torch.nn.attention.flex_attention import flex_attention

    return flex_attention(
        q, k, v, block_mask=block_mask, scale=scale, enable_gqa=enable_gqa
    )


def blocksparse_flex_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    config: BlockSparseConfig,
    total_num_heads: int | None = None,
    head_offset: int = 0,
    scale: float | None = None,
) -> torch.Tensor:
    """Block-sparse attention with FlexAttention. Same shapes as the reference."""
    global _compiled_flex_attention

    if _compiled_flex_attention is None:
        # Past torch._dynamo's recompile_limit (8), Dynamo silently runs the function
        # eagerly, which for flex_attention materializes the full score matrix.
        # - Default dynamic=None: one static graph at a fixed length (training), then a
        #   shape-generic one once it changes. dynamic=False compiled every new length,
        #   and kv_len changes every decode step.
        # - Compiling our own wrapper, not flex_attention itself: the limit is counted
        #   per function, so other flex_attention users in the process can't use it up.
        _compiled_flex_attention = torch.compile(_flex_attention)
    num_q_heads, q_len, kv_len = q.shape[1], q.shape[2], k.shape[2]
    block_mask = get_block_mask(
        config,
        num_q_heads,
        q_len,
        kv_len,
        total_num_heads=total_num_heads,
        head_offset=head_offset,
        device=q.device,
    )
    return _compiled_flex_attention(
        q, k, v, block_mask, scale, k.shape[1] != num_q_heads
    )
