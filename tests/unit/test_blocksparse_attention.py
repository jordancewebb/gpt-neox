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

import pytest
import torch

from megatron.model import blocksparse_attention as bsa
from megatron.model.blocksparse_attention import (
    BlockSparseConfig,
    blocksparse_attention_reference,
    blocksparse_flex_attention,
    dense_blocksparse_mask,
    get_block_mask,
    head_sliding_step,
    make_mask_mod,
)

PHI3_SMALL = dict(block_size=64, num_local_blocks=16, vert_stride=8)


# The two helpers below are copied from microsoft/Phi-3-small-8k-instruct
# ``triton_flash_blocksparse_attn.py`` (MIT), ``_get_sparse_attn_mask``, with
# ``triton.cdiv`` replaced by integer arithmetic.


def _hf_block_layout(n_heads, n_ctx, block, local_blocks, vert_stride, homo_head):
    """HF's ``block_mask_dense``: the block layout the Triton kernel runs on. ``[H, nb, nb]``."""
    n_block = -(-n_ctx // block)
    if homo_head:
        q_pos = torch.arange(n_block)[:, None]
        k_pos = torch.arange(n_block)[None]
        mask_vert_strided = (torch.arange(n_block) + 1) % vert_stride == 0
        block_mask_dense = (q_pos >= k_pos) & (
            (q_pos - k_pos < local_blocks) | mask_vert_strided
        )
        return block_mask_dense[None].expand(n_heads, n_block, n_block)
    q_pos = torch.arange(n_block)[None, :, None]
    k_pos = torch.arange(n_block)[None, None]
    head_sliding_step = max(1, int(vert_stride / n_heads))
    mask_vert_strided = [
        (torch.arange(n_block) + h * head_sliding_step + 1) % vert_stride == 0
        for h in range(n_heads)
    ]
    mask_vert_strided = torch.vstack(mask_vert_strided).unsqueeze(1)
    return (q_pos >= k_pos) & ((q_pos - k_pos < local_blocks) | mask_vert_strided)


def _hf_return_dense(
    n_heads, q_len, n_ctx, block, local_blocks, vert_stride, homo_head
):
    """HF's ``return_dense=True`` token mask, sliced exactly as HF slices it."""
    block_mask_dense = _hf_block_layout(
        n_heads, n_ctx, block, local_blocks, vert_stride, homo_head
    ).half()
    mask_dense = torch.kron(
        block_mask_dense, block_mask_dense.new_ones((1, block, block))
    )
    causal_mask = torch.tril(torch.ones(n_ctx, n_ctx)).type_as(mask_dense)[-q_len:]
    return (mask_dense[..., -q_len:, :n_ctx] * causal_mask[None]).bool()


def _hf_dense_mask(n_heads, q_len, n_ctx, block, local_blocks, vert_stride, homo_head):
    """Token mask the HF kernel computes: token ``t`` is in block ``t // block``.

    HF's ``return_dense`` helper slices the last ``q_len`` rows of the *padded*
    ``n_block * block`` grid, which shifts every row when ``n_ctx`` is not a
    multiple of ``block``. The kernel itself indexes blocks from position 0 (and
    HF pads training inputs to a multiple of 64), so we expand the layout aligned
    at 0 here. ``test_hf_return_dense_matches_when_block_aligned`` checks that
    this agrees with HF's helper whenever the helper is well defined.
    """
    layout = _hf_block_layout(
        n_heads, n_ctx, block, local_blocks, vert_stride, homo_head
    )
    tokens = torch.kron(
        layout.half(), torch.ones(1, block, block, dtype=torch.half)
    ).bool()
    tokens = tokens[:, :n_ctx, :n_ctx] & torch.tril(
        torch.ones(n_ctx, n_ctx, dtype=torch.bool)
    )
    return tokens[:, n_ctx - q_len :]


# (pattern kwargs, n_heads, sequence lengths). Lengths include non-multiples of the
# block size, and lengths long enough for the local window to drop old blocks.
MASK_CASES = [
    (PHI3_SMALL, 32, [1, 63, 64, 100, 1000, 1088, 1100]),  # step 1 (stride < heads)
    (
        dict(block_size=16, num_local_blocks=2, vert_stride=4),
        4,
        [5, 16, 50, 97, 160],
    ),  # step 1
    (dict(block_size=16, num_local_blocks=2, vert_stride=4), 2, [5, 50, 160]),  # step 2
    (dict(block_size=16, num_local_blocks=3, vert_stride=8), 4, [7, 64, 200]),  # step 2
    (
        dict(block_size=8, num_local_blocks=1, vert_stride=3),
        5,
        [1, 9, 40, 77],
    ),  # step 1, odd
]


def _case_ids():
    return [
        f"b{c['block_size']}-l{c['num_local_blocks']}-v{c['vert_stride']}-h{h}"
        for c, h, _ in MASK_CASES
    ]


@pytest.mark.cpu
@pytest.mark.parametrize("homo", [False, True], ids=["hetero", "homo"])
@pytest.mark.parametrize("pattern,n_heads,lengths", MASK_CASES, ids=_case_ids())
def test_mask_matches_hf(pattern, n_heads, lengths, homo):
    config = BlockSparseConfig(**pattern, homo_head_pattern=homo)
    for seq in lengths:
        ours = dense_blocksparse_mask(config, n_heads, seq)
        ref = _hf_dense_mask(
            n_heads,
            seq,
            seq,
            pattern["block_size"],
            pattern["num_local_blocks"],
            pattern["vert_stride"],
            homo,
        )
        assert ours.shape == ref.shape == (n_heads, seq, seq)
        mismatches = (ours != ref).sum().item()
        assert mismatches == 0, f"seq={seq}: {mismatches} differing entries"


@pytest.mark.cpu
@pytest.mark.parametrize("homo", [False, True], ids=["hetero", "homo"])
@pytest.mark.parametrize(
    "q_len,kv_len", [(1, 1100), (1, 1088), (5, 1033), (64, 1088), (100, 1100)]
)
def test_decode_rows_match_hf(q_len, kv_len, homo):
    """With a KV cache the queries are the last q_len positions, as in HF."""
    config = BlockSparseConfig(**PHI3_SMALL, homo_head_pattern=homo)
    ours = dense_blocksparse_mask(config, 32, q_len, kv_len)
    ref = _hf_dense_mask(32, q_len, kv_len, 64, 16, 8, homo)
    assert torch.equal(ours, ref)


@pytest.mark.cpu
@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("n_heads", [32, 8])
def test_tp_shards_use_global_head_index(tp, n_heads):
    """Each rank's heads must keep their global stripe offsets.

    HF computes head_sliding_step from the total head count and slices the
    pattern by ``active_head_range``; a rank that used local head indices would
    repeat rank 0's stripes.
    """
    config = BlockSparseConfig(**PHI3_SMALL)
    # 25 blocks: long enough that every stripe offset reaches outside the
    # 16-block local window, so heads with different offsets really differ.
    seq = 1600
    full = dense_blocksparse_mask(config, n_heads, seq)
    per_rank = n_heads // tp
    shards = [
        dense_blocksparse_mask(
            config, per_rank, seq, total_num_heads=n_heads, head_offset=rank * per_rank
        )
        for rank in range(tp)
    ]
    assert torch.equal(torch.cat(shards, dim=0), full)
    # Local head indices only give the right stripes when the rank offset is a
    # multiple of the stripe period (e.g. Phi-3-small at TP=2 or TP=4).
    step = head_sliding_step(config, n_heads)
    wrong = dense_blocksparse_mask(
        config, per_rank, seq, total_num_heads=n_heads, head_offset=0
    )
    assert torch.equal(wrong, shards[1]) == (
        (per_rank * step) % config.vert_stride == 0
    )


@pytest.mark.cpu
@pytest.mark.parametrize("homo", [False, True], ids=["hetero", "homo"])
@pytest.mark.parametrize("seq", [64, 128, 1088, 1152])
def test_hf_return_dense_matches_when_block_aligned(seq, homo):
    """HF's own dense helper agrees with us when its padding slice is a no-op."""
    config = BlockSparseConfig(**PHI3_SMALL, homo_head_pattern=homo)
    assert torch.equal(
        dense_blocksparse_mask(config, 32, seq),
        _hf_return_dense(32, seq, seq, 64, 16, 8, homo),
    )


@pytest.mark.cpu
def test_head_sliding_step():
    assert head_sliding_step(BlockSparseConfig(**PHI3_SMALL), 32) == 1
    assert (
        head_sliding_step(
            BlockSparseConfig(block_size=16, num_local_blocks=2, vert_stride=8), 4
        )
        == 2
    )
    assert (
        head_sliding_step(BlockSparseConfig(**PHI3_SMALL, homo_head_pattern=True), 32)
        == 0
    )


@pytest.mark.cpu
@pytest.mark.parametrize("homo", [False, True], ids=["hetero", "homo"])
def test_every_query_attends_to_itself(homo):
    """No fully masked rows, so softmax never produces NaN."""
    config = BlockSparseConfig(**PHI3_SMALL, homo_head_pattern=homo)
    mask = dense_blocksparse_mask(config, 32, 1100)
    assert mask.diagonal(dim1=-2, dim2=-1).all()
    assert not torch.triu(mask, diagonal=1).any(), "mask must be causal"


@pytest.mark.cpu
@pytest.mark.parametrize("bad", ["block_size", "num_local_blocks", "vert_stride"])
def test_config_rejects_non_positive(bad):
    kwargs = dict(PHI3_SMALL)
    kwargs[bad] = 0
    with pytest.raises(ValueError, match=bad):
        BlockSparseConfig(**kwargs)


def _naive_gqa_attention(q, k, v, mask, scale):
    """Explicit masked softmax attention, mapping query head h to kv head h // rep."""
    rep = q.shape[1] // k.shape[1]
    kv_head = torch.arange(q.shape[1]) // rep
    k, v = k[:, kv_head], v[:, kv_head]
    scores = torch.einsum("bhqd,bhkd->bhqk", q, k) * scale
    scores = scores.masked_fill(~mask[None], float("-inf"))
    return torch.einsum("bhqk,bhkd->bhqd", scores.softmax(dim=-1), v)


@pytest.mark.cpu
@pytest.mark.parametrize("homo", [False, True], ids=["hetero", "homo"])
@pytest.mark.parametrize("hq,hkv", [(8, 2), (4, 4), (4, 1)], ids=["gqa", "mha", "mqa"])
def test_reference_matches_naive_math(hq, hkv, homo):
    torch.manual_seed(0)
    config = BlockSparseConfig(
        block_size=16, num_local_blocks=2, vert_stride=4, homo_head_pattern=homo
    )
    b, s, d = 2, 97, 16
    q = torch.randn(b, hq, s, d, dtype=torch.float64, requires_grad=True)
    k = torch.randn(b, hkv, s, d, dtype=torch.float64, requires_grad=True)
    v = torch.randn(b, hkv, s, d, dtype=torch.float64, requires_grad=True)
    scale = d**-0.5

    out = blocksparse_attention_reference(q, k, v, config)
    mask = dense_blocksparse_mask(config, hq, s)
    expected = _naive_gqa_attention(q, k, v, mask, scale)
    torch.testing.assert_close(out, expected)

    grad = torch.randn_like(out)
    got = torch.autograd.grad(out, (q, k, v), grad)
    want = torch.autograd.grad(expected, (q, k, v), grad)
    for name, g, w in zip("qkv", got, want):
        torch.testing.assert_close(g, w, msg=lambda m: f"d{name}: {m}")


BLOCK_MASK_CASES = [
    # pattern, heads, q_len, kv_len, total_num_heads, head_offset
    (PHI3_SMALL, 32, 1100, 1100, 32, 0),
    (PHI3_SMALL, 32, 1088, 1088, 32, 0),
    (PHI3_SMALL, 32, 1, 1100, 32, 0),
    (PHI3_SMALL, 32, 5, 1033, 32, 0),
    (PHI3_SMALL, 16, 1100, 1100, 32, 16),
    (dict(block_size=16, num_local_blocks=2, vert_stride=4), 4, 97, 97, 4, 0),
    (dict(block_size=8, num_local_blocks=1, vert_stride=3), 5, 40, 77, 5, 0),
]


@pytest.mark.cpu
@pytest.mark.parametrize("homo", [False, True], ids=["hetero", "homo"])
@pytest.mark.parametrize(
    "pattern,heads,q_len,kv_len,total,offset",
    BLOCK_MASK_CASES,
    ids=[
        f"b{c[0]['block_size']}-h{c[1]}-q{c[2]}-kv{c[3]}-off{c[5]}"
        for c in BLOCK_MASK_CASES
    ],
)
def test_block_mask_matches_create_block_mask(
    pattern, heads, q_len, kv_len, total, offset, homo
):
    """The chunked builder yields exactly the BlockMask torch's eager builder does."""
    from torch.nn.attention.flex_attention import create_block_mask

    config = BlockSparseConfig(**pattern, homo_head_pattern=homo)
    bsa._cached_block_mask.cache_clear()
    ours = get_block_mask(
        config,
        heads,
        q_len,
        kv_len,
        total_num_heads=total,
        head_offset=offset,
        device="cpu",
    )
    theirs = create_block_mask(
        make_mask_mod(config, total, offset, kv_len - q_len),
        B=None,
        H=heads,
        Q_LEN=q_len,
        KV_LEN=kv_len,
        device="cpu",
        BLOCK_SIZE=config.block_size,
    )
    assert ours.seq_lengths == theirs.seq_lengths
    for name in (
        "kv_num_blocks",
        "kv_indices",
        "full_kv_num_blocks",
        "full_kv_indices",
        "q_num_blocks",
        "q_indices",
        "full_q_num_blocks",
        "full_q_indices",
    ):
        assert torch.equal(getattr(ours, name), getattr(theirs, name)), name


@pytest.mark.cpu
@pytest.mark.parametrize("chunk_elements", [1, 5_000, 1 << 40])
def test_block_classes_independent_of_chunking(monkeypatch, chunk_elements):
    """One query tile per chunk, a few, or everything at once: same classes."""
    config = BlockSparseConfig(block_size=16, num_local_blocks=2, vert_stride=4)
    args = (config, 4, 0, 4, 150, 157, "cpu")
    want = bsa._block_classes(*args)
    monkeypatch.setattr(bsa, "_MASK_BUILD_CHUNK_ELEMENTS", chunk_elements)
    got = bsa._block_classes(*args)
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


def _flex_vs_reference(
    config, b, hq, hkv, s, d, dtype, total_num_heads=None, head_offset=0, kv_len=None
):
    torch.manual_seed(0)
    kv_len = s if kv_len is None else kv_len
    q = torch.randn(b, hq, s, d, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(b, hkv, kv_len, d, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn(b, hkv, kv_len, d, device="cuda", dtype=dtype, requires_grad=True)
    kwargs = dict(total_num_heads=total_num_heads, head_offset=head_offset)
    out = blocksparse_flex_attention(q, k, v, config, **kwargs)
    ref = blocksparse_attention_reference(q, k, v, config, **kwargs)
    grad = torch.randn_like(out)
    got = torch.autograd.grad(out, (q, k, v), grad)
    want = torch.autograd.grad(ref, (q, k, v), grad)
    return out, ref, got, want


@requires_cuda
@pytest.mark.parametrize("homo", [False, True], ids=["hetero", "homo"])
@pytest.mark.parametrize("seq", [100, 1000, 1088, 1100])
def test_flex_matches_reference_fp32(seq, homo):
    """Phi-3-small shapes (32 q heads, 8 kv heads), forward and backward."""
    config = BlockSparseConfig(**PHI3_SMALL, homo_head_pattern=homo)
    out, ref, got, want = _flex_vs_reference(config, 1, 32, 8, seq, 64, torch.float32)
    torch.testing.assert_close(out, ref, atol=2e-5, rtol=2e-5)
    for name, g, w in zip("qkv", got, want):
        torch.testing.assert_close(
            g, w, atol=1e-4, rtol=1e-4, msg=lambda m: f"d{name}: {m}"
        )


@requires_cuda
@pytest.mark.parametrize("seq", [1000, 1100])
def test_flex_matches_reference_bf16(seq):
    config = BlockSparseConfig(**PHI3_SMALL)
    out, ref, got, want = _flex_vs_reference(config, 2, 32, 8, seq, 64, torch.bfloat16)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    for name, g, w in zip("qkv", got, want):
        torch.testing.assert_close(
            g, w, atol=5e-2, rtol=5e-2, msg=lambda m: f"d{name}: {m}"
        )


@requires_cuda
@pytest.mark.parametrize("rank", [0, 1])
def test_flex_tp_shard_matches_reference(rank):
    """A TP=2 rank's heads (16 q, 4 kv of 32/8) with global head offsets."""
    config = BlockSparseConfig(**PHI3_SMALL)
    out, ref, got, want = _flex_vs_reference(
        config,
        1,
        16,
        4,
        1100,
        64,
        torch.float32,
        total_num_heads=32,
        head_offset=16 * rank,
    )
    torch.testing.assert_close(out, ref, atol=2e-5, rtol=2e-5)
    for name, g, w in zip("qkv", got, want):
        torch.testing.assert_close(
            g, w, atol=1e-4, rtol=1e-4, msg=lambda m: f"d{name}: {m}"
        )


@requires_cuda
def test_flex_decode_matches_reference():
    """Queries are the last positions of a longer KV sequence."""
    config = BlockSparseConfig(**PHI3_SMALL)
    out, ref, got, want = _flex_vs_reference(
        config, 1, 32, 8, 5, 64, torch.float32, kv_len=1100
    )
    torch.testing.assert_close(out, ref, atol=2e-5, rtol=2e-5)


@requires_cuda
def test_block_mask_build_memory_8k():
    """Phi-3-small's heads at 8k tokens. Eager create_block_mask peaks near 20 GB."""
    config = BlockSparseConfig(**PHI3_SMALL)
    bsa._cached_block_mask.cache_clear()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    get_block_mask(config, 32, 8192, device="cuda")
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    assert peak < 1 << 30, f"block mask build peaked at {peak / 2**20:.0f} MiB"


@requires_cuda
def test_block_mask_cache_treats_cuda_and_cuda0_alike():
    config = BlockSparseConfig(**PHI3_SMALL)
    bsa._cached_block_mask.cache_clear()
    a = get_block_mask(config, 4, 300, device="cuda")
    b = get_block_mask(
        config, 4, 300, device=torch.device("cuda", torch.cuda.current_device())
    )
    assert a is b


@requires_cuda
def test_decode_lengths_do_not_recompile_per_token():
    """Prefill at a few lengths, then decode one token at a time past the
    recompile limit. Compiling every length would exceed torch._dynamo's
    recompile_limit (8) and silently fall back to eager flex_attention."""
    from torch._dynamo.utils import counters

    config = BlockSparseConfig(**PHI3_SMALL)
    torch._dynamo.reset()
    counters.clear()
    lengths = [(s, s) for s in (1000, 1100, 1500)]
    lengths += [(1, kv) for kv in range(1501, 1501 + 12)]
    gen = torch.Generator(device="cuda").manual_seed(0)
    for q_len, kv_len in lengths:
        q = torch.randn(1, 8, q_len, 64, device="cuda", generator=gen)
        k = torch.randn(1, 2, kv_len, 64, device="cuda", generator=gen)
        v = torch.randn(1, 2, kv_len, 64, device="cuda", generator=gen)
        out = blocksparse_flex_attention(q, k, v, config)
    graphs = counters["stats"]["unique_graphs"]
    assert graphs <= 3, f"{graphs} graphs compiled for {len(lengths)} lengths"
    ref = blocksparse_attention_reference(q, k, v, config)
    torch.testing.assert_close(out, ref, atol=2e-5, rtol=2e-5)


@requires_cuda
def test_other_flex_attention_users_cannot_exhaust_our_compile_budget():
    """Another module compiling flex_attention past the recompile limit must not
    push blocksparse_flex_attention onto the eager (full score matrix) path."""
    from torch._dynamo.utils import counters
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    torch._dynamo.reset()
    counters.clear()
    other = torch.compile(flex_attention, dynamic=False)
    limit = torch._dynamo.config.recompile_limit
    for i in range(limit + 2):
        s = 128 + 64 * i
        x = torch.randn(1, 2, s, 32, device="cuda")
        bm = create_block_mask(lambda b, h, q, kv: q >= kv, None, None, s, s)
        other(x, x, x, block_mask=bm)
    # Eager flex_attention materializes the [1, 8, 4096, 4096] fp32 scores (~1.7 GB
    # peak measured); the compiled kernel needs a few MB.
    config = BlockSparseConfig(**PHI3_SMALL)
    q = torch.randn(1, 8, 4096, 64, device="cuda")
    k, v = torch.randn(2, 1, 2, 4096, 64, device="cuda")
    get_block_mask(config, 8, 4096, device="cuda")  # build outside the measurement
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    out = blocksparse_flex_attention(q, k, v, config)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    assert peak < 256 << 20, f"peak {peak / 2**20:.0f} MiB: ran eagerly, not compiled"
    ref = blocksparse_attention_reference(q, k, v, config)
    torch.testing.assert_close(out, ref, atol=2e-5, rtol=2e-5)
