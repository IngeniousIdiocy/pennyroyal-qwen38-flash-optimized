"""SM120 attention-side kernels: FP8 KV store, QSA KV compaction, QSA sparse
GQA decode, split-K top-k, and the GDN q/k/v/z/b/a views.

Full-attention layers: 24 query heads, 2 KV heads, head_dim 256, FP8 E4M3 KV
cache. QSA: block top-k 512 over 4-token compressed blocks, token top-k 2048.
"""

import math
import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

from sm120_kernel_utils import (
    BF16_ULP,
    DEVICE,
    FP16_U,
    FP32_U,
    assert_within,
    requires_sm120,
)

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = requires_sm120

Q_HEADS, KV_HEADS, HEAD_DIM = 24, 2, 256
BLOCK_TOPK, COMPRESS, TOKEN_TOPK = 512, 4, 2048
EXPANDED_TOPK = TOKEN_TOPK + COMPRESS - 1


# ------------------------------------------------------------ FP8 KV store
def _kv_case(m, pool, seed, magnitude=4.0):
    gen = torch.Generator().manual_seed(seed)
    k = (torch.randn((m, KV_HEADS, HEAD_DIM), generator=gen) * magnitude).to(torch.bfloat16).to(DEVICE)
    v = (torch.randn((m, KV_HEADS, HEAD_DIM), generator=gen) * magnitude).to(torch.bfloat16).to(DEVICE)
    # Slot 0 is the padding sink the store skips; destinations avoid it.
    loc = (torch.randperm(pool - 1, generator=gen)[:m] + 1).to(DEVICE)
    k_cache = torch.randint(0, 256, (pool, KV_HEADS, HEAD_DIM), dtype=torch.uint8, generator=gen).to(DEVICE).view(torch.float8_e4m3fn)
    v_cache = torch.randint(0, 256, (pool, KV_HEADS, HEAD_DIM), dtype=torch.uint8, generator=gen).to(DEVICE).view(torch.float8_e4m3fn)
    return k, v, loc, k_cache, v_cache


def _stock_store(k, v, loc, k_cache, v_cache, k_scale=None, v_scale=None):
    """memory_pool.py fallback: divide by the scale, cast to FP8, scatter."""
    k, v = k.clone(), v.clone()
    if k_scale is not None and k_scale != 1.0:
        k.div_(k_scale)
    if v_scale is not None and v_scale != 1.0:
        v.div_(v_scale)
    kc, vc = k_cache.clone(), v_cache.clone()
    kc[loc] = k.to(torch.float8_e4m3fn)
    vc[loc] = v.to(torch.float8_e4m3fn)
    return kc, vc


def _bytes_equal(a, b):
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize("m", [1, 2, 3, 4, 8, 16, 4096])
@pytest.mark.parametrize("scale", [None, 2.0, "cuda-tensor-0.5"])
def test_fused_fp8_kv_store_matches_stock_bitwise(m, scale):
    """SGLANG_SM120_FUSED_FP8_KV_STORE: same bytes as divide-cast-scatter (exact: power-of-two scales, in-range values)."""
    from sglang.kernels.ops.elementwise.kvcache_fp8_store import (
        kvcache_fp8_store_supported,
        store_kvcache_fp8_sm120,
    )

    k, v, loc, k_cache, v_cache = _kv_case(m, 8192, seed=m)
    if scale == "cuda-tensor-0.5":
        k_scale = v_scale = torch.tensor([0.5], device=DEVICE)
        ref_scale = 0.5
    else:
        k_scale = v_scale = ref_scale = scale
    assert kvcache_fp8_store_supported(k, v, k_cache, v_cache, loc, k_scale=k_scale, v_scale=v_scale)
    kc_ref, vc_ref = _stock_store(k, v, loc, k_cache, v_cache, ref_scale, ref_scale)
    k_before = k.clone()
    store_kvcache_fp8_sm120(k, v, k_cache, v_cache, loc, k_scale=k_scale, v_scale=v_scale)
    assert torch.equal(k, k_before), "the fused store must not modify its input"
    assert _bytes_equal(k_cache, kc_ref) and _bytes_equal(v_cache, vc_ref)


def test_fused_fp8_kv_store_skips_slot0_and_saturates():
    """Writes aimed at slot 0 (padding sink) are skipped; values beyond +-448 saturate (SATFINITE)."""
    from sglang.kernels.ops.elementwise.kvcache_fp8_store import store_kvcache_fp8_sm120

    k, v, loc, k_cache, v_cache = _kv_case(8, 1024, seed=99, magnitude=400.0)
    loc[0] = 0
    kc0, vc0 = k_cache.clone(), v_cache.clone()
    store_kvcache_fp8_sm120(k, v, k_cache, v_cache, loc)
    assert _bytes_equal(k_cache[0], kc0[0]) and _bytes_equal(v_cache[0], vc0[0])
    want = k[1:].float().clamp(-448, 448).to(torch.float8_e4m3fn)
    assert _bytes_equal(k_cache[loc[1:]], want)


# ------------------------------------------------------------ QSA layout --
def _qsa_case(rows, seed, verify_group=1, kv_dtype=torch.float8_e4m3fn):
    """Paged FP8 KV for `rows` query rows; `verify_group` consecutive rows share one request (MTP verify)."""
    gen = torch.Generator().manual_seed(seed)
    ctx = 8192
    reqs = math.ceil(rows / verify_group)
    pool = reqs * ctx + 1
    req_to_token = torch.stack([torch.randperm(pool - 1, generator=gen)[:ctx] + 1 for _ in range(reqs)]).to(torch.int32)
    lengths = [1000, 5000, 2051, 7900, 3333, 260, 6100, 4096][:reqs]
    req_idx, seq_lens, qpos = [], [], []
    for r in range(rows):
        req = r // verify_group
        length = lengths[req % len(lengths)]
        req_idx.append(req)
        seq_lens.append(length)
        qpos.append(length - verify_group + (r % verify_group))
    k = (torch.randn((pool, KV_HEADS, HEAD_DIM), generator=gen) * 2).to(kv_dtype)
    v = (torch.randn((pool, KV_HEADS, HEAD_DIM), generator=gen) * 2).to(kv_dtype)
    q = torch.randn((rows, Q_HEADS, HEAD_DIM), generator=gen).to(torch.bfloat16)
    comp = [(p + 1) // COMPRESS for p in qpos]
    blocks = torch.full((rows, BLOCK_TOPK), -1, dtype=torch.int32)
    for r, c in enumerate(comp):
        if c <= BLOCK_TOPK:
            blocks[r, :c] = torch.arange(c, dtype=torch.int32)
        else:
            blocks[r] = torch.randperm(c, generator=gen)[:BLOCK_TOPK].to(torch.int32)
    t = lambda x: torch.as_tensor(x, dtype=torch.int32).to(DEVICE)  # noqa: E731
    return dict(
        q=q.to(DEVICE), k=k.to(DEVICE), v=v.to(DEVICE), req_to_token=req_to_token.to(DEVICE),
        req_idx=t(req_idx), seq_lens=t(seq_lens), qpos=t(qpos), comp=t(comp), blocks=blocks.to(DEVICE),
    )


def _expanded_indices(c):
    from sglang.srt.layers.attention.qsa.kernel import torch_expand_qsa_block_indices

    return torch_expand_qsa_block_indices(
        c["blocks"], c["qpos"], c["seq_lens"], compress_ratio=COMPRESS, token_topk=TOKEN_TOPK
    ).to(torch.int32).contiguous()


def _physical_slots(c, logical):
    valid = (logical >= 0) & (logical < c["seq_lens"][:, None])
    safe = logical.clamp(min=0, max=c["req_to_token"].shape[1] - 1).long()
    slots = c["req_to_token"][c["req_idx"].long()[:, None], safe]
    return torch.where(valid, slots, torch.full_like(slots, -1))


# ------------------------------------------------------- QSA compact KV ---
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize("rows,group", [(1, 1), (4, 1), (4, 4), (16, 4)])
def test_qsa_compact_kv_matches_stock_triton(rows, group, kv_dtype):
    """SGLANG_SM120_QSA_COMPACT_KV: valid counts and gathered K/V bytes equal the stock Triton pair."""
    from sglang.kernels.ops.attention.qsa_compact_kv_sm120 import (
        qsa_compact_kv_sm120_supported,
        qsa_valid_counts_compact_kv_sm120,
    )
    from sglang.srt.layers.attention.qsa.sparse_attn import (
        qwen_sparse_kv_extraction_compact_triton,
        qwen_sparse_valid_counts_triton,
    )

    c = _qsa_case(rows, seed=10 + rows + group, verify_group=group, kv_dtype=kv_dtype)
    idx = _expanded_indices(c)
    topk = idx.shape[1]
    stride = math.ceil(topk / 64) * 64
    cu = torch.arange(rows + 1, dtype=torch.int32, device=DEVICE) * stride
    outs = []
    for fast in (True, False):
        counts = torch.full((rows,), -7, dtype=torch.int32, device=DEVICE)
        pk = torch.zeros((rows * stride, KV_HEADS, HEAD_DIM), dtype=kv_dtype, device=DEVICE)
        pv = torch.zeros_like(pk)
        args = (c["k"], c["v"], c["req_to_token"], c["req_idx"], idx, c["seq_lens"], cu, counts, pk, pv)
        if fast:
            assert qsa_compact_kv_sm120_supported(*args)
            qsa_valid_counts_compact_kv_sm120(*args, rows, topk)
        else:
            qwen_sparse_valid_counts_triton(c["seq_lens"], idx, counts, rows, topk)
            qwen_sparse_kv_extraction_compact_triton(
                c["k"], c["v"], c["req_to_token"], c["req_idx"], idx, c["seq_lens"], cu, pk, pv, rows, topk
            )
        outs.append((counts, pk, pv))
    (cf, kf, vf), (cs, ks, vs) = outs
    assert torch.equal(cf, cs), (cf, cs)
    for r in range(rows):
        lo, n = int(cu[r]), int(cs[r])
        assert _bytes_equal(kf[lo : lo + n], ks[lo : lo + n]), f"row {r} K"
        assert _bytes_equal(vf[lo : lo + n], vs[lo : lo + n]), f"row {r} V"


# --------------------------------------------------- QSA sparse decode ----
def _sparse_reference(c, slots, scale):
    """FP32 sparse GQA over physical slots (qwen_sparse_attention_reference math), with bound terms."""
    out, bound = [], []
    rep = Q_HEADS // KV_HEADS
    # Q.K runs in FP16 in the kernel: Q*scale rounded to FP16, then per lane a
    # chain of 4 FP16 FMAs on each half and one FP16 add (6 roundings), then
    # an FP32 cross-lane sum.
    gamma = 6 * FP16_U + 32 * FP32_U
    for r in range(slots.shape[0]):
        s = slots[r][slots[r] >= 0].long()
        k = c["k"].index_select(0, s).float().repeat_interleave(rep, dim=1)
        v = c["v"].index_select(0, s).float().repeat_interleave(rep, dim=1)
        qf = c["q"][r].float()
        scores = torch.einsum("hd,khd->hk", qf, k) * scale
        p = torch.softmax(scores, dim=-1)
        o = torch.einsum("hk,khd->hd", p, v)
        s_abs = torch.einsum("hd,khd->hk", qf.abs(), k.abs()) * scale
        delta = gamma * s_abs.max(dim=-1).values
        a = torch.einsum("hk,khd->hd", p, v.abs())
        # Scores perturbed by <= delta move every softmax weight by a factor
        # within exp(+-2 delta): |dO| <= (exp(2 delta) - 1) * sum_k p_k |v_k|.
        # Plus one BF16 ulp of the output and fast-math exp/accumulation.
        bound.append(BF16_ULP * o.abs() + (torch.expm1(2 * delta)[:, None] + 2.0**-18) * a)
        out.append(o)
    return torch.stack(out), torch.stack(bound)


@pytest.mark.parametrize("rows,group", [(1, 1), (2, 1), (3, 1), (4, 1), (8, 1), (4, 4), (8, 4)])
@pytest.mark.parametrize("use_block_indices", [False, True])
def test_qsa_sparse_gqa_decode(rows, group, use_block_indices):
    """SGLANG_SM120_QSA_SPARSE_GQA_DECODE vs the FP32 reference on the stock-expanded token selection."""
    from sglang.kernels.ops.attention.qsa_sparse_gqa_decode_sm120 import qsa_sparse_gqa_decode_sm120
    from sglang.srt.layers.attention.qsa.kernel import qsa_sparse_attention

    c = _qsa_case(rows, seed=30 + rows + group, verify_group=group)
    scale = HEAD_DIM**-0.5
    idx = _expanded_indices(c)
    slots = _physical_slots(c, idx)
    ref, bound = _sparse_reference(c, slots, scale)
    stock = qsa_sparse_attention(c["q"], c["k"], c["v"], slots.to(torch.int32), scale)
    assert_within(f"stock torch reference rows={rows}", stock, ref, bound)
    if use_block_indices:
        out = qsa_sparse_gqa_decode_sm120(
            c["q"], c["k"], c["v"], c["req_to_token"], c["req_idx"], c["blocks"], c["seq_lens"],
            scale, query_positions=c["qpos"], comp_lens=c["comp"], use_block_indices=True,
        )
    else:
        out = qsa_sparse_gqa_decode_sm120(
            c["q"], c["k"], c["v"], c["req_to_token"], c["req_idx"], idx, c["seq_lens"], scale,
        )
    assert_within(f"sparse decode rows={rows} group={group} blocks={use_block_indices}", out, ref, bound)


# ------------------------------------------------------- split-K top-k ----
def _assert_valid_topk(name, score, length, sel, k):
    """Correct top-k regardless of tie order: right count, in range, distinct, nothing larger left out."""
    picked = sel[sel >= 0].long()
    n = min(k, length)
    assert picked.numel() == n, (name, picked.numel(), n)
    assert picked.unique().numel() == n and int(picked.max()) < length, name
    row = score[:length]
    mask = torch.ones(length, dtype=torch.bool, device=score.device)
    mask[picked] = False
    if mask.any():
        assert float(row[picked].min()) >= float(row[mask].max()), name


@pytest.mark.parametrize("topk", [512, 2048])
@pytest.mark.parametrize("cols", [25_000, 65_536])
@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16])
def test_fast_topk_splitk_vs_single_pass(batch, cols, topk):
    """SGLANG_SM120_FAST_TOPK_SPLITK: split-K radix top-k selects the same set as the single-pass kernel (the switch-off path)."""
    from sglang.kernels.ops.elementwise.fast_topk import fast_topk

    gen = torch.Generator().manual_seed(batch * 7 + cols + topk)
    score = torch.randn((batch, cols), generator=gen).to(DEVICE)
    lengths = torch.randint(cols // 2, cols + 1, (batch,), generator=gen).to(torch.int32)
    lengths[0] = topk - 100  # shorter than k: every position is selected
    if batch > 1:  # exact tie straddling the boundary of row 1
        order = torch.sort(score[1, : lengths[1]], descending=True).indices
        score[1, order[topk]] = score[1, order[topk - 1]]
    lengths = lengths.to(DEVICE)
    split = fast_topk(score, lengths, topk, force_splitk=True)
    single = fast_topk(score, lengths, topk, force_splitk=False)
    for r in range(batch):
        n = int(lengths[r])
        _assert_valid_topk(f"splitk row {r}", score[r], n, split[r], topk)
        _assert_valid_topk(f"single row {r}", score[r], n, single[r], topk)
        if r != 1:
            assert set(split[r].tolist()) == set(single[r].tolist()), f"row {r}"


# --------------------------------------------------- GDN qkvzba views ----
@pytest.mark.parametrize("batch", [1, 2, 3, 4])
def test_gdn_qkvzba_views_equal_triton_split(batch):
    """SGLANG_SM120_GDN_QKVZBA_VIEWS: the zero-copy views hold the same values as the stock Triton split."""
    from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
        fused_qkvzba_split_reshape_cat_contiguous,
    )
    from sglang.srt.environ import envs

    gen = torch.Generator().manual_seed(batch)
    qkvz = torch.randn((batch, 2 * 16 * 128 + 2 * 48 * 128), generator=gen).to(torch.bfloat16).to(DEVICE)
    ba = torch.randn((batch, 2 * 48), generator=gen).to(torch.bfloat16).to(DEVICE)
    with envs.SGLANG_SM120_GDN_QKVZBA_VIEWS.override(True):
        fast = fused_qkvzba_split_reshape_cat_contiguous(qkvz, ba, 16, 48, 128, 128)
    with envs.SGLANG_SM120_GDN_QKVZBA_VIEWS.override(False):
        stock = fused_qkvzba_split_reshape_cat_contiguous(qkvz, ba, 16, 48, 128, 128)
    for name, f, s in zip(("qkv", "z", "b", "a"), fast, stock):
        assert f.shape == s.shape, (name, f.shape, s.shape)
        assert torch.equal(f, s), name


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
