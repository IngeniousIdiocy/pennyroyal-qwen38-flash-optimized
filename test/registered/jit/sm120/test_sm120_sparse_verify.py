"""Unit tests for speculative min_p verification fix and sparse sampled verify.

CPU tests cover:
- D1a: `apply_min_p_renorm_probs` parity against non-speculative target sampling,
  strict rejection of tokens below `min_p * max_prob`, zero-overhead skip when
  `min_p == 0`, and mixed-batch per-request `min_p`.
- D1b: `sparse_verify_width`, `_sparse_verify_kp` dispatch & fallback triggers,
  end-to-end `eagle_sample` routing (greedy, sparse, dense, penalties, grammar,
  rejection sampling fallback), sparse-vs-dense probability distribution parity
  across T / top_k / top_p / min_p / W / bs / BF16 ties / grammar `-inf` masks,
  equal-coin tree-walk equivalence (chains and branching trees), and Monte Carlo
  acceptance-rate & emitted-distribution statistical equivalence.

GPU tests (`@requires_sm120`) compare the Triton kernels (`sparse_target_probs`
with both `torch.topk` and `flashinfer.top_k`, and
`tree_speculative_sampling_target_only_sparse`) directly against `sgl_kernel`'s
dense CUDA verify kernels at realistic shapes up to V = 248,320 and KP = 256.
"""

from __future__ import annotations

import sys
import types
from contextlib import nullcontext

import pytest
import torch
import torch.nn.functional as F
from scipy.stats import chisquare

from sglang.kernels.ops.speculative.sparse_verify import (
    SPARSE_VERIFY_MAX_K,
    sparse_target_probs,
    sparse_target_probs_ref,
    sparse_verify_width,
    tree_speculative_sampling_target_only_sparse,
    tree_speculative_sampling_target_only_sparse_ref,
)
from sglang.srt.environ import envs
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.speculative import eagle_utils
from sglang.srt.speculative.eagle_utils import (
    _sparse_verify_kp,
    apply_min_p_renorm_probs,
    eagle_sample,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sm120_kernel_utils import DEVICE, requires_sm120

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")


# ------------------------------------------------------------------ helpers


def _dense_target_probs_ref(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    num_draft_tokens: int,
    apply_top_k: bool = True,
    apply_top_p: bool = True,
    apply_min_p: bool = True,
) -> torch.Tensor:
    """Exact full-vocabulary dense target probability chain:
    softmax(logits / T) -> tie-preserving top_k -> tie-preserving AIR top_p -> min_p.
    Matches FlashInfer top_k_renorm_prob + top_p_renorm_prob + apply_min_p_renorm_probs.
    """
    expanded_t = torch.repeat_interleave(
        temperatures.reshape(-1).float(), num_draft_tokens, dim=0
    ).unsqueeze(1)
    probs = F.softmax(logits.float() / expanded_t, dim=-1)

    if apply_top_k:
        expanded_k = torch.repeat_interleave(
            top_ks.reshape(-1), num_draft_tokens, dim=0
        )
        vocab = probs.shape[-1]
        for r in range(probs.shape[0]):
            k = int(expanded_k[r].item())
            if 1 <= k < vocab:
                top_vals = torch.topk(probs[r], k=k, largest=True, sorted=True).values
                pivot = top_vals[-1]
                row = torch.where(probs[r] >= pivot, probs[r], torch.zeros_like(probs[r]))
                probs[r] = row / row.sum()

    if apply_top_p:
        expanded_p = torch.repeat_interleave(
            top_ps.reshape(-1).float(), num_draft_tokens, dim=0
        )
        for r in range(probs.shape[0]):
            tp = float(expanded_p[r].item())
            if tp < 1.0:
                sorted_p, _ = torch.sort(probs[r], descending=True)
                cumsum = torch.cumsum(sorted_p, dim=0)
                hit = cumsum >= tp * sorted_p.sum()
                thr = sorted_p[hit].max() if hit.any() else torch.tensor(0.0, device=probs.device)
                row = torch.where(probs[r] >= thr, probs[r], torch.zeros_like(probs[r]))
                probs[r] = row / row.sum()

    if apply_min_p:
        probs = apply_min_p_renorm_probs(probs, min_ps, num_draft_tokens)

    return probs


def _dense_tree_verify_ref(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    retrive_index: torch.Tensor,
    retrive_next_token: torch.Tensor,
    retrive_next_sibling: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    threshold_single: float = 1.0,
    threshold_acc: float = 1.0,
) -> None:
    """Exact CPU mirror of `speculative_sampling.cuh:TreeSpeculativeSamplingTargetOnly`."""
    bs, num_draft_tokens = candidates.shape
    num_spec = accept_index.shape[1]
    vocab_size = target_probs.shape[-1]
    capped_threshold_acc = max(float(threshold_acc), 1e-9)
    draft_buf = draft_probs.clone()

    for bx in range(bs):
        coin = float(uniform_samples[bx, 0].item())
        last_accept_idx = int(retrive_index[bx, 0].item())
        accept_index[bx, 0] = last_accept_idx
        num_correct = 0
        cur_row = 0
        cur_index = 0
        prob_acc = 0.0

        for _ in range(1, num_spec):
            cur_index = int(retrive_next_token[bx, cur_index].item())
            while cur_index != -1:
                draft_index = int(retrive_index[bx, cur_index].item())
                tok = int(candidates[bx, cur_index].item())
                p_tok = float(target_probs[bx, cur_row, tok].item())
                prob_acc += p_tok
                if (coin <= prob_acc / capped_threshold_acc) or (p_tok >= threshold_single):
                    prob_acc = 0.0
                    cur_row = cur_index
                    coin = float(uniform_samples[bx, cur_index].item())
                    predicts[last_accept_idx] = tok
                    num_correct += 1
                    accept_index[bx, num_correct] = draft_index
                    last_accept_idx = draft_index
                    break
                else:
                    draft_buf[bx, cur_row, tok] = target_probs[bx, cur_row, tok]
                    cur_index = int(retrive_next_sibling[bx, cur_index].item())
            if cur_index == -1:
                break
        accept_token_num[bx] = num_correct

        coin_f = float(uniform_samples_for_final_sampling[bx].item())
        q_row = target_probs[bx, cur_row].float()
        if num_correct == num_spec - 1:
            w = q_row
        else:
            w = torch.clamp(q_row - draft_buf[bx, cur_row].float(), min=0.0)
        u = coin_f * float(w.sum().item())
        cum = torch.cumsum(w, dim=0)
        hit = (cum > u) & (w > 0)
        if hit.any():
            sampled = int(hit.nonzero(as_tuple=False)[0].item())
        else:
            pos = w > 0
            sampled = int(pos.nonzero(as_tuple=False)[-1].item()) if pos.any() else (vocab_size - 1)
        predicts[last_accept_idx] = sampled


def _scatter_sparse_probs(
    sparse_probs: torch.Tensor, sparse_idx: torch.Tensor, vocab_size: int
) -> torch.Tensor:
    dense = torch.zeros(
        (sparse_probs.shape[0], vocab_size),
        dtype=torch.float32,
        device=sparse_probs.device,
    )
    dense.scatter_(1, sparse_idx.to(torch.int64), sparse_probs.float())
    return dense


def _make_linear_chain_tree(bs: int, w: int, device: str = "cpu"):
    """Build standard topk=1 linear verify chain of width W (1 root + W-1 drafts)."""
    retrive_index = torch.arange(bs * w, dtype=torch.int64, device=device).view(bs, w)
    retrive_next_token = torch.full((bs, w), -1, dtype=torch.int64, device=device)
    retrive_next_token[:, :-1] = torch.arange(1, w, dtype=torch.int64, device=device)
    retrive_next_sibling = torch.full((bs, w), -1, dtype=torch.int64, device=device)
    return retrive_index, retrive_next_token, retrive_next_sibling


def _make_branching_tree(bs: int, device: str = "cpu"):
    """Build a depth-3 branching verify tree (7 nodes per request, topk=2):
    0 -> {1, 2}; 1 -> {3, 4}; 2 -> {5, 6}.
    """
    num_nodes = 7
    retrive_index = torch.arange(bs * num_nodes, dtype=torch.int64, device=device).view(bs, num_nodes)
    next_tok = torch.tensor([1, 3, 5, -1, -1, -1, -1], dtype=torch.int64, device=device)
    next_sib = torch.tensor([-1, 2, -1, 4, -1, 6, -1], dtype=torch.int64, device=device)
    return (
        retrive_index,
        next_tok.unsqueeze(0).expand(bs, -1).contiguous(),
        next_sib.unsqueeze(0).expand(bs, -1).contiguous(),
        3,  # max_tree_depth (root + 2 draft levels)
    )


def _make_fake_req(top_k: int, top_p: float = 0.95, min_p: float = 0.0, temperature: float = 1.0):
    return types.SimpleNamespace(
        sampling_params=types.SimpleNamespace(
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            temperature=temperature,
        )
    )


def _make_fake_batch(
    *,
    reqs,
    temperatures,
    top_ks,
    top_ps,
    min_ps,
    is_all_greedy=False,
    need_top_k=None,
    need_top_p=None,
    need_min_p=None,
    acc_additive_penalties=None,
    acc_scaling_penalties=None,
    logit_bias=None,
    vocab_size=256,
    device="cpu",
):
    bs = len(reqs)
    if need_top_k is None:
        need_top_k = any(r.sampling_params.top_k != TOP_K_ALL for r in reqs)
    if need_top_p is None:
        need_top_p = any(r.sampling_params.top_p != 1.0 for r in reqs)
    if need_min_p is None:
        need_min_p = any(r.sampling_params.min_p > 0.0 for r in reqs)
    sampling_info = types.SimpleNamespace(
        temperatures=torch.tensor(temperatures, dtype=torch.float32, device=device).view(-1, 1),
        top_ks=torch.tensor(top_ks, dtype=torch.int32, device=device),
        top_ps=torch.tensor(top_ps, dtype=torch.float32, device=device),
        min_ps=torch.tensor(min_ps, dtype=torch.float32, device=device),
        is_all_greedy=is_all_greedy,
        need_top_k_sampling=need_top_k,
        need_top_p_sampling=need_top_p,
        need_min_p_sampling=need_min_p,
        acc_additive_penalties=acc_additive_penalties,
        acc_scaling_penalties=acc_scaling_penalties,
        logit_bias=logit_bias,
        sampling_seed=None,
        vocab_size=vocab_size,
    )
    return types.SimpleNamespace(
        device=device,
        forward_mode=types.SimpleNamespace(is_idle=lambda: False),
        seq_lens=torch.full((bs,), 16, dtype=torch.int64, device=device),
        reqs=reqs,
        sampling_info=sampling_info,
    )


# ------------------------------------------------------------------ D1a: min_p


@pytest.mark.parametrize("min_p", [0.0, 0.05, 0.1, 0.5, 1.0])
@pytest.mark.parametrize("w", [4, 8, 16])
@pytest.mark.parametrize("bs", [1, 2, 4])
def test_min_p_renorm_matches_target_sampler(min_p, w, bs):
    """D1a: apply_min_p_renorm_probs matches non-speculative Sampler's min_p rule."""
    gen = torch.Generator().manual_seed(1000 + int(min_p * 100) + w * 7 + bs)
    vocab = 512
    logits = torch.randn((bs * w, vocab), generator=gen, dtype=torch.float32) * 2.0
    probs = F.softmax(logits, dim=-1)
    min_ps = torch.full((bs,), min_p, dtype=torch.float32)

    out = apply_min_p_renorm_probs(probs, min_ps, draft_token_num=w)

    # Non-speculative Sampler reference (sampler.py:598-605):
    # drop every entry strictly below min_p * max(row), then normalize.
    p_max = probs.amax(dim=-1, keepdim=True)
    expected = torch.where(probs >= p_max * min_p, probs, torch.zeros_like(probs))
    expected = expected / expected.sum(dim=-1, keepdim=True)

    assert torch.allclose(out, expected, atol=1e-7, rtol=1e-6)
    assert torch.allclose(out.sum(dim=-1), torch.ones(bs * w), atol=1e-6)
    if min_p > 0.0:
        below = probs < p_max * min_p
        assert (out[below] == 0.0).all(), "token below min_p * max_prob retained non-zero mass"
    if min_p == 0.0:
        assert torch.allclose(out, probs, atol=1e-7)


def test_min_p_rejects_tokens_below_threshold_in_verify():
    """D1a: verify with min_p=0.05 assigns zero probability to tokens < 0.05 * p_max
    and never accepts or emits them (whereas unfixed verify did)."""
    vocab = 64
    w = 4
    # Construct logits whose softmax puts exact probabilities:
    # tok 0: 0.60, tok 1: 0.38, tok 2: 0.02 (< 0.05 * 0.60 = 0.03), rest: ~0.
    base_probs = torch.full((vocab,), 1e-12, dtype=torch.float64)
    base_probs[0] = 0.60
    base_probs[1] = 0.38
    base_probs[2] = 0.02
    base_probs = base_probs / base_probs.sum()
    row_logits = torch.log(base_probs).to(torch.float32)
    logits = row_logits.unsqueeze(0).expand(w, vocab).contiguous()

    temps = torch.tensor([[1.0]])
    top_ks = torch.tensor([20], dtype=torch.int32)
    top_ps = torch.tensor([1.0])
    min_ps_off = torch.tensor([0.0])
    min_ps_on = torch.tensor([0.05])

    # Without min_p: tok 2 has ~0.02 probability.
    dense_no_minp = _dense_target_probs_ref(
        logits, temps, top_ks, top_ps, min_ps_off, w, apply_min_p=False
    )
    assert float(dense_no_minp[0, 2]) > 0.019

    # With min_p=0.05: tok 2 (< 0.03) is zeroed in BOTH dense and sparse verify.
    dense_with_minp = _dense_target_probs_ref(
        logits, temps, top_ks, top_ps, min_ps_on, w, apply_min_p=True
    )
    kp = sparse_verify_width(20)
    sp_probs, sp_idx = sparse_target_probs_ref(
        logits, temps, top_ks, top_ps, min_ps_on, w, kp, apply_top_p=False, apply_min_p=True
    )
    sparse_expanded = _scatter_sparse_probs(sp_probs, sp_idx, vocab)

    assert float(dense_with_minp[0, 2]) == 0.0
    assert float(sparse_expanded[0, 2]) == 0.0
    assert torch.allclose(dense_with_minp[0, :2], torch.tensor([0.60 / 0.98, 0.38 / 0.98]), atol=1e-6)
    assert torch.allclose(sparse_expanded, dense_with_minp, atol=1e-6)

    # Verify draft tok 2 is NEVER accepted even with a tiny coin (1e-6) and never emitted.
    retrive_index, retrive_next_token, retrive_next_sibling = _make_linear_chain_tree(1, w)
    candidates = torch.tensor([[0, 2, 0, 0]], dtype=torch.int64)
    coins = torch.full((1, w), 1e-6, dtype=torch.float32)

    # Without min_p, draft tok 2 WOULD be accepted because 1e-6 <= 0.02.
    pred_off = torch.zeros(w, dtype=torch.int32)
    acc_idx_off = torch.full((1, w), -1, dtype=torch.int32)
    acc_num_off = torch.empty(1, dtype=torch.int32)
    _dense_tree_verify_ref(
        pred_off,
        acc_idx_off,
        acc_num_off,
        candidates,
        retrive_index,
        retrive_next_token,
        retrive_next_sibling,
        coins,
        torch.tensor([0.5]),
        dense_no_minp.view(1, w, vocab),
        torch.zeros(1, w, vocab),
    )
    assert int(acc_num_off[0]) >= 1, "sanity: unfixed verify accepted sub-min_p draft"

    # With min_p=0.05, BOTH dense and sparse verify reject draft tok 2 and only emit {0, 1}.
    for coin_f in torch.linspace(0.0, 1.0 - 2**-24, steps=200):
        pred_d = torch.zeros(w, dtype=torch.int32)
        acc_idx_d = torch.full((1, w), -1, dtype=torch.int32)
        acc_num_d = torch.empty(1, dtype=torch.int32)
        _dense_tree_verify_ref(
            pred_d,
            acc_idx_d,
            acc_num_d,
            candidates,
            retrive_index,
            retrive_next_token,
            retrive_next_sibling,
            coins,
            coin_f.view(1),
            dense_with_minp.view(1, w, vocab),
            torch.zeros(1, w, vocab),
        )
        pred_s = torch.zeros(w, dtype=torch.int32)
        acc_idx_s = torch.full((1, w), -1, dtype=torch.int32)
        acc_num_s = torch.empty(1, dtype=torch.int32)
        tree_speculative_sampling_target_only_sparse_ref(
            pred_s,
            acc_idx_s,
            acc_num_s,
            candidates,
            retrive_index,
            retrive_next_token,
            retrive_next_sibling,
            coins,
            coin_f.view(1),
            sp_probs.view(1, w, kp),
            sp_idx.view(1, w, kp),
            vocab_size=vocab,
        )
        assert int(acc_num_d[0]) == 0
        assert int(acc_num_s[0]) == 0
        assert int(pred_d[0]) in (0, 1)
        assert int(pred_s[0]) == int(pred_d[0])


def test_min_p_mixed_batch_preserves_zero_min_p_rows():
    """Mixed batch: rows with min_p=0 are untouched while rows with min_p>0 are filtered."""
    gen = torch.Generator().manual_seed(42)
    bs, w, vocab = 4, 4, 128
    logits = torch.randn((bs * w, vocab), generator=gen) * 1.5
    probs = F.softmax(logits, dim=-1)
    min_ps = torch.tensor([0.0, 0.05, 0.2, 0.0], dtype=torch.float32)

    out = apply_min_p_renorm_probs(probs, min_ps, draft_token_num=w)
    # Requests 0 and 3 (min_p == 0.0) are preserved.
    assert torch.allclose(out[:w], probs[:w], atol=1e-7)
    assert torch.allclose(out[3 * w :], probs[3 * w :], atol=1e-7)
    # Requests 1 and 2 have strictly fewer or equal active tokens and zero mass below threshold.
    for req_idx, mp in ((1, 0.05), (2, 0.2)):
        sl = slice(req_idx * w, (req_idx + 1) * w)
        below = probs[sl] < probs[sl].amax(dim=-1, keepdim=True) * mp
        assert below.any()
        assert (out[sl][below] == 0.0).all()


# ------------------------------------------------------------------ D1b: width & fallback


@pytest.mark.parametrize(
    "max_top_k,expected_kp",
    [
        (-1, 0),
        (0, 0),
        (1, 16),
        (8, 16),
        (9, 32),
        (20, 32),
        (24, 32),
        (25, 64),
        (40, 64),
        (50, 64),
        (56, 64),
        (57, 128),
        (120, 128),
        (121, 256),
        (248, 256),
        (249, 0),
        (TOP_K_ALL, 0),
    ],
)
def test_sparse_verify_width_bounds(max_top_k, expected_kp):
    assert sparse_verify_width(max_top_k) == expected_kp


def test_sparse_verify_kp_dispatch_and_fallbacks(monkeypatch):
    """Exact switch gating and fallback triggers in `_sparse_verify_kp`."""
    spec_ns = types.SimpleNamespace(speculative_use_rejection_sampling=False)
    monkeypatch.setattr(eagle_utils, "get_spec", lambda: spec_ns)

    reqs_k20 = [_make_fake_req(top_k=20), _make_fake_req(top_k=1)]
    batch_k20 = _make_fake_batch(
        reqs=reqs_k20,
        temperatures=[1.0, 1.0],
        top_ks=[20, 1],
        top_ps=[0.95, 1.0],
        min_ps=[0.0, 0.0],
    )

    # Default (switch off) -> dense fallback.
    with envs.SGLANG_SM120_SPEC_SPARSE_VERIFY.override(False):
        assert _sparse_verify_kp(batch_k20, batch_k20.sampling_info, vocab_size=248320) == 0

    with envs.SGLANG_SM120_SPEC_SPARSE_VERIFY.override(True):
        # Supported mixed greedy + top_k=20 batch -> KP=32.
        assert _sparse_verify_kp(batch_k20, batch_k20.sampling_info, vocab_size=248320) == 32

        # Small vocab (< KP) -> dense fallback instead of torch.topk OOB.
        assert _sparse_verify_kp(batch_k20, batch_k20.sampling_info, vocab_size=16) == 0

        # top_k == -1 / TOP_K_ALL -> dense fallback.
        reqs_all = [_make_fake_req(top_k=TOP_K_ALL)]
        batch_all = _make_fake_batch(
            reqs=reqs_all, temperatures=[1.0], top_ks=[TOP_K_ALL], top_ps=[0.95], min_ps=[0.0]
        )
        assert _sparse_verify_kp(batch_all, batch_all.sampling_info, vocab_size=248320) == 0

        # Mixed batch [20, TOP_K_ALL] -> dense fallback.
        reqs_mix = [_make_fake_req(top_k=20), _make_fake_req(top_k=TOP_K_ALL)]
        batch_mix = _make_fake_batch(
            reqs=reqs_mix,
            temperatures=[1.0, 1.0],
            top_ks=[20, TOP_K_ALL],
            top_ps=[0.95, 0.95],
            min_ps=[0.0, 0.0],
        )
        assert _sparse_verify_kp(batch_mix, batch_mix.sampling_info, vocab_size=248320) == 0

        # Raw unnormalized top_k == -1 -> dense fallback.
        reqs_neg = [_make_fake_req(top_k=20), _make_fake_req(top_k=-1)]
        batch_neg = _make_fake_batch(
            reqs=reqs_neg,
            temperatures=[1.0, 1.0],
            top_ks=[20, -1],
            top_ps=[0.95, 0.95],
            min_ps=[0.0, 0.0],
            need_top_k=True,
        )
        assert _sparse_verify_kp(batch_neg, batch_neg.sampling_info, vocab_size=248320) == 0

        # top_k > SPARSE_VERIFY_MAX_K (248) -> dense fallback.
        reqs_big = [_make_fake_req(top_k=SPARSE_VERIFY_MAX_K + 1)]
        batch_big = _make_fake_batch(
            reqs=reqs_big,
            temperatures=[1.0],
            top_ks=[SPARSE_VERIFY_MAX_K + 1],
            top_ps=[0.95],
            min_ps=[0.0],
        )
        assert _sparse_verify_kp(batch_big, batch_big.sampling_info, vocab_size=248320) == 0

        # top_k == SPARSE_VERIFY_MAX_K (248) -> KP=256.
        reqs_max = [_make_fake_req(top_k=SPARSE_VERIFY_MAX_K)]
        batch_max = _make_fake_batch(
            reqs=reqs_max,
            temperatures=[1.0],
            top_ks=[SPARSE_VERIFY_MAX_K],
            top_ps=[0.95],
            min_ps=[0.0],
        )
        assert _sparse_verify_kp(batch_max, batch_max.sampling_info, vocab_size=248320) == 256

        # Rejection sampling enabled -> dense fallback.
        spec_ns.speculative_use_rejection_sampling = True
        assert _sparse_verify_kp(batch_k20, batch_k20.sampling_info, vocab_size=248320) == 0


def test_eagle_sample_end_to_end_dispatch_cpu(monkeypatch):
    """Exercise the real `eagle_sample` control flow on CPU:
    - greedy T=0 stays on greedy verify
    - sparse vs dense give identical outputs for equal coins (with min_p, penalties, grammar)
    - SGLANG_SM120_SPEC_SPARSE_TOPK flag flows through
    - min_p == 0 skips apply_min_p_renorm_probs (zero overhead)
    - unsupported top_k falls back cleanly to dense
    """
    import sglang.kernels.ops.speculative.sparse_verify as sv_mod

    vocab = 512
    bs, w = 2, 4
    gen = torch.Generator().manual_seed(777)
    base_logits = torch.randn((bs * w, vocab), generator=gen, dtype=torch.float32) * 2.0
    retrive_index, retrive_next_token, retrive_next_sibling = _make_linear_chain_tree(bs, w)
    # Use top-1 logits as drafts so some accept and some reject.
    draft_tokens = base_logits.argmax(dim=-1).to(torch.int64)
    fixed_coins = torch.rand((bs, w), generator=gen, dtype=torch.float32)
    fixed_coins_final = torch.rand((bs,), generator=gen, dtype=torch.float32)

    calls = {"sparse_probs": 0, "sparse_tree": 0, "dense_tree": 0, "min_p": 0, "greedy": 0, "fi_topk": []}

    def _mock_sparse_probs(**kwargs):
        calls["sparse_probs"] += 1
        calls["fi_topk"].append(kwargs["use_flashinfer_topk"])
        return sparse_target_probs_ref(
            logits=kwargs["logits"],
            temperatures=kwargs["temperatures"],
            top_ks=kwargs["top_ks"],
            top_ps=kwargs["top_ps"],
            min_ps=kwargs["min_ps"],
            num_draft_tokens=kwargs["num_draft_tokens"],
            kp=kwargs["kp"],
            apply_top_p=kwargs["apply_top_p"],
            apply_min_p=kwargs["apply_min_p"],
        )

    def _mock_sparse_tree(**kwargs):
        calls["sparse_tree"] += 1
        tree_speculative_sampling_target_only_sparse_ref(**kwargs)

    def _mock_dense_topk(probs, top_ks):
        out = probs.clone()
        for r in range(out.shape[0]):
            k = int(top_ks[r].item())
            if 1 <= k < out.shape[1]:
                pivot = torch.topk(out[r], k=k, largest=True, sorted=True).values[-1]
                row = torch.where(out[r] >= pivot, out[r], torch.zeros_like(out[r]))
                out[r] = row / row.sum()
        return out

    def _mock_dense_topp(probs, top_ps):
        out = probs.clone()
        for r in range(out.shape[0]):
            tp = float(top_ps[r].item())
            if tp < 1.0:
                sp, _ = torch.sort(out[r], descending=True)
                hit = torch.cumsum(sp, dim=0) >= tp * sp.sum()
                thr = sp[hit].max() if hit.any() else torch.tensor(0.0)
                row = torch.where(out[r] >= thr, out[r], torch.zeros_like(out[r]))
                out[r] = row / row.sum()
        return out

    def _mock_dense_tree(**kwargs):
        calls["dense_tree"] += 1
        kwargs.pop("deterministic", None)
        _dense_tree_verify_ref(**kwargs)

    orig_min_p = eagle_utils.apply_min_p_renorm_probs

    def _spy_min_p(*args, **kwargs):
        calls["min_p"] += 1
        return orig_min_p(*args, **kwargs)

    def _mock_greedy(**kwargs):
        calls["greedy"] += 1
        predicts = kwargs["predicts"]
        accept_index = kwargs["accept_index"]
        accept_token_num = kwargs["accept_token_num"]
        candidates = kwargs["candidates"]
        target_predict = kwargs["target_predict"]
        r_idx = kwargs["retrieve_index"]
        for b in range(candidates.shape[0]):
            accept_index[b, 0] = r_idx[b, 0]
            nc = 0
            for step in range(1, candidates.shape[1]):
                if int(candidates[b, step]) == int(target_predict[b, step - 1]):
                    predicts[r_idx[b, step - 1]] = int(candidates[b, step])
                    nc += 1
                    accept_index[b, nc] = r_idx[b, step]
                else:
                    break
            predicts[r_idx[b, nc]] = int(target_predict[b, nc])
            accept_token_num[b] = nc
        return predicts, accept_index, accept_token_num

    orig_sgl_kernel = sys.modules.get("sgl_kernel")
    fake_sgl_kernel = types.ModuleType("sgl_kernel")
    fake_sgl_kernel.top_k_renorm_prob = _mock_dense_topk
    fake_sgl_kernel.top_p_renorm_prob = _mock_dense_topp
    fake_sgl_kernel.tree_speculative_sampling_target_only = _mock_dense_tree
    fake_sgl_kernel.fast_topk = lambda x, k, dim=-1: torch.topk(x, k, dim=dim)
    if orig_sgl_kernel is not None:
        fake_sgl_kernel.__getattr__ = lambda name: getattr(orig_sgl_kernel, name)
    monkeypatch.setitem(sys.modules, "sgl_kernel", fake_sgl_kernel)

    monkeypatch.setattr(sv_mod, "sparse_target_probs", _mock_sparse_probs)
    monkeypatch.setattr(sv_mod, "tree_speculative_sampling_target_only_sparse", _mock_sparse_tree)
    monkeypatch.setattr(eagle_utils, "apply_min_p_renorm_probs", _spy_min_p)
    monkeypatch.setattr(eagle_utils, "verify_tree_greedy_func", _mock_greedy)
    monkeypatch.setattr(eagle_utils, "_is_cpu", False)
    monkeypatch.setattr(eagle_utils, "_is_npu", False)
    monkeypatch.setattr(eagle_utils, "_is_hip", False)
    monkeypatch.setattr(eagle_utils, "_is_xpu", False)
    monkeypatch.setattr(eagle_utils, "borrow_graph_pool", lambda user="": nullcontext())
    monkeypatch.setattr(
        eagle_utils,
        "_verify_coins",
        lambda **kwargs: (fixed_coins.clone(), fixed_coins_final.clone()),
    )
    spec_cfg = types.SimpleNamespace(
        speculative_use_rejection_sampling=False,
        speculative_accept_threshold_single=1.0,
        speculative_accept_threshold_acc=1.0,
    )
    monkeypatch.setattr(eagle_utils, "get_spec", lambda: spec_cfg)
    monkeypatch.setattr(
        "sglang.srt.distributed.get_tp_group",
        lambda: types.SimpleNamespace(world_size=1),
    )
    monkeypatch.setattr("sglang.srt.layers.dp_attention.is_dp_attention_enabled", lambda: False)

    def _make_verify_input():
        return types.SimpleNamespace(
            draft_token=draft_tokens.clone(),
            draft_token_num=w,
            max_tree_depth=w,
            tree_topk=1,
            retrieve_index=retrive_index.clone(),
            retrieve_next_token=retrive_next_token.clone(),
            retrieve_next_sibling=retrive_next_sibling.clone(),
            draft_probs=None,
        )

    # 1. Sampled batch with penalties + logit_bias + grammar_mask + min_p > 0:
    #    sparse and dense MUST produce identical outputs.
    additive_pen = torch.randn((bs, vocab), generator=gen, dtype=torch.float32) * 0.2
    logit_bias = torch.randn((bs, vocab), generator=gen, dtype=torch.float32) * 0.1

    class _MockGrammarMask:
        def apply(self, logits):
            # Mask out half the vocabulary to -inf.
            logits[:, vocab // 2 :] = float("-inf")

    reqs = [_make_fake_req(20, 0.95, 0.05, 0.8), _make_fake_req(50, 0.9, 0.1, 1.1)]
    batch_dense = _make_fake_batch(
        reqs=reqs,
        temperatures=[0.8, 1.1],
        top_ks=[20, 50],
        top_ps=[0.95, 0.9],
        min_ps=[0.05, 0.1],
        acc_additive_penalties=additive_pen,
        logit_bias=logit_bias,
        vocab_size=vocab,
    )
    batch_sparse = _make_fake_batch(
        reqs=reqs,
        temperatures=[0.8, 1.1],
        top_ks=[20, 50],
        top_ps=[0.95, 0.9],
        min_ps=[0.05, 0.1],
        acc_additive_penalties=additive_pen,
        logit_bias=logit_bias,
        vocab_size=vocab,
    )

    with envs.SGLANG_SM120_SPEC_SPARSE_VERIFY.override(False):
        pred_d, acc_d, idx_d = eagle_sample(
            _make_verify_input(),
            batch_dense,
            types.SimpleNamespace(next_token_logits=base_logits.clone()),
            grammar_mask=_MockGrammarMask(),
        )
    assert calls["dense_tree"] == 1
    assert calls["min_p"] == 1
    assert calls["sparse_probs"] == 0

    with (
        envs.SGLANG_SM120_SPEC_SPARSE_VERIFY.override(True),
        envs.SGLANG_SM120_SPEC_SPARSE_TOPK.override(True),
    ):
        pred_s, acc_s, idx_s = eagle_sample(
            _make_verify_input(),
            batch_sparse,
            types.SimpleNamespace(next_token_logits=base_logits.clone()),
            grammar_mask=_MockGrammarMask(),
        )
    assert calls["sparse_probs"] == 1
    assert calls["sparse_tree"] == 1
    assert calls["fi_topk"] == [True]
    assert torch.equal(acc_s, acc_d)
    assert torch.equal(idx_s, idx_d)
    assert torch.equal(pred_s, pred_d)
    # Grammar-masked tokens (>= vocab // 2) must never be emitted.
    valid_pos = idx_s[idx_s >= 0]
    assert (pred_s[valid_pos] < vocab // 2).all()

    # 2. Dense verify with min_p == 0 skips apply_min_p_renorm_probs (zero overhead).
    reqs_no_minp = [_make_fake_req(20, 0.95, 0.0, 1.0), _make_fake_req(20, 0.95, 0.0, 1.0)]
    batch_no_minp = _make_fake_batch(
        reqs=reqs_no_minp,
        temperatures=[1.0, 1.0],
        top_ks=[20, 20],
        top_ps=[0.95, 0.95],
        min_ps=[0.0, 0.0],
        vocab_size=vocab,
    )
    prev_minp_calls = calls["min_p"]
    with envs.SGLANG_SM120_SPEC_SPARSE_VERIFY.override(False):
        eagle_sample(
            _make_verify_input(),
            batch_no_minp,
            types.SimpleNamespace(next_token_logits=base_logits.clone()),
        )
    assert calls["min_p"] == prev_minp_calls

    # 3. Greedy batch (is_all_greedy=True) stays on greedy verify even with sparse switch ON.
    reqs_greedy = [_make_fake_req(1, 1.0, 0.0, 1.0), _make_fake_req(1, 1.0, 0.0, 1.0)]
    batch_greedy = _make_fake_batch(
        reqs=reqs_greedy,
        temperatures=[1.0, 1.0],
        top_ks=[1, 1],
        top_ps=[1.0, 1.0],
        min_ps=[0.0, 0.0],
        is_all_greedy=True,
        vocab_size=vocab,
    )
    with envs.SGLANG_SM120_SPEC_SPARSE_VERIFY.override(True):
        eagle_sample(
            _make_verify_input(),
            batch_greedy,
            types.SimpleNamespace(next_token_logits=base_logits.clone()),
        )
    assert calls["greedy"] == 1
    assert calls["sparse_probs"] == 1

    # 4. Unsupported top_k == TOP_K_ALL falls back to dense even when sparse switch ON.
    reqs_topk_all = [_make_fake_req(TOP_K_ALL, 0.95, 0.0, 1.0), _make_fake_req(20, 0.95, 0.0, 1.0)]
    batch_topk_all = _make_fake_batch(
        reqs=reqs_topk_all,
        temperatures=[1.0, 1.0],
        top_ks=[TOP_K_ALL, 20],
        top_ps=[0.95, 0.95],
        min_ps=[0.0, 0.0],
        vocab_size=vocab,
    )
    prev_dense_calls = calls["dense_tree"]
    with envs.SGLANG_SM120_SPEC_SPARSE_VERIFY.override(True):
        eagle_sample(
            _make_verify_input(),
            batch_topk_all,
            types.SimpleNamespace(next_token_logits=base_logits.clone()),
        )
    assert calls["dense_tree"] == prev_dense_calls + 1
    assert calls["sparse_probs"] == 1


# ------------------------------------------------------------------ D1b: prob parity grid


@pytest.mark.parametrize("temperature", [0.6, 1.0, 1.2])
@pytest.mark.parametrize("top_k", [1, 20, 50])
@pytest.mark.parametrize("top_p", [0.9, 0.95, 1.0])
@pytest.mark.parametrize("min_p", [0.0, 0.05, 0.1])
def test_sparse_vs_dense_target_probs_param_grid(temperature, top_k, top_p, min_p):
    """Exact probability-distribution equivalence across T, top_k, top_p, min_p."""
    bs, w, vocab = 2, 4, 512
    seed = int(temperature * 100) * 1000 + top_k * 10 + int(top_p * 100) + int(min_p * 100)
    gen = torch.Generator().manual_seed(seed)
    logits = torch.randn((bs * w, vocab), generator=gen, dtype=torch.float32) * 2.5

    temps = torch.full((bs, 1), temperature, dtype=torch.float32)
    top_ks = torch.full((bs,), top_k, dtype=torch.int32)
    top_ps = torch.full((bs,), top_p, dtype=torch.float32)
    min_ps = torch.full((bs,), min_p, dtype=torch.float32)

    kp = sparse_verify_width(top_k)
    assert kp > 0
    sp_probs, sp_idx = sparse_target_probs_ref(
        logits=logits,
        temperatures=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        min_ps=min_ps,
        num_draft_tokens=w,
        kp=kp,
        apply_top_p=(top_p < 1.0),
        apply_min_p=(min_p > 0.0),
    )
    sparse_dense = _scatter_sparse_probs(sp_probs, sp_idx, vocab)
    dense_ref = _dense_target_probs_ref(
        logits=logits,
        temperatures=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        min_ps=min_ps,
        num_draft_tokens=w,
        apply_top_k=True,
        apply_top_p=(top_p < 1.0),
        apply_min_p=(min_p > 0.0),
    )

    assert torch.equal(sparse_dense > 0, dense_ref > 0)
    max_diff = float((sparse_dense - dense_ref).abs().max().item())
    assert max_diff < 2e-6, f"max |dp|={max_diff:.3e}"


@pytest.mark.parametrize("w", [4, 8, 16])
@pytest.mark.parametrize("bs", [1, 2, 4])
def test_sparse_vs_dense_target_probs_width_and_batch_grid(w, bs):
    """Exact equivalence across verify widths W in (4, 8, 16) and batch sizes bs in (1, 2, 4),
    including heterogeneous per-request sampling params (greedy + sampled mixed)."""
    vocab = 1024
    gen = torch.Generator().manual_seed(5000 + w * 31 + bs)
    logits = torch.randn((bs * w, vocab), generator=gen, dtype=torch.float32) * 2.0

    # Mixed request parameters covering greedy (k=1), k=20, k=50, k=248.
    all_temps = [1.0, 0.6, 1.0, 1.2][:bs]
    all_ks = [1, 20, 50, 248][:bs]
    all_ps = [1.0, 0.9, 0.95, 1.0][:bs]
    all_minps = [0.0, 0.05, 0.1, 0.0][:bs]
    # For bs=1, test sampled (T=0.6, k=20, p=0.95, min_p=0.05).
    if bs == 1:
        all_temps, all_ks, all_ps, all_minps = [0.6], [20], [0.95], [0.05]

    temps = torch.tensor(all_temps, dtype=torch.float32).view(-1, 1)
    top_ks = torch.tensor(all_ks, dtype=torch.int32)
    top_ps = torch.tensor(all_ps, dtype=torch.float32)
    min_ps = torch.tensor(all_minps, dtype=torch.float32)

    kp = sparse_verify_width(max(all_ks))
    sp_probs, sp_idx = sparse_target_probs_ref(
        logits=logits,
        temperatures=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        min_ps=min_ps,
        num_draft_tokens=w,
        kp=kp,
        apply_top_p=any(p < 1.0 for p in all_ps),
        apply_min_p=any(m > 0.0 for m in all_minps),
    )
    sparse_dense = _scatter_sparse_probs(sp_probs, sp_idx, vocab)
    dense_ref = _dense_target_probs_ref(
        logits=logits,
        temperatures=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        min_ps=min_ps,
        num_draft_tokens=w,
        apply_top_k=True,
        apply_top_p=any(p < 1.0 for p in all_ps),
        apply_min_p=any(m > 0.0 for m in all_minps),
    )

    assert torch.equal(sparse_dense > 0, dense_ref > 0)
    assert float((sparse_dense - dense_ref).abs().max().item()) < 2e-6


def test_sparse_vs_dense_bf16_ties_and_grammar_neg_inf():
    """Exact support & probability match under BF16 ties at top-k/top-p boundaries
    and grammar-masked rows with fewer than top_k finite tokens."""
    vocab = 512
    w = 4
    bs = 2
    logits = torch.full((bs * w, vocab), -10.0, dtype=torch.bfloat16)

    # Row 0..3 (req 0, top_k=4): 6-way tie at rank 4 (fits inside KP=16 margin).
    for r in range(w):
        logits[r, 10] = 5.0
        logits[r, 20] = 4.0
        logits[r, 30] = 3.0
        for t in (40, 41, 42, 43, 44, 45):
            logits[r, t] = 2.0  # 6 tied tokens at the k=4 pivot

    # Row 4..7 (req 1, top_k=20): grammar allows only 3 tokens (rest -inf),
    # and row 6 allows only 1 token.
    logits[w:, :] = float("-inf")
    for r in range(w, 2 * w):
        logits[r, 5] = 6.0
        if r != w + 2:
            logits[r, 15] = 5.0
            logits[r, 25] = 4.0

    temps = torch.tensor([[1.0], [0.8]], dtype=torch.float32)
    top_ks = torch.tensor([4, 20], dtype=torch.int32)
    top_ps = torch.tensor([0.95, 0.95], dtype=torch.float32)
    min_ps = torch.tensor([0.05, 0.05], dtype=torch.float32)

    kp = sparse_verify_width(20)
    sp_probs, sp_idx = sparse_target_probs_ref(
        logits, temps, top_ks, top_ps, min_ps, w, kp, apply_top_p=True, apply_min_p=True
    )
    sparse_dense = _scatter_sparse_probs(sp_probs, sp_idx, vocab)
    dense_ref = _dense_target_probs_ref(
        logits, temps, top_ks, top_ps, min_ps, w, apply_top_k=True, apply_top_p=True, apply_min_p=True
    )

    assert torch.equal(sparse_dense > 0, dense_ref > 0)
    assert float((sparse_dense - dense_ref).abs().max().item()) < 2e-6
    # Verify single-allowed grammar row puts 1.0 on token 5.
    assert float(sparse_dense[w + 2, 5]) == pytest.approx(1.0, abs=1e-6)


# ------------------------------------------------------------------ D1b: tree walk & stats


@pytest.mark.parametrize("w", [4, 8, 16])
@pytest.mark.parametrize("bs", [1, 2, 4])
@pytest.mark.parametrize("idx_dtype", [torch.int64, torch.int32])
def test_sparse_vs_dense_chain_tree_walk_equal_coins(w, bs, idx_dtype):
    """Equal coins produce identical accept lengths, accept indices, and emitted
    tokens between sparse and dense verify on linear chains."""
    vocab = 512
    gen = torch.Generator().manual_seed(9000 + w * 13 + bs)
    logits = torch.randn((bs * w, vocab), generator=gen) * 2.5
    temps = torch.full((bs, 1), 0.8)
    top_ks = torch.full((bs,), 20, dtype=torch.int32)
    top_ps = torch.full((bs,), 0.95)
    min_ps = torch.full((bs,), 0.05)

    kp = sparse_verify_width(20)
    sp_probs, sp_idx = sparse_target_probs_ref(
        logits, temps, top_ks, top_ps, min_ps, w, kp, apply_top_p=True, apply_min_p=True
    )
    dense_probs = _scatter_sparse_probs(sp_probs, sp_idx, vocab).view(bs, w, vocab)

    retrive_index, retrive_next_token, retrive_next_sibling = _make_linear_chain_tree(bs, w)
    # Pick drafts from the top-2 logits so both accepts and rejects occur frequently.
    top2 = logits.view(bs, w, vocab).topk(2, dim=-1).indices
    pick = torch.randint(0, 2, (bs, w), generator=gen)
    candidates = top2.gather(-1, pick.unsqueeze(-1)).squeeze(-1).to(torch.int64)

    for trial in range(25):
        coins = torch.rand((bs, w), generator=gen, dtype=torch.float32)
        coins_final = torch.rand((bs,), generator=gen, dtype=torch.float32)

        pred_d = torch.zeros(bs * w, dtype=torch.int32)
        acc_idx_d = torch.full((bs, w), -1, dtype=torch.int32)
        acc_num_d = torch.empty(bs, dtype=torch.int32)
        _dense_tree_verify_ref(
            pred_d,
            acc_idx_d,
            acc_num_d,
            candidates,
            retrive_index,
            retrive_next_token,
            retrive_next_sibling,
            coins,
            coins_final,
            dense_probs,
            torch.zeros_like(dense_probs),
        )

        pred_s = torch.zeros(bs * w, dtype=torch.int32)
        acc_idx_s = torch.full((bs, w), -1, dtype=torch.int32)
        acc_num_s = torch.empty(bs, dtype=torch.int32)
        tree_speculative_sampling_target_only_sparse_ref(
            pred_s,
            acc_idx_s,
            acc_num_s,
            candidates,
            retrive_index,
            retrive_next_token,
            retrive_next_sibling,
            coins,
            coins_final,
            sp_probs.view(bs, w, kp),
            sp_idx.to(idx_dtype).view(bs, w, kp),
            vocab_size=vocab,
        )

        assert torch.equal(acc_num_s, acc_num_d), f"trial {trial}: accept_token_num mismatch"
        assert torch.equal(acc_idx_s, acc_idx_d), f"trial {trial}: accept_index mismatch"
        assert torch.equal(pred_s, pred_d), f"trial {trial}: predicts mismatch"


def test_sparse_vs_dense_branching_tree_and_edge_cases():
    """Branching tree (topk=2) with rejected siblings, threshold_acc=0 clamp,
    and degenerate/edge coin values (0.0, 1.0)."""
    bs, vocab = 2, 256
    retrive_index, retrive_next_token, retrive_next_sibling, depth = _make_branching_tree(bs)
    num_nodes = retrive_index.shape[1]

    gen = torch.Generator().manual_seed(31415)
    logits = torch.randn((bs * num_nodes, vocab), generator=gen) * 1.8
    temps = torch.tensor([[0.9], [1.1]])
    top_ks = torch.tensor([16, 20], dtype=torch.int32)
    top_ps = torch.tensor([0.95, 0.9])
    min_ps = torch.tensor([0.05, 0.0])

    kp = sparse_verify_width(20)
    sp_probs, sp_idx = sparse_target_probs_ref(
        logits, temps, top_ks, top_ps, min_ps, num_nodes, kp, apply_top_p=True, apply_min_p=True
    )
    dense_probs = _scatter_sparse_probs(sp_probs, sp_idx, vocab).view(bs, num_nodes, vocab)

    # Distinct top-2 sibling candidates at each level.
    top3 = logits.view(bs, num_nodes, vocab).topk(3, dim=-1).indices
    candidates = torch.zeros((bs, num_nodes), dtype=torch.int64)
    candidates[:, 1] = top3[:, 0, 0]
    candidates[:, 2] = top3[:, 0, 1]
    candidates[:, 3] = top3[:, 1, 0]
    candidates[:, 4] = top3[:, 1, 1]
    candidates[:, 5] = top3[:, 2, 0]
    candidates[:, 6] = top3[:, 2, 1]

    edge_coin_sets = [
        (torch.rand((bs, num_nodes), generator=gen), torch.rand((bs,), generator=gen), 1.0, 1.0),
        (torch.full((bs, num_nodes), 0.99999), torch.tensor([0.0, 1.0]), 1.0, 1.0),
        (torch.full((bs, num_nodes), 0.5), torch.tensor([1.0 - 2**-24, 0.5]), 0.8, 0.8),
        (torch.full((bs, num_nodes), 0.5), torch.tensor([0.5, 0.5]), 1.0, 0.0),
    ]
    for coins, coins_final, thr_s, thr_a in edge_coin_sets:
        pred_d = torch.zeros(bs * num_nodes, dtype=torch.int32)
        acc_idx_d = torch.full((bs, depth), -1, dtype=torch.int32)
        acc_num_d = torch.empty(bs, dtype=torch.int32)
        _dense_tree_verify_ref(
            pred_d,
            acc_idx_d,
            acc_num_d,
            candidates,
            retrive_index,
            retrive_next_token,
            retrive_next_sibling,
            coins,
            coins_final,
            dense_probs,
            torch.zeros_like(dense_probs),
            threshold_single=thr_s,
            threshold_acc=thr_a,
        )

        pred_s = torch.zeros(bs * num_nodes, dtype=torch.int32)
        acc_idx_s = torch.full((bs, depth), -1, dtype=torch.int32)
        acc_num_s = torch.empty(bs, dtype=torch.int32)
        tree_speculative_sampling_target_only_sparse_ref(
            pred_s,
            acc_idx_s,
            acc_num_s,
            candidates,
            retrive_index,
            retrive_next_token,
            retrive_next_sibling,
            coins,
            coins_final,
            sp_probs.view(bs, num_nodes, kp),
            sp_idx.view(bs, num_nodes, kp),
            vocab_size=vocab,
            threshold_single=thr_s,
            threshold_acc=thr_a,
        )

        assert torch.equal(acc_num_s, acc_num_d)
        assert torch.equal(acc_idx_s, acc_idx_d)
        assert torch.equal(pred_s, pred_d)


@pytest.mark.parametrize(
    "temperature,top_k,top_p,min_p",
    [
        (0.8, 20, 0.95, 0.05),
        (1.0, 50, 0.90, 0.10),
        (1.2, 20, 1.00, 0.00),
    ],
)
def test_statistical_acceptance_and_output_distribution(temperature, top_k, top_p, min_p):
    """Monte Carlo verification (N=20,000): sparse target-only verify preserves
    both the exact step-0 acceptance probability p(draft) and the exact marginal
    emitted-token distribution p (including min_p exclusion)."""
    vocab = 256
    w = 4
    n_draws = 20000
    gen = torch.Generator().manual_seed(2026 + top_k + int(min_p * 1000))
    row_logits = torch.randn((1, vocab), generator=gen, dtype=torch.float32) * 2.2
    logits = row_logits.expand(w, vocab).contiguous()

    temps = torch.tensor([[temperature]], dtype=torch.float32)
    top_ks = torch.tensor([top_k], dtype=torch.int32)
    top_ps = torch.tensor([top_p], dtype=torch.float32)
    min_ps = torch.tensor([min_p], dtype=torch.float32)

    kp = sparse_verify_width(top_k)
    sp_probs, sp_idx = sparse_target_probs_ref(
        logits, temps, top_ks, top_ps, min_ps, w, kp, apply_top_p=(top_p < 1.0), apply_min_p=(min_p > 0.0)
    )
    dense_p = _dense_target_probs_ref(
        logits, temps, top_ks, top_ps, min_ps, w, apply_top_k=True, apply_top_p=(top_p < 1.0), apply_min_p=(min_p > 0.0)
    )[0]

    # Pick draft token as the 2nd most probable token (non-trivial accept rate).
    draft_tok = int(sp_idx[0, 1].item())
    p_draft = float(dense_p[draft_tok].item())

    # Vectorized simulation of target-only verify at step 0 using the sparse support.
    coins = torch.rand(n_draws, generator=gen, dtype=torch.float32)
    coins_f = torch.rand(n_draws, generator=gen, dtype=torch.float32)

    idx_row = sp_idx[0]
    q_row = sp_probs[0]
    q_draft = float(q_row[idx_row == draft_tok].sum().item())
    assert q_draft == pytest.approx(p_draft, abs=1e-6)

    accepted = coins <= q_draft
    # Residual draw on rejection in token-id order:
    order = torch.argsort(idx_row, stable=True)
    tokens_ord = idx_row[order]
    w_res = torch.where(tokens_ord == draft_tok, torch.zeros_like(q_row), q_row[order])
    cum_res = torch.cumsum(w_res, dim=0)
    u = coins_f * w_res.sum()
    hit_idx = (cum_res.unsqueeze(0) > u.unsqueeze(1)).to(torch.int64).argmax(dim=-1)
    rejected_tokens = tokens_ord[hit_idx]
    emitted = torch.where(accepted, torch.full_like(rejected_tokens, draft_tok), rejected_tokens)

    # 1. Acceptance rate matches theoretical p(draft_tok) within 3.5 SE.
    emp_accept = float(accepted.float().mean().item())
    se = (p_draft * (1.0 - p_draft) / n_draws) ** 0.5
    assert abs(emp_accept - p_draft) <= max(3.5 * se, 0.005), (emp_accept, p_draft, se)

    # 2. Zero tokens emitted outside the exact filtered support (including min_p).
    counts = torch.bincount(emitted, minlength=vocab).to(torch.float64)
    assert (counts[dense_p == 0.0] == 0).all(), "emitted a zero-probability (excluded) token"

    # 3. Chi-squared goodness-of-fit on active tokens with expected count >= 5.
    expected = dense_p.to(torch.float64) * n_draws
    big = expected >= 5.0
    if int(big.sum()) >= 2:
        obs = counts[big].numpy()
        exp = expected[big].numpy()
        # Group tail into a single bin if any active tokens have expected < 5.
        tail_mask = (dense_p > 0.0) & (~big)
        if tail_mask.any() and float(expected[tail_mask].sum()) >= 5.0:
            obs = list(obs) + [float(counts[tail_mask].sum())]
            exp = list(exp) + [float(expected[tail_mask].sum())]
        else:
            exp = exp * (sum(obs) / sum(exp))
        _, p_val = chisquare(obs, f_exp=exp)
        assert p_val > 0.001, f"chi2 goodness-of-fit failed: p={p_val:.4g}"
    tv = 0.5 * float((counts / n_draws - dense_p.to(torch.float64)).abs().sum().item())
    assert tv < 0.02, f"total variation too large: {tv:.4f}"


# ------------------------------------------------------------------ SM120 GPU


@requires_sm120
@pytest.mark.parametrize("use_flashinfer_topk", [False, True])
@pytest.mark.parametrize(
    "temperature,top_k,top_p,min_p,w,bs",
    [
        (0.6, 20, 0.95, 0.0, 4, 1),
        (1.0, 20, 0.95, 0.05, 4, 2),
        (1.2, 50, 0.90, 0.10, 8, 2),
        (0.8, 248, 0.95, 0.05, 16, 4),
        (1.0, 1, 1.0, 0.0, 4, 1),
    ],
)
def test_gpu_sparse_target_probs_matches_dense_sgl_kernel(
    use_flashinfer_topk, temperature, top_k, top_p, min_p, w, bs
):
    """SM120 GPU: real Triton `sparse_target_probs` matches real `sgl_kernel`
    dense top_k_renorm_prob + top_p_renorm_prob + apply_min_p_renorm_probs."""
    from sgl_kernel import top_k_renorm_prob, top_p_renorm_prob

    vocab = 248320 if (bs == 1 and w == 4) else 8192
    gen = torch.Generator(device=DEVICE).manual_seed(12345 + top_k + w * 10 + bs)
    # Verify logits from LogitsProcessor are FP32.
    logits = torch.randn((bs * w, vocab), generator=gen, device=DEVICE, dtype=torch.float32) * 2.5

    temps = torch.full((bs, 1), temperature, device=DEVICE, dtype=torch.float32)
    top_ks = torch.full((bs,), top_k, device=DEVICE, dtype=torch.int32)
    top_ps = torch.full((bs,), top_p, device=DEVICE, dtype=torch.float32)
    min_ps = torch.full((bs,), min_p, device=DEVICE, dtype=torch.float32)

    kp = sparse_verify_width(top_k)
    sp_probs, sp_idx = sparse_target_probs(
        logits=logits,
        temperatures=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        min_ps=min_ps,
        num_draft_tokens=w,
        kp=kp,
        apply_top_p=(top_p < 1.0),
        apply_min_p=(min_p > 0.0),
        use_flashinfer_topk=use_flashinfer_topk,
    )
    sparse_dense = _scatter_sparse_probs(sp_probs, sp_idx, vocab)

    expanded_t = torch.repeat_interleave(temps, w, dim=0)
    dense_probs = F.softmax(logits / expanded_t, dim=-1)
    dense_probs = top_k_renorm_prob(
        dense_probs, torch.repeat_interleave(top_ks, w, dim=0)
    )
    if top_p < 1.0:
        dense_probs = top_p_renorm_prob(
            dense_probs, torch.repeat_interleave(top_ps, w, dim=0)
        )
    if min_p > 0.0:
        dense_probs = apply_min_p_renorm_probs(dense_probs, min_ps, w)

    assert torch.isfinite(sp_probs).all()
    assert torch.equal(sparse_dense > 0, dense_probs > 0)
    max_diff = float((sparse_dense - dense_probs).abs().max().item())
    assert max_diff < 5e-6, f"GPU sparse vs dense max |dp|={max_diff:.3e}"


@requires_sm120
@pytest.mark.parametrize("use_flashinfer_topk", [False, True])
def test_gpu_sparse_target_probs_bf16_ties(use_flashinfer_topk):
    """SM120 GPU: BF16 logits with explicit ties at the top-k boundary (within
    the KP tie margin) match dense sgl_kernel exactly."""
    from sgl_kernel import top_k_renorm_prob, top_p_renorm_prob

    bs, w, vocab = 1, 4, 8192
    logits = torch.full((bs * w, vocab), -12.0, device=DEVICE, dtype=torch.bfloat16)
    for r in range(w):
        logits[r, 10] = 6.0
        logits[r, 20] = 5.0
        logits[r, 30] = 4.0
        for t in (40, 41, 42, 43, 44):
            logits[r, t] = 3.0  # 5-way tie at rank 4 (within KP=16 margin)

    temps = torch.tensor([[1.0]], device=DEVICE, dtype=torch.float32)
    top_ks = torch.tensor([4], device=DEVICE, dtype=torch.int32)
    top_ps = torch.tensor([0.95], device=DEVICE, dtype=torch.float32)
    min_ps = torch.tensor([0.05], device=DEVICE, dtype=torch.float32)

    kp = sparse_verify_width(4)
    sp_probs, sp_idx = sparse_target_probs(
        logits=logits,
        temperatures=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        min_ps=min_ps,
        num_draft_tokens=w,
        kp=kp,
        apply_top_p=True,
        apply_min_p=True,
        use_flashinfer_topk=use_flashinfer_topk,
    )
    sparse_dense = _scatter_sparse_probs(sp_probs, sp_idx, vocab)

    dense_probs = F.softmax(logits / temps.repeat_interleave(w, dim=0), dim=-1)
    dense_probs = top_k_renorm_prob(dense_probs, top_ks.repeat_interleave(w, dim=0))
    dense_probs = top_p_renorm_prob(dense_probs, top_ps.repeat_interleave(w, dim=0))
    dense_probs = apply_min_p_renorm_probs(dense_probs, min_ps, w)

    assert torch.equal(sparse_dense > 0, dense_probs > 0)
    assert float((sparse_dense - dense_probs).abs().max().item()) < 5e-6


@requires_sm120
@pytest.mark.parametrize("w,bs,top_k", [(4, 1, 20), (8, 2, 50), (16, 4, 248)])
def test_gpu_tree_sampling_sparse_matches_dense_sgl_kernel(w, bs, top_k):
    """SM120 GPU: real Triton `tree_speculative_sampling_target_only_sparse`
    matches real CUDA `sgl_kernel.tree_speculative_sampling_target_only`."""
    from sgl_kernel import tree_speculative_sampling_target_only

    vocab = 8192
    gen = torch.Generator(device=DEVICE).manual_seed(67890 + w * 100 + bs * 10 + top_k)
    logits = torch.randn((bs * w, vocab), generator=gen, device=DEVICE, dtype=torch.float32) * 2.5
    temps = torch.full((bs, 1), 0.8, device=DEVICE, dtype=torch.float32)
    top_ks = torch.full((bs,), top_k, device=DEVICE, dtype=torch.int32)
    top_ps = torch.full((bs,), 0.95, device=DEVICE, dtype=torch.float32)
    min_ps = torch.full((bs,), 0.05, device=DEVICE, dtype=torch.float32)

    kp = sparse_verify_width(top_k)
    sp_probs, sp_idx = sparse_target_probs(
        logits=logits,
        temperatures=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        min_ps=min_ps,
        num_draft_tokens=w,
        kp=kp,
        apply_top_p=True,
        apply_min_p=True,
        use_flashinfer_topk=False,
    )
    dense_probs = _scatter_sparse_probs(sp_probs, sp_idx, vocab).view(bs, w, vocab)

    retrive_index, retrive_next_token, retrive_next_sibling = _make_linear_chain_tree(bs, w, device=DEVICE)
    candidates = sp_idx.view(bs, w, kp)[:, :, 0].to(torch.int64).contiguous()
    coins = torch.rand((bs, w), generator=gen, device=DEVICE, dtype=torch.float32)
    coins_final = torch.rand((bs,), generator=gen, device=DEVICE, dtype=torch.float32)

    pred_d = torch.zeros(bs * w, dtype=torch.int32, device=DEVICE)
    acc_idx_d = torch.full((bs, w), -1, dtype=torch.int32, device=DEVICE)
    acc_num_d = torch.empty(bs, dtype=torch.int32, device=DEVICE)
    tree_speculative_sampling_target_only(
        predicts=pred_d,
        accept_index=acc_idx_d,
        accept_token_num=acc_num_d,
        candidates=candidates,
        retrive_index=retrive_index,
        retrive_next_token=retrive_next_token,
        retrive_next_sibling=retrive_next_sibling,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=coins_final,
        target_probs=dense_probs,
        draft_probs=torch.zeros_like(dense_probs),
        threshold_single=1.0,
        threshold_acc=1.0,
        deterministic=True,
    )

    pred_s = torch.zeros(bs * w, dtype=torch.int32, device=DEVICE)
    acc_idx_s = torch.full((bs, w), -1, dtype=torch.int32, device=DEVICE)
    acc_num_s = torch.empty(bs, dtype=torch.int32, device=DEVICE)
    tree_speculative_sampling_target_only_sparse(
        predicts=pred_s,
        accept_index=acc_idx_s,
        accept_token_num=acc_num_s,
        candidates=candidates,
        retrive_index=retrive_index,
        retrive_next_token=retrive_next_token,
        retrive_next_sibling=retrive_next_sibling,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=coins_final,
        target_probs=sp_probs.view(bs, w, kp),
        target_index=sp_idx.view(bs, w, kp),
        vocab_size=vocab,
        threshold_single=1.0,
        threshold_acc=1.0,
    )

    assert torch.equal(acc_num_s, acc_num_d)
    assert torch.equal(acc_idx_s, acc_idx_d)
    assert torch.equal(pred_s, pred_d)


@requires_sm120
def test_gpu_branching_tree_sampling_sparse_matches_dense_sgl_kernel():
    """SM120 GPU: branching verify tree (topk=2, rejected siblings) matches
    real CUDA `sgl_kernel.tree_speculative_sampling_target_only`."""
    from sgl_kernel import tree_speculative_sampling_target_only

    bs, vocab = 2, 4096
    retrive_index, retrive_next_token, retrive_next_sibling, depth = _make_branching_tree(
        bs, device=DEVICE
    )
    num_nodes = retrive_index.shape[1]
    gen = torch.Generator(device=DEVICE).manual_seed(54321)
    logits = torch.randn((bs * num_nodes, vocab), generator=gen, device=DEVICE, dtype=torch.float32) * 2.0
    temps = torch.tensor([[0.9], [1.1]], device=DEVICE, dtype=torch.float32)
    top_ks = torch.tensor([20, 40], device=DEVICE, dtype=torch.int32)
    top_ps = torch.tensor([0.95, 0.90], device=DEVICE, dtype=torch.float32)
    min_ps = torch.tensor([0.05, 0.10], device=DEVICE, dtype=torch.float32)

    kp = sparse_verify_width(40)
    sp_probs, sp_idx = sparse_target_probs(
        logits=logits,
        temperatures=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        min_ps=min_ps,
        num_draft_tokens=num_nodes,
        kp=kp,
        apply_top_p=True,
        apply_min_p=True,
        use_flashinfer_topk=False,
    )
    dense_probs = _scatter_sparse_probs(sp_probs, sp_idx, vocab).view(bs, num_nodes, vocab)
    top2 = sp_idx.view(bs, num_nodes, kp)[:, :, :2].to(torch.int64)
    candidates = torch.zeros((bs, num_nodes), dtype=torch.int64, device=DEVICE)
    candidates[:, 1] = top2[:, 0, 0]
    candidates[:, 2] = top2[:, 0, 1]
    candidates[:, 3] = top2[:, 1, 0]
    candidates[:, 4] = top2[:, 1, 1]
    candidates[:, 5] = top2[:, 2, 0]
    candidates[:, 6] = top2[:, 2, 1]

    coins = torch.rand((bs, num_nodes), generator=gen, device=DEVICE, dtype=torch.float32)
    coins_final = torch.rand((bs,), generator=gen, device=DEVICE, dtype=torch.float32)

    pred_d = torch.zeros(bs * num_nodes, dtype=torch.int32, device=DEVICE)
    acc_idx_d = torch.full((bs, depth), -1, dtype=torch.int32, device=DEVICE)
    acc_num_d = torch.empty(bs, dtype=torch.int32, device=DEVICE)
    tree_speculative_sampling_target_only(
        predicts=pred_d,
        accept_index=acc_idx_d,
        accept_token_num=acc_num_d,
        candidates=candidates,
        retrive_index=retrive_index,
        retrive_next_token=retrive_next_token,
        retrive_next_sibling=retrive_next_sibling,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=coins_final,
        target_probs=dense_probs,
        draft_probs=torch.zeros_like(dense_probs),
        threshold_single=1.0,
        threshold_acc=1.0,
        deterministic=True,
    )

    pred_s = torch.zeros(bs * num_nodes, dtype=torch.int32, device=DEVICE)
    acc_idx_s = torch.full((bs, depth), -1, dtype=torch.int32, device=DEVICE)
    acc_num_s = torch.empty(bs, dtype=torch.int32, device=DEVICE)
    tree_speculative_sampling_target_only_sparse(
        predicts=pred_s,
        accept_index=acc_idx_s,
        accept_token_num=acc_num_s,
        candidates=candidates,
        retrive_index=retrive_index,
        retrive_next_token=retrive_next_token,
        retrive_next_sibling=retrive_next_sibling,
        uniform_samples=coins,
        uniform_samples_for_final_sampling=coins_final,
        target_probs=sp_probs.view(bs, num_nodes, kp),
        target_index=sp_idx.view(bs, num_nodes, kp),
        vocab_size=vocab,
        threshold_single=1.0,
        threshold_acc=1.0,
    )

    assert torch.equal(acc_num_s, acc_num_d)
    assert torch.equal(acc_idx_s, acc_idx_d)
    assert torch.equal(pred_s, pred_d)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
