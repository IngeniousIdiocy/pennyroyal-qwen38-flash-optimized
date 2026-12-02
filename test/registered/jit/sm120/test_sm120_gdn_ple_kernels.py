"""SM120 fused GDN decode (conv1d + gated delta rule + gated norm) and fused PLE post.

GDN layer: q/k 16 heads x 128, v 48 heads x 128 (mixed_qkv 10240), conv
kernel 4, BF16 conv and SSM state ([slots, 10240, 3] and [slots, 48, 128, 128]).
PLE layer (layer 2): hc_count 4 x hidden 2560, short conv kernel 4 with
dilation 3 (state 9 columns).
"""

import math
import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cuda_ci

from sm120_kernel_utils import (
    BF16_ULP,
    DEVICE,
    assert_within,
    requires_sm120,
)

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = requires_sm120


def _rmsnorm_err(x, dx, scale, group, eps):
    """First-order bound on |d(x / rms(x) * scale)| per element, rms over `group` columns."""
    xg, dxg = x.unflatten(-1, (-1, group)), dx.unflatten(-1, (-1, group))
    rms = torch.sqrt(xg.pow(2).mean(-1, keepdim=True) + eps)
    drms = torch.sqrt(dxg.pow(2).mean(-1, keepdim=True))
    return (scale.unflatten(-1, (-1, group)).abs() / rms * (dxg + xg.abs() * drms / rms)).flatten(-2)


# ----------------------------------------------------------- fused GDN ----
def _gdn_case(seed, dt_dtype):
    gen = torch.Generator().manual_seed(seed)
    r = lambda *s, std=1.0: (torch.randn(s, generator=gen) * std)  # noqa: E731
    slots = 8
    case = dict(
        mixed=r(1, 10240).to(torch.bfloat16),
        conv_state=r(slots, 10240, 3).to(torch.bfloat16),
        conv_w=r(10240, 4, std=0.3).to(torch.bfloat16),
        a=r(1, 48).to(torch.bfloat16),
        b=r(1, 48).to(torch.bfloat16),
        A_log=torch.log(torch.rand(48, generator=gen) * 15 + 1),
        dt_bias=r(48, std=0.5).to(dt_dtype),
        ssm=r(slots, 48, 128, 128, std=0.1).to(torch.bfloat16),
        idx=torch.tensor([5], dtype=torch.int32),
        z=r(1, 48, 128).to(torch.bfloat16),
        norm_w=(1 + 0.1 * r(128)).to(torch.bfloat16),
    )
    return {k: v.to(DEVICE) for k, v in case.items()}


def _gdn_reference(c):
    """FP64 conv + gated delta rule, with the conv output rounded to BF16 as both paths do.

    The stock Triton GDN decode is not the reference: on this case it is up to
    5e-3 from the FP64 result (136K state elements beyond 1 BF16 ulp), while
    the fused kernel stays within 1 ulp. The conv state comes from the stock
    causal_conv1d_update, since it is an exact shift.
    """
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update

    d = torch.float64
    conv_state = c["conv_state"].clone()
    causal_conv1d_update(c["mixed"].clone(), conv_state, c["conv_w"], None, "silu", conv_state_indices=c["idx"])
    slot = int(c["idx"][0])
    x = torch.cat([c["conv_state"][slot].to(d), c["mixed"][0].to(d)[:, None]], dim=1)
    act = F.silu((x * c["conv_w"].to(d)).sum(1)).to(torch.bfloat16)
    q, k, v = act.to(d)[:2048].view(16, 128), act.to(d)[2048:4096].view(16, 128), act.to(d)[4096:].view(48, 128)
    qn = (q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6)).repeat_interleave(3, 0) * 128**-0.5
    kn = (k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)).repeat_interleave(3, 0)
    g = torch.exp(-torch.exp(c["A_log"].to(d)) * F.softplus(c["a"][0].to(d) + c["dt_bias"].to(d)))
    beta = torch.sigmoid(c["b"][0].to(d))
    s = c["ssm"][slot].to(d) * g[:, None, None]  # [heads, v, k]
    u = (v - torch.einsum("hvk,hk->hv", s, kn)) * beta[:, None]
    s_new = s + u[:, :, None] * kn[:, None, :]
    ssm = c["ssm"].clone()
    ssm[slot] = s_new.to(torch.bfloat16)
    out = torch.einsum("hvk,hk->hv", s_new, qn)
    return act[None], out.reshape(1, 48, 128).float(), conv_state, ssm


@pytest.mark.parametrize("dt_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("fuse_norm,sigmoid", [(False, False), (True, False), (True, True)])
def test_fused_conv1d_gdn_decode(fuse_norm, sigmoid, dt_dtype):
    """SGLANG_SM120_FUSED_CONV_GDN (+ _NORM): output and both state updates vs an FP64 reference (conv state vs stock, exact)."""
    from sglang.kernels.ops.mamba.fused_conv1d_gdn_decode_sm120 import fused_conv1d_gdn_decode_sm120

    c = _gdn_case(seed=11, dt_dtype=dt_dtype)
    mixed_ref, o_ref, conv_ref, ssm_ref = _gdn_reference(c)
    slot = int(c["idx"][0])
    s_old = c["ssm"][slot].float()
    s_new = ssm_ref[slot].float()
    # The state update is decay * S_old + k (x) delta with decay <= 1, so its
    # terms are bounded by M = 2|S_old| + |S_new|. The reference rounds the
    # conv output (q, k, v) and the state to BF16; the fused kernel may not.
    # Allow a 1-ulp state flip plus four 2^-7 terms (q, k, v, state) of M.
    m_s = 2 * s_old.abs() + s_new.abs()
    q = mixed_ref[0, :2048].float().view(16, 128)
    qhat = (q / q.norm(dim=-1, keepdim=True)).repeat_interleave(3, dim=0) * 128**-0.5
    # The delta term beta * k[j] * (v - g * S_old k) mixes a whole state row:
    # 2^-7 errors in k and v move it by 2 * 2^-7 * beta |k[j]| (|v| + g sum |S_old| |k|).
    k = mixed_ref[0, 2048:4096].float().view(16, 128)
    khat = (k / k.norm(dim=-1, keepdim=True)).repeat_interleave(3, dim=0)
    v = mixed_ref[0, 4096:].float().view(48, 128)
    g = torch.exp(-torch.exp(c["A_log"].float()) * F.softplus(c["a"][0].float() + c["dt_bias"].float()))
    beta = torch.sigmoid(c["b"][0].float())
    row = v.abs() + g[:, None] * torch.einsum("hvk,hk->hv", s_old.abs(), khat.abs())
    d_delta = 2 * BF16_ULP * beta[:, None, None] * row[:, :, None] * khat.abs()[:, None, :]
    a_o = torch.einsum("hvk,hk->hv", 4 * BF16_ULP * m_s + d_delta, qhat.abs())
    o_bound = BF16_ULP * o_ref.abs() + a_o
    s_bound = BF16_ULP * s_new.abs() + 4 * BF16_ULP * m_s + d_delta

    conv_state, ssm = c["conv_state"].clone(), c["ssm"].clone()
    out = fused_conv1d_gdn_decode_sm120(
        mixed_qkv=c["mixed"], conv_state=conv_state, conv_w=c["conv_w"], a=c["a"], b=c["b"],
        A_log=c["A_log"], dt_bias=c["dt_bias"], ssm_state=ssm, cache_indices=c["idx"],
        z=c["z"], norm_w=c["norm_w"] if fuse_norm else c["A_log"], eps=1e-6, scale=128**-0.5,
        fuse_gated_norm=fuse_norm, is_sigmoid=sigmoid,
    ).float()
    # The conv state is a shift of BF16 inputs: exact.
    assert torch.equal(conv_state, conv_ref), "conv state"
    assert_within("ssm state", ssm[slot], s_new, s_bound)
    others = [i for i in range(ssm.shape[0]) if i != slot]
    assert torch.equal(ssm[others], c["ssm"][others]), "untouched SSM slots changed"
    if not fuse_norm:
        assert_within("gdn output", out, o_ref, o_bound)
        return
    gate = torch.sigmoid(c["z"].float()) if sigmoid else F.silu(c["z"].float())
    rms = torch.sqrt(o_ref.pow(2).mean(-1, keepdim=True) + 1e-6)
    y_ref = o_ref / rms * c["norm_w"].float() * gate
    y_bound = BF16_ULP * y_ref.abs() + _rmsnorm_err(o_ref, o_bound, c["norm_w"].float() * gate, 128, 1e-6)
    assert_within("gdn output + gated norm", out, y_ref, y_bound)


# ------------------------------------------------------------- PLE post ---
HC, HS = 4, 2560
D = HC * HS


def _ple_case(b, seed):
    gen = torch.Generator().manual_seed(seed)
    r = lambda *s, std=1.0: (torch.randn(s, generator=gen) * std)  # noqa: E731
    case = dict(
        key=r(b, D).to(torch.bfloat16), query=r(b, D).to(torch.bfloat16), value=r(b, HS).to(torch.bfloat16),
        nk=(0.1 * r(D)).to(torch.bfloat16), nq=(0.1 * r(D)).to(torch.bfloat16), nc=(0.1 * r(D)).to(torch.bfloat16),
        conv_w=r(D, 1, 4, std=0.3).to(torch.bfloat16), conv_state=r(16, D, 9).to(torch.bfloat16),
        # Slot 0 is the padding slot; the fused kernel never writes its state.
        idx=(torch.randperm(15, generator=gen)[:b] + 1).to(torch.int64),
    )
    return {k: v.to(DEVICE) for k, v in case.items()}


def _ple_norm(weight, x, eps):
    from sglang.srt.models.qwen4_exp import Qwen4ExpPLEGroupedNorm

    norm = Qwen4ExpPLEGroupedNorm(D, eps=eps, group_size=HS).to(device=DEVICE, dtype=torch.bfloat16)
    norm.weight.data.copy_(weight)
    return norm(x)


def _ple_reference(c, eps):
    """The model's decode fallback (qwen4_exp.py PLE forward + _short_conv), in its own BF16 steps."""
    from sglang.kernels.ops.qwen4_ple import can_fuse_qwen4_gate_value, fused_qwen4_gate_value

    b = c["key"].shape[0]
    kn = _ple_norm(c["nk"], c["key"], eps).view(b, HC, HS)
    qn = _ple_norm(c["nq"], c["query"], eps).view(b, HC, HS)
    gate = (kn * qn).sum(dim=-1, keepdim=True) / math.sqrt(HS)
    if can_fuse_qwen4_gate_value(gate, c["value"]):
        gv = fused_qwen4_gate_value(gate, c["value"])
    else:
        g = torch.sigmoid(gate.abs().clamp_min(1e-6).sqrt() * gate.sign())
        gv = g * c["value"].unsqueeze(-2)
    gv = gv.flatten(-2)
    gvn = _ple_norm(c["nc"], gv, eps)
    state = c["conv_state"].index_select(0, c["idx"])
    conv_in = torch.cat([state, gvn.unsqueeze(-1)], dim=-1)
    conv = F.conv1d(conv_in, c["conv_w"], bias=None, dilation=3, groups=D).squeeze(-1)
    out = gv + F.silu(conv)
    return dict(kn=kn.float(), qn=qn.float(), gate=gate.float(), gv=gv.float(), gvn=gvn.float(),
                conv=conv.float(), out=out.float(), next_state=conv_in[:, :, 1:])


@pytest.mark.parametrize("b", [1, 2, 3, 4, 8])
def test_fused_ple_post(b):
    """SGLANG_SM120_PLE_POST_FUSE: output and short-conv state vs the model's unfused decode path."""
    from sglang.kernels.ops.elementwise.qwen4_ple_post_sm120 import (
        can_fuse_qwen4_ple_post_sm120,
        fused_qwen4_ple_post_sm120,
    )

    eps = 1e-6
    c = _ple_case(b, seed=20 + b)
    ref = _ple_reference(c, eps)
    # Error budget, each a 1-ulp (2^-7) difference at a BF16 rounding the
    # fallback makes and the fused kernel may place differently:
    # gate: the two norm outputs and the products (2^-6 of sum |kn qn| / sqrt(2560)) and the sum (2^-7 |gate|);
    # sign-sqrt then sigmoid' <= 1/4, using |sqrt a - sqrt b| <= sqrt|a - b| near zero;
    # gated value, its norm, the conv output and the SiLU output, then one ulp of the result.
    g_abs = (ref["kn"].abs() * ref["qn"].abs()).sum(-1, keepdim=True) / math.sqrt(HS)
    d_gate = 2.0**-6 * g_abs + BF16_ULP * ref["gate"].abs()
    d_sig = 0.25 * torch.minimum(d_gate / (2 * ref["gate"].abs().sqrt().clamp_min(1e-12)), d_gate.sqrt())
    d_gv = (d_sig * c["value"].float().abs().unsqueeze(-2)).flatten(-2) + BF16_ULP * ref["gv"].abs()
    d_gvn = _rmsnorm_err(ref["gv"], d_gv, 1 + c["nc"].float(), HS, eps) + BF16_ULP * ref["gvn"].abs()
    w_new = c["conv_w"][:, 0, 3].float().abs()
    d_conv = w_new * d_gvn + BF16_ULP * ref["conv"].abs()
    bound = BF16_ULP * ref["out"].abs() + d_gv + 1.1 * d_conv + BF16_ULP * F.silu(ref["conv"]).abs()

    conv_state = c["conv_state"].clone()
    args = (c["key"], c["query"], c["value"], c["nk"], c["nq"], c["nc"], c["conv_w"], conv_state, c["idx"])
    assert can_fuse_qwen4_ple_post_sm120(*args, HC, HS, 4, 3)
    out = fused_qwen4_ple_post_sm120(*args, eps)
    assert_within(f"ple post b={b}", out, ref["out"], bound)
    new = conv_state.index_select(0, c["idx"])
    assert torch.equal(new[:, :, :8], ref["next_state"][:, :, :8]), "state shift must be exact"
    assert_within(f"ple new state column b={b}", new[:, :, 8], ref["gvn"], d_gvn)
    untouched = torch.ones(16, dtype=torch.bool, device=DEVICE)
    untouched[c["idx"]] = False
    assert torch.equal(conv_state[untouched], c["conv_state"][untouched])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
