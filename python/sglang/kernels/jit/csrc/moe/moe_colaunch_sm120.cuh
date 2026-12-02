#pragma once

#include "moe_w4a16_marlin_gemv_sm120.cuh"

namespace sglang {

namespace colaunch {

SGL_DEVICE __half2 cvt_e4m3x2_to_f16x2(uint16_t raw) {
  uint32_t out_bits;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out_bits) : "h"(raw));
  return *reinterpret_cast<__half2*>(&out_bits);
}

SGL_DEVICE float ue8m0_to_fp32(uint8_t e) {
  return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

SGL_DEVICE float bf16_dot8(uint4 xv, uint4 wv) {
  const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
  const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 xf = __bfloat1622float2(x2[i]);
    float2 wf = __bfloat1622float2(w2[i]);
    acc = fmaf(xf.x, wf.x, acc);
    acc = fmaf(xf.y, wf.y, acc);
  }
  return acc;
}

SGL_DEVICE void unpack_fp8x16_to_f2(const uint4 w_vec, float2 wf[8]) {
  const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&w_vec);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    wf[i] = __half22float2(cvt_e4m3x2_to_f16x2(w16[i]));
  }
}

SGL_DEVICE float dot16_bf16_f2(const uint4 x_lo, const uint4 x_hi, const float2 wf[8]) {
  const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&x_lo);
  const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&x_hi);
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 xf = __bfloat1622float2(x0[i]);
    acc = fmaf(xf.x, wf[i].x, acc);
    acc = fmaf(xf.y, wf[i].y, acc);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 xf = __bfloat1622float2(x1[i]);
    acc = fmaf(xf.x, wf[i + 4].x, acc);
    acc = fmaf(xf.y, wf[i + 4].y, acc);
  }
  return acc;
}

SGL_DEVICE void dot16_bf16_dual_f2(
    const uint4 x_lo,
    const uint4 x_hi,
    const float2 wg[8],
    const float2 wu[8],
    float& dot_g,
    float& dot_u) {
  const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&x_lo);
  const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&x_hi);
  float ag = 0.0f, au = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 xf = __bfloat1622float2(x0[i]);
    ag = fmaf(xf.x, wg[i].x, ag);
    ag = fmaf(xf.y, wg[i].y, ag);
    au = fmaf(xf.x, wu[i].x, au);
    au = fmaf(xf.y, wu[i].y, au);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 xf = __bfloat1622float2(x1[i]);
    ag = fmaf(xf.x, wg[i + 4].x, ag);
    ag = fmaf(xf.y, wg[i + 4].y, ag);
    au = fmaf(xf.x, wu[i + 4].x, au);
    au = fmaf(xf.y, wu[i + 4].y, au);
  }
  dot_g = ag;
  dot_u = au;
}

// ============================================================================
// KERNEL 1: Co-launched Router GEMV (128 CTAs) + Shared Expert Up+SiLU (640 CTAs)
// Total grid = 768 CTAs x 160 threads on current_stream (ZERO alt_stream fork!)
// ============================================================================
struct MoeRouterSharedUpParams {
  const __nv_bfloat16* __restrict__ x;         // [M, 2560]
  const __nv_bfloat16* __restrict__ router_w;  // [512, 2560] BF16
  float* __restrict__ logits_buf;              // [M, 512] FP32 (BF16-rounded exact!)
  const uint8_t* __restrict__ sh_gu_w;         // [1280, 2560] FP8
  const void* __restrict__ sh_gu_s;            // [1280, 80] UE8M0 or [1280] FP32 (row-wise)
  __nv_bfloat16* __restrict__ sh_mid;          // [M, 640] BF16
};

template <int kM, bool kRowwise, bool kUsePDL>
__global__ __launch_bounds__(160) void moe_router_shared_up_160t_pdl_kernel(
    const MoeRouterSharedUpParams __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t K = 2560;
  constexpr uint32_t kRouterCtas = 128;
  constexpr uint32_t kNHalf = 640;
  const uint32_t bid = blockIdx.x;
  const uint32_t tid = threadIdx.x;  // 0..159
  const uint32_t warp_id = tid >> 5; // 0..4
  const uint32_t lane = tid & 31;

  if (bid < kRouterCtas) {
    const uint32_t n0 = bid * 4;
    const uint32_t t_off = tid << 3;
    const __nv_bfloat16* __restrict__ w0 = params.router_w + static_cast<int64_t>(n0) * K + t_off;
    const __nv_bfloat16* __restrict__ w1 = w0 + K;
    const __nv_bfloat16* __restrict__ w2 = w0 + 2 * K;
    const __nv_bfloat16* __restrict__ w3 = w0 + 3 * K;

    const uint4 wv0_0 = *reinterpret_cast<const uint4*>(w0);
    const uint4 wv1_0 = *reinterpret_cast<const uint4*>(w1);
    const uint4 wv2_0 = *reinterpret_cast<const uint4*>(w2);
    const uint4 wv3_0 = *reinterpret_cast<const uint4*>(w3);

    PDLWaitPrimary<kUsePDL>();

    float a0[kM], a1[kM], a2[kM], a3[kM];
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const uint4 xv = *reinterpret_cast<const uint4*>(params.x + static_cast<int64_t>(m) * K + t_off);
      a0[m] = bf16_dot8(xv, wv0_0);
      a1[m] = bf16_dot8(xv, wv1_0);
      a2[m] = bf16_dot8(xv, wv2_0);
      a3[m] = bf16_dot8(xv, wv3_0);
    }

    const uint4 wv0_1 = *reinterpret_cast<const uint4*>(w0 + 1280);
    const uint4 wv1_1 = *reinterpret_cast<const uint4*>(w1 + 1280);
    const uint4 wv2_1 = *reinterpret_cast<const uint4*>(w2 + 1280);
    const uint4 wv3_1 = *reinterpret_cast<const uint4*>(w3 + 1280);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const uint4 xv = *reinterpret_cast<const uint4*>(params.x + static_cast<int64_t>(m) * K + 1280 + t_off);
      a0[m] += bf16_dot8(xv, wv0_1);
      a1[m] += bf16_dot8(xv, wv1_1);
      a2[m] += bf16_dot8(xv, wv2_1);
      a3[m] += bf16_dot8(xv, wv3_1);
    }

    __shared__ float smem[4][5][kM];
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      float v0 = warp::reduce_sum(a0[m]);
      float v1 = warp::reduce_sum(a1[m]);
      float v2 = warp::reduce_sum(a2[m]);
      float v3 = warp::reduce_sum(a3[m]);
      if (lane == 0) {
        smem[0][warp_id][m] = v0;
        smem[1][warp_id][m] = v1;
        smem[2][warp_id][m] = v2;
        smem[3][warp_id][m] = v3;
      }
    }
    __syncthreads();

    if (tid < kM * 4) {
      const uint32_t r = tid & 3;
      const uint32_t m = tid >> 2;
      float tot = smem[r][0][m] + smem[r][1][m] + smem[r][2][m] + smem[r][3][m] + smem[r][4][m];
      params.logits_buf[m * 512 + n0 + r] = __bfloat162float(__float2bfloat16(tot));
    }

    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  // Shared Expert Up + SiLU (bid 128..767 -> n = 0..639)
  const uint32_t n = bid - kRouterCtas;
  constexpr uint32_t kKScales = K >> 5;  // 80
  const uint32_t t_byte_off = tid << 4;
  const uint32_t t_blk_off = tid >> 1;

  const int64_t row_g = static_cast<int64_t>(n);
  const int64_t row_u = static_cast<int64_t>(n + kNHalf);

  const uint4 wg_vec = sm120_ld_moe_u4<true>(params.sh_gu_w + row_g * K + t_byte_off);
  const uint4 wu_vec = sm120_ld_moe_u4<true>(params.sh_gu_w + row_u * K + t_byte_off);

  float scale_g = 1.0f;
  float scale_u = 1.0f;
  if constexpr (kRowwise) {
    if (tid < kM) {
      const float* __restrict__ s_f32 = static_cast<const float*>(params.sh_gu_s);
      scale_g = s_f32[row_g];
      scale_u = s_f32[row_u];
    }
  } else {
    const uint8_t* __restrict__ s_u8 = static_cast<const uint8_t*>(params.sh_gu_s);
    const uint8_t sg_u8 = __ldg(s_u8 + row_g * kKScales + t_blk_off);
    const uint8_t su_u8 = __ldg(s_u8 + row_u * kKScales + t_blk_off);
    scale_g = ue8m0_to_fp32(sg_u8);
    scale_u = ue8m0_to_fp32(su_u8);
  }
  float2 wg_f[8], wu_f[8];
  unpack_fp8x16_to_f2(wg_vec, wg_f);
  unpack_fp8x16_to_f2(wu_vec, wu_f);

  PDLWaitPrimary<kUsePDL>();

  float acc_g[kM], acc_u[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const __nv_bfloat16* xm = params.x + static_cast<int64_t>(m) * K + t_byte_off;
    const uint4 x_lo = *reinterpret_cast<const uint4*>(xm);
    const uint4 x_hi = *reinterpret_cast<const uint4*>(xm + 8);
    float dg, du;
    dot16_bf16_dual_f2(x_lo, x_hi, wg_f, wu_f, dg, du);
    if constexpr (kRowwise) {
      acc_g[m] = dg;
      acc_u[m] = du;
    } else {
      acc_g[m] = dg * scale_g;
      acc_u[m] = du * scale_u;
    }
  }

  __shared__ float smem_g[kM][5];
  __shared__ float smem_u[kM][5];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    float vg = warp::reduce_sum(acc_g[m]);
    float vu = warp::reduce_sum(acc_u[m]);
    if (lane == 0) {
      smem_g[m][warp_id] = vg;
      smem_u[m][warp_id] = vu;
    }
  }
  __syncthreads();

  if (tid < kM) {
    float g = smem_g[tid][0] + smem_g[tid][1] + smem_g[tid][2] + smem_g[tid][3] + smem_g[tid][4];
    float u = smem_u[tid][0] + smem_u[tid][1] + smem_u[tid][2] + smem_u[tid][3] + smem_u[tid][4];
    if constexpr (kRowwise) {
      g *= scale_g;
      u *= scale_u;
    }
    const float sg = g / (1.0f + __expf(-g));
    params.sh_mid[static_cast<int64_t>(tid) * kNHalf + n] = __float2bfloat16(sg * u);
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// KERNEL 2: Co-launched W13tk (400 CTAs) + Shared Expert Down (320 CTAs)
// Total grid = (720, M) x 160 threads on current_stream (ZERO alt_stream!)
// - bid < 400: exact W13tk_m7 (40 subtiles x 10 expert slots)
// - bid >= 400: exact shared_down (2560 x 640 MXFP8 or row-wise FP8: 8 rows/CTA x 20 thr/row)
// - Optional early PDL trigger at kt==kTriggerKT so W2_from_logits prefetches experts during drain!
// ============================================================================
struct MoeW13SharedDownParams {
  // W13tk fields
  const __nv_bfloat16* __restrict__ x;         // [M, 2560]
  const uint32_t* __restrict__ w13;            // [E, 160, 2560] int32
  const uint8_t* __restrict__ w13_scale;       // [E, 160, 1280]
  const __nv_bfloat16* __restrict__ w13_gscale;         // [E]
  const float* __restrict__ logits_buf;        // [M, 512]
  int32_t* __restrict__ topk_ids;              // [M, 10]
  float* __restrict__ topk_weights;            // [M, 10]
  __nv_bfloat16* __restrict__ inter_out;       // [M, 10, 640]
  uint32_t renormalize;
  // Shared down fields
  const __nv_bfloat16* __restrict__ sh_mid;    // [M, 640]
  const uint8_t* __restrict__ sh_dn_w;         // [2560, 640] FP8
  const void* __restrict__ sh_dn_s;            // [2560, 20] UE8M0 or [2560] FP32 (row-wise)
  __nv_bfloat16* __restrict__ sh_out;          // [M, 2560]
};

template <int kTriggerKT, bool kRowwise, bool kUsePDL>
__global__ __launch_bounds__(160) void moe_w13tk_shared_down_160t_pdl_kernel(
    const MoeW13SharedDownParams __grid_constant__ params) {
  using namespace device;
  const uint32_t bid = blockIdx.x;   // 0..719
  const uint32_t m = blockIdx.y;     // 0..M-1
  const uint32_t tid = threadIdx.x;  // 0..159

  if (bid >= 400) {
    // Shared Expert Down: 320 CTAs x 8 rows/CTA = 2560 output rows; 20 threads/row
    const uint32_t s_bid = bid - 400;
    const uint32_t row_in_cta = tid / 20u;     // 0..7
    const uint32_t blk_in_row = tid - row_in_cta * 20u;  // 0..19 (32 elements per thread!)
    const uint32_t out_row = s_bid * 8 + row_in_cta;
    const uint32_t k_off = blk_in_row * 32;

    // Pre-PDL static weight + scale prefetch
    const uint8_t* wr = params.sh_dn_w + static_cast<int64_t>(out_row) * 640 + k_off;
    const uint4 wv0 = sm120_ld_moe_u4<true>(wr);
    const uint4 wv1 = sm120_ld_moe_u4<true>(wr + 16);
    float sc = 1.0f;
    if constexpr (kRowwise) {
      if (tid < 8u) {
        sc = static_cast<const float*>(params.sh_dn_s)[s_bid * 8u + tid];
      }
    } else {
      const uint8_t sc_u8 = __ldg(
          static_cast<const uint8_t*>(params.sh_dn_s) + static_cast<int64_t>(out_row) * 20 +
          blk_in_row);
      sc = ue8m0_to_fp32(sc_u8);
    }
    float2 wf0[8], wf1[8];
    unpack_fp8x16_to_f2(wv0, wf0);
    unpack_fp8x16_to_f2(wv1, wf1);

    PDLWaitPrimary<kUsePDL>();
    if constexpr (kTriggerKT >= 0 && kTriggerKT < 16) {
      // Trigger early so W2 can launch once W13tk CTAs also reach kTriggerKT!
      PDLTriggerSecondary<kUsePDL>();
    }

    const __nv_bfloat16* xm = params.sh_mid + static_cast<int64_t>(m) * 640 + k_off;
    const uint4 x0 = *reinterpret_cast<const uint4*>(xm);
    const uint4 x1 = *reinterpret_cast<const uint4*>(xm + 8);
    const uint4 x2 = *reinterpret_cast<const uint4*>(xm + 16);
    const uint4 x3 = *reinterpret_cast<const uint4*>(xm + 24);
    float partial = dot16_bf16_f2(x0, x1, wf0) + dot16_bf16_f2(x2, x3, wf1);
    if constexpr (!kRowwise) {
      partial *= sc;
    }

    __shared__ float s_dn[8][20];
    s_dn[row_in_cta][blk_in_row] = partial;
    __syncthreads();

    if (tid < 8) {
      float sum = 0.0f;
#pragma unroll
      for (int c = 0; c < 20; ++c) sum += s_dn[tid][c];
      if constexpr (kRowwise) {
        sum *= sc;
      }
      params.sh_out[static_cast<int64_t>(m) * 2560 + s_bid * 8 + tid] = __float2bfloat16(sum);
    }

    if constexpr (kTriggerKT < 0 || kTriggerKT >= 16) {
      PDLTriggerSecondary<kUsePDL>();
    }
    return;
  }

  // W13tk_m7 path (bid 0..399 -> subtile_global = bid % 40, slot = bid / 40)
  // Using exact moe_w4a16_w13_nosmem_v9_with_topk_kernel<2560, 640, 4, 160, kUsePDL, 2, true> geometry!
  constexpr uint32_t kK = 2560;
  constexpr uint32_t kNHalf = 640;
  constexpr uint32_t kTileDiv = 4;
  constexpr uint32_t kThreads = 160;
  constexpr uint32_t kPipeDepth = 2;
  constexpr uint32_t kLocalThCount = 8;
  constexpr uint32_t kNumKW = kThreads / kLocalThCount;  // 20
  constexpr uint32_t kKTiles = kK >> 4;                  // 160
  constexpr uint32_t kKTilesPerW = kKTiles / kNumKW;     // 8
  constexpr uint32_t kNHalfTiles = kNHalf >> 6;          // 10
  constexpr uint32_t kNFullTiles = kNHalfTiles * 2;      // 20

  const uint32_t slot = bid / 40u;                // 0..9
  const uint32_t subtile_global = bid - slot * 40u;  // 0..39
  const uint32_t n_tile = subtile_global / kTileDiv;
  const uint32_t sub_idx = subtile_global - n_tile * kTileDiv;
  const uint32_t k_worker = tid / kLocalThCount;
  const uint32_t local_th = tid - k_worker * kLocalThCount;
  const uint32_t th_id = sub_idx * kLocalThCount + local_th;
  const uint32_t tc_col = th_id >> 2;
  const uint32_t local_col = local_th >> 2;
  const uint32_t rp = th_id & 3;

  PDLWaitPrimary<kUsePDL>();

  __shared__ int32_t smem_eid;
  if (tid < 32) {
    const uint32_t lane = tid;
    const uint4* lrow_u4 = reinterpret_cast<const uint4*>(params.logits_buf + static_cast<int64_t>(m) * 512);
    float v[16];
    float lmax = -1e38f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4 lv = lrow_u4[j * 32 + lane];
      const float* fp = reinterpret_cast<const float*>(&lv);
#pragma unroll
      for (int ei = 0; ei < 4; ++ei) {
        float val = fp[ei];
        val = (val == val) ? val : -1e30f;
        v[j * 4 + ei] = val;
        lmax = fmaxf(lmax, val);
      }
    }

    const bool is_writer = (subtile_global == 0 && slot == 0);
    float row_max = lmax;
    float inv_sum_all = 1.0f;
    if (is_writer) {
#pragma unroll
      for (int off_s = 16; off_s > 0; off_s >>= 1) {
        row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, off_s));
      }
      if (!params.renormalize) {
        float es = 0.0f;
#pragma unroll
        for (int c = 0; c < 16; ++c) es += __expf(v[c] - row_max);
        es = warp::reduce_sum(es);
        inv_sum_all = 1.0f / es;
      }
    }

    const int32_t base_idx = static_cast<int32_t>(lane * 4);
    float my_top_v = 0.0f;
    int32_t my_top_i = 0;
    float top_sum = 0.0f;
    const uint32_t n_passes = is_writer ? 10u : (slot + 1u);

#pragma unroll 1
    for (uint32_t k = 0; k < n_passes; ++k) {
      float bv = v[0];
      int32_t bi = base_idx;
#pragma unroll
      for (int c = 1; c < 16; ++c) {
        if (v[c] > bv) {
          bv = v[c];
          bi = base_idx + ((c >> 2) * 128) + (c & 3);
        }
      }
#pragma unroll
      for (int off_s = 16; off_s > 0; off_s >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off_s);
        int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off_s);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      if (k == slot && lane == 0) smem_eid = bi;
      if (is_writer) {
        const float ev = __expf(bv - row_max);
        top_sum += ev;
        if (lane == k) {
          my_top_v = ev;
          my_top_i = bi;
        }
      }
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        if (base_idx + ((c >> 2) * 128) + (c & 3) == bi) v[c] = -1e38f;
      }
    }

    if (is_writer && lane < 10) {
      const float scale_w = params.renormalize ? (1.0f / top_sum) : inv_sum_all;
      params.topk_ids[static_cast<int64_t>(m) * 10 + lane] = my_top_i;
      params.topk_weights[static_cast<int64_t>(m) * 10 + lane] = my_top_v * scale_w;
    }
  }
  __syncthreads();

  const int32_t eid = smem_eid;
  const float gscale = decode_marlin_gscale(params.w13_gscale, eid);

  const uint32_t k_tile_u4_stride = kNFullTiles * 32;
  const int64_t exp_u4_stride = static_cast<int64_t>(kKTiles) * k_tile_u4_stride;
  const int64_t exp_s_stride = static_cast<int64_t>(kKTiles) * (2 * kNHalf);

  const uint4* __restrict__ w_exp = reinterpret_cast<const uint4*>(params.w13) + eid * exp_u4_stride;
  const uint8_t* __restrict__ s_exp = params.w13_scale + eid * exp_s_stride;
  const __nv_bfloat16* __restrict__ xm = params.x + static_cast<int64_t>(m) * kK;

  const uint32_t g_u4_off = n_tile * 32 + th_id;
  const uint32_t u_u4_off = (n_tile + kNHalfTiles) * 32 + th_id;
  const uint32_t g_s_off = n_tile * 64 + tc_col * 8;
  const uint32_t u_s_off = (n_tile + kNHalfTiles) * 64 + tc_col * 8;

  const uint4* wg_base = w_exp + g_u4_off;
  const uint4* wu_base = w_exp + u_u4_off;
  const uint8_t* sg_base = s_exp + g_s_off;
  const uint8_t* su_base = s_exp + u_s_off;

  uint4 wg_ring[kPipeDepth], wu_ring[kPipeDepth];
  uint2 sg_ring[kPipeDepth], su_ring[kPipeDepth];
#pragma unroll
  for (int p = 0; p < kPipeDepth; ++p) {
    const uint32_t kt = k_worker + p * kNumKW;
    const int64_t wu_step = static_cast<int64_t>(kt) * k_tile_u4_stride;
    const int64_t s_step = static_cast<int64_t>(kt) * (2 * kNHalf);
    wg_ring[p] = sm120_ld_moe_u4<true>(wg_base + wu_step);
    wu_ring[p] = sm120_ld_moe_u4<true>(wu_base + wu_step);
    sg_ring[p] = sm120_ld_moe_u2<true>(sg_base + s_step);
    su_ring[p] = sm120_ld_moe_u2<true>(su_base + s_step);
  }

  float g_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float u_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  unroll_steps<kKTilesPerW>([&](auto step_c) {
    constexpr uint32_t step = decltype(step_c)::value;
    if constexpr (step == kTriggerKT) {
      PDLTriggerSecondary<kUsePDL>();
    }
    const uint32_t kt = k_worker + step * kNumKW;
    uint4 wg_next, wu_next;
    uint2 sg_next, su_next;
    if constexpr (step + kPipeDepth < kKTilesPerW) {
      const uint32_t kt_n = k_worker + (step + kPipeDepth) * kNumKW;
      const int64_t wu_step = static_cast<int64_t>(kt_n) * k_tile_u4_stride;
      const int64_t s_step = static_cast<int64_t>(kt_n) * (2 * kNHalf);
      wg_next = sm120_ld_moe_u4<true>(wg_base + wu_step);
      wu_next = sm120_ld_moe_u4<true>(wu_base + wu_step);
      sg_next = sm120_ld_moe_u2<true>(sg_base + s_step);
      su_next = sm120_ld_moe_u2<true>(su_base + s_step);
    }

    const __nv_bfloat16* x_base = xm + kt * 16 + rp * 2;
    const __nv_bfloat162 xlo = *reinterpret_cast<const __nv_bfloat162*>(x_base);
    const __nv_bfloat162 xhi = *reinterpret_cast<const __nv_bfloat162*>(x_base + 8);
    const float2 fl = __bfloat1622float2(xlo);
    const float2 fh = __bfloat1622float2(xhi);
    const __half2 x_08 = __floats2half2_rn(fl.x, fh.x);
    const __half2 x_19 = __floats2half2_rn(fl.y, fh.y);

    const uint4 wg = wg_ring[step % kPipeDepth];
    const uint4 wu = wu_ring[step % kPipeDepth];
    const uint2 sg = sg_ring[step % kPipeDepth];
    const uint2 su = su_ring[step % kPipeDepth];

    if constexpr (step + kPipeDepth < kKTilesPerW) {
      wg_ring[step % kPipeDepth] = wg_next;
      wu_ring[step % kPipeDepth] = wu_next;
      sg_ring[step % kPipeDepth] = sg_next;
      su_ring[step % kPipeDepth] = su_next;
    }

    marlin_fp4_word_mac_f16(wg.x, decode_marlin_scale_f32(sg.x & 0xFFu), decode_marlin_scale_f32((sg.x >> 16) & 0xFFu), x_08, x_19, g_acc[0], g_acc[1]);
    marlin_fp4_word_mac_f16(wg.y, decode_marlin_scale_f32((sg.x >> 8) & 0xFFu), decode_marlin_scale_f32(sg.x >> 24), x_08, x_19, g_acc[2], g_acc[3]);
    marlin_fp4_word_mac_f16(wg.z, decode_marlin_scale_f32(sg.y & 0xFFu), decode_marlin_scale_f32((sg.y >> 16) & 0xFFu), x_08, x_19, g_acc[4], g_acc[5]);
    marlin_fp4_word_mac_f16(wg.w, decode_marlin_scale_f32((sg.y >> 8) & 0xFFu), decode_marlin_scale_f32(sg.y >> 24), x_08, x_19, g_acc[6], g_acc[7]);

    marlin_fp4_word_mac_f16(wu.x, decode_marlin_scale_f32(su.x & 0xFFu), decode_marlin_scale_f32((su.x >> 16) & 0xFFu), x_08, x_19, u_acc[0], u_acc[1]);
    marlin_fp4_word_mac_f16(wu.y, decode_marlin_scale_f32((su.x >> 8) & 0xFFu), decode_marlin_scale_f32(su.x >> 24), x_08, x_19, u_acc[2], u_acc[3]);
    marlin_fp4_word_mac_f16(wu.z, decode_marlin_scale_f32(su.y & 0xFFu), decode_marlin_scale_f32((su.y >> 16) & 0xFFu), x_08, x_19, u_acc[4], u_acc[5]);
    marlin_fp4_word_mac_f16(wu.w, decode_marlin_scale_f32((su.y >> 8) & 0xFFu), decode_marlin_scale_f32(su.y >> 24), x_08, x_19, u_acc[6], u_acc[7]);
  });

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    g_acc[i] += __shfl_xor_sync(0xffffffffu, g_acc[i], 1);
    g_acc[i] += __shfl_xor_sync(0xffffffffu, g_acc[i], 2);
    u_acc[i] += __shfl_xor_sync(0xffffffffu, u_acc[i], 1);
    u_acc[i] += __shfl_xor_sync(0xffffffffu, u_acc[i], 2);
  }

  constexpr uint32_t kOutCols = 16;
  __shared__ float smem_g[kNumKW][kOutCols];
  __shared__ float smem_u[kNumKW][kOutCols];
  if (rp == 0) {
    const uint32_t col_base = local_col * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      smem_g[k_worker][col_base + i] = g_acc[i];
      smem_u[k_worker][col_base + i] = u_acc[i];
    }
  }
  __syncthreads();

  if (tid < kOutCols) {
    float g_sum = 0.0f, u_sum = 0.0f;
#pragma unroll
    for (uint32_t kw = 0; kw < kNumKW; ++kw) {
      g_sum += smem_g[kw][tid];
      u_sum += smem_u[kw][tid];
    }
    const float gv = g_sum * gscale;
    const float uv = u_sum * gscale;
    const float out_val = (gv / (1.0f + __expf(-gv))) * uv;
    const uint32_t lc = tid >> 3;
    const uint32_t sub = tid & 7;
    const uint32_t w_idx = sub >> 1;
    const uint32_t half_off = (sub & 1) << 3;
    const uint32_t col = n_tile * 64 + w_idx * 16 + half_off + (sub_idx * 2 + lc);
    params.inter_out[(static_cast<int64_t>(m) * 10 + slot) * kNHalf + col] = __float2bfloat16(out_val);
  }

  if constexpr (kTriggerKT < 0 || kTriggerKT >= 8) {
    PDLTriggerSecondary<kUsePDL>();
  }
}

// ============================================================================
// KERNEL 3: W2_v9 with PRE-PDL TopK from logits_buf + PRE-PDL Expert Prefetch!
// Because logits_buf was written by Kernel 1 (BEFORE Kernel 2!), W2 recomputes
// exact top-10 (eids, scales) and prefetches kPipeDepth experts RIGHT OUT OF DRAM
// BEFORE PDLWaitPrimary! Then waits for inter & sh_out from Kernel 2!
// ============================================================================
struct MoeW2FromLogitsParams {
  const __nv_bfloat16* __restrict__ inter;         // [M, 10, 640]
  const uint32_t* __restrict__ w2;                 // [E, 40, 5120] int32
  const uint8_t* __restrict__ w2_scale;            // [E, 40, 2560]
  const __nv_bfloat16* __restrict__ w2_gscale;              // [E]
  const float* __restrict__ logits_buf;            // [M, 512] (from Kernel 1!)
  const __nv_bfloat16* __restrict__ shared_out;    // [M, 2560] (from Kernel 2!)
  const __nv_bfloat16* __restrict__ x;             // [M, 2560]
  const __nv_bfloat16* __restrict__ shared_gate_w; // [2560]
  __nv_bfloat16* __restrict__ out;                 // [M, 2560]
  uint32_t renormalize;
};

template <int kPipeDepth, int kHcTriggerSlot, bool kUsePDL>
__global__ __launch_bounds__(320) void moe_w2_from_logits_v9_pdl_kernel(
    const MoeW2FromLogitsParams __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t kK = 640;
  constexpr uint32_t kTopK = 10;
  constexpr uint32_t kN = 2560;
  constexpr uint32_t kTileDiv = 4;
  constexpr uint32_t kThreads = 320;
  constexpr uint32_t kLocalThCount = 8;
  constexpr uint32_t kNumKW = 40;
  constexpr uint32_t kOutCols = 16;
  constexpr uint32_t kKTiles = 40;
  constexpr uint32_t kWarps = 10;

  const uint32_t subtile_global = blockIdx.x;  // 0..159
  const uint32_t m = blockIdx.y;
  const uint32_t n_tile = subtile_global / kTileDiv;
  const uint32_t sub_idx = subtile_global - n_tile * kTileDiv;

  const uint32_t tid = threadIdx.x;  // 0..319
  const uint32_t k_worker = tid / kLocalThCount;
  const uint32_t local_th = tid - k_worker * kLocalThCount;
  const uint32_t th_id = sub_idx * kLocalThCount + local_th;
  const uint32_t tc_col = th_id >> 2;
  const uint32_t local_col = local_th >> 2;
  const uint32_t rp = th_id & 3;

  const uint32_t n_tiles = kN >> 6;  // 40
  const uint32_t tile_u4_off = n_tile * 32 + th_id;
  const uint32_t s_col_off = n_tile * 64 + tc_col * 8;
  const uint32_t k_tile_u4_stride = n_tiles * 32;
  const int64_t exp_u4_stride = static_cast<int64_t>(kKTiles) * k_tile_u4_stride;
  const int64_t exp_s_stride = static_cast<int64_t>(kKTiles) * kN;

  const uint4* __restrict__ w2_kw =
      reinterpret_cast<const uint4*>(params.w2) + tile_u4_off +
      static_cast<int64_t>(k_worker) * k_tile_u4_stride;
  const uint8_t* __restrict__ s2_kw =
      params.w2_scale + s_col_off + static_cast<int64_t>(k_worker) * kN;

  // --- PRE-PDL WORK (runs during Kernel 2's tail!) ---
  // 1) Recompute EXACT top-10 (eids, scales) from logits_buf (immutable since Kernel 1!)
  __shared__ int32_t s_eids[kTopK];
  __shared__ float s_scales[kTopK];
  if (tid < 32) {
    const uint32_t lane = tid;
    const uint4* lrow_u4 = reinterpret_cast<const uint4*>(params.logits_buf + static_cast<int64_t>(m) * 512);
    float v[16];
    float lmax = -1e38f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4 lv = lrow_u4[j * 32 + lane];
      const float* fp = reinterpret_cast<const float*>(&lv);
#pragma unroll
      for (int ei = 0; ei < 4; ++ei) {
        float val = fp[ei];
        val = (val == val) ? val : -1e30f;
        v[j * 4 + ei] = val;
        lmax = fmaxf(lmax, val);
      }
    }
    float row_max = lmax;
#pragma unroll
    for (int off_s = 16; off_s > 0; off_s >>= 1) {
      row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, off_s));
    }
    float inv_sum_all = 1.0f;
    if (!params.renormalize) {
      float es = 0.0f;
#pragma unroll
      for (int c = 0; c < 16; ++c) es += __expf(v[c] - row_max);
      inv_sum_all = 1.0f / warp::reduce_sum(es);
    }

    const int32_t base_idx = static_cast<int32_t>(lane * 4);
    float my_top_v = 0.0f;
    int32_t my_top_i = 0;
    float top_sum = 0.0f;
#pragma unroll 1
    for (uint32_t k = 0; k < kTopK; ++k) {
      float bv = v[0];
      int32_t bi = base_idx;
#pragma unroll
      for (int c = 1; c < 16; ++c) {
        if (v[c] > bv) {
          bv = v[c];
          bi = base_idx + ((c >> 2) * 128) + (c & 3);
        }
      }
#pragma unroll
      for (int off_s = 16; off_s > 0; off_s >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off_s);
        int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off_s);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      const float ev = __expf(bv - row_max);
      top_sum += ev;
      if (lane == k) {
        my_top_v = ev;
        my_top_i = bi;
      }
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        if (base_idx + ((c >> 2) * 128) + (c & 3) == bi) v[c] = -1e38f;
      }
    }
    if (lane < kTopK) {
      const float scale_w = params.renormalize ? (1.0f / top_sum) : inv_sum_all;
      s_eids[lane] = my_top_i;
      s_scales[lane] = (my_top_v * scale_w) * decode_marlin_gscale(params.w2_gscale, my_top_i);
    }
  }

  // 2) Compute shared_gate dot product in parallel on warps 0..9 (x & shared_gate_w ready before Kernel 1!)
  float sg_dot = 0.0f;
  {
    const __nv_bfloat16* xm = params.x + static_cast<int64_t>(m) * kN;
    for (uint32_t off = tid * 8; off < kN; off += kThreads * 8) {
      const uint4 xv = *reinterpret_cast<const uint4*>(xm + off);
      const uint4 wv = __ldg(reinterpret_cast<const uint4*>(params.shared_gate_w + off));
      sg_dot += bf16_dot8(xv, wv);
    }
  }
  __syncthreads();

  int32_t eids[kTopK];
  float scales[kTopK];
#pragma unroll
  for (uint32_t s = 0; s < kTopK; ++s) {
    eids[s] = s_eids[s];
    scales[s] = s_scales[s];
  }

  // 3) PREFETCH kPipeDepth EXPERTS OF W2 RIGHT OUT OF DRAM BEFORE PDLWaitPrimary!!
  uint4 wv_ring[kPipeDepth];
  uint2 sv_ring[kPipeDepth];
#pragma unroll
  for (int p = 0; p < kPipeDepth; ++p) {
    wv_ring[p] = sm120_ld_moe_u4<true>(w2_kw + eids[p] * exp_u4_stride);
    sv_ring[p] = sm120_ld_moe_u2<true>(s2_kw + eids[p] * exp_s_stride);
  }

  // --- WAIT FOR KERNEL 2 (inter & shared_out) ---
  PDLWaitPrimary<kUsePDL>();

  const __nv_bfloat16* inter_base =
      params.inter + static_cast<int64_t>(m) * kTopK * kK + k_worker * 16 + rp * 2;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  unroll_steps<kTopK>([&](auto slot_c) {
    constexpr uint32_t slot = decltype(slot_c)::value;
    if constexpr (slot == kHcTriggerSlot) {
      PDLTriggerSecondary<kUsePDL>();
    }
    uint4 wv_next;
    uint2 sv_next;
    if constexpr (slot + kPipeDepth < kTopK) {
      const int32_t eid_n = eids[slot + kPipeDepth];
      wv_next = sm120_ld_moe_u4<true>(w2_kw + eid_n * exp_u4_stride);
      sv_next = sm120_ld_moe_u2<true>(s2_kw + eid_n * exp_s_stride);
    }

    const __nv_bfloat16* im = inter_base + slot * kK;
    const __nv_bfloat162 xlo = *reinterpret_cast<const __nv_bfloat162*>(im);
    const __nv_bfloat162 xhi = *reinterpret_cast<const __nv_bfloat162*>(im + 8);
    const float2 fl = __bfloat1622float2(xlo);
    const float2 fh = __bfloat1622float2(xhi);
    const __half2 x_08 = __floats2half2_rn(fl.x, fh.x);
    const __half2 x_19 = __floats2half2_rn(fl.y, fh.y);

    const uint4 wv = wv_ring[slot % kPipeDepth];
    const uint2 sv = sv_ring[slot % kPipeDepth];
    if constexpr (slot + kPipeDepth < kTopK) {
      wv_ring[slot % kPipeDepth] = wv_next;
      sv_ring[slot % kPipeDepth] = sv_next;
    }

    const float e_scale = scales[slot];
    marlin_fp4_word_mac_f16(wv.x, decode_marlin_scale_f32(sv.x & 0xFFu) * e_scale, decode_marlin_scale_f32((sv.x >> 16) & 0xFFu) * e_scale, x_08, x_19, acc[0], acc[1]);
    marlin_fp4_word_mac_f16(wv.y, decode_marlin_scale_f32((sv.x >> 8) & 0xFFu) * e_scale, decode_marlin_scale_f32(sv.x >> 24) * e_scale, x_08, x_19, acc[2], acc[3]);
    marlin_fp4_word_mac_f16(wv.z, decode_marlin_scale_f32(sv.y & 0xFFu) * e_scale, decode_marlin_scale_f32((sv.y >> 16) & 0xFFu) * e_scale, x_08, x_19, acc[4], acc[5]);
    marlin_fp4_word_mac_f16(wv.w, decode_marlin_scale_f32((sv.y >> 8) & 0xFFu) * e_scale, decode_marlin_scale_f32(sv.y >> 24) * e_scale, x_08, x_19, acc[6], acc[7]);
  });

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 1);
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 2);
  }

  __shared__ float smem[kNumKW][kOutCols];
  __shared__ float smem_sg[kWarps];
  {
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31;
    sg_dot = warp::reduce_sum(sg_dot);
    if (lane == 0) smem_sg[wid] = sg_dot;
  }
  if (rp == 0) {
    const uint32_t col_base = local_col * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) smem[k_worker][col_base + i] = acc[i];
  }
  __syncthreads();

  if (tid < kOutCols) {
    float sum = 0.0f;
#pragma unroll
    for (uint32_t kw = 0; kw < kNumKW; ++kw) sum += smem[kw][tid];
    const uint32_t lc = tid >> 3;
    const uint32_t sub = tid & 7;
    const uint32_t w_idx = sub >> 1;
    const uint32_t half_off = (sub & 1) << 3;
    const uint32_t col = n_tile * 64 + w_idx * 16 + half_off + (sub_idx * 2 + lc);
    float sg_tot = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kWarps; ++w) sg_tot += smem_sg[w];
    const float gate = 1.0f / (1.0f + __expf(-sg_tot));
    const float sh_v = __bfloat162float(params.shared_out[static_cast<int64_t>(m) * kN + col]);
    sum = fmaf(gate, sh_v, sum);
    params.out[static_cast<int64_t>(m) * kN + col] = __float2bfloat16(sum);
  }

  if constexpr (kHcTriggerSlot < 0 || kHcTriggerSlot >= kTopK) {
    PDLTriggerSecondary<kUsePDL>();
  }
}

template <bool kUsePDL, bool kRowwise = false>
struct MoeColaunchSm120Kernel {
  static void run_router_shared_up(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView router_w,
      const tvm::ffi::TensorView logits_buf,
      const tvm::ffi::TensorView sh_gu_w,
      const tvm::ffi::TensorView sh_gu_s,
      const tvm::ffi::TensorView sh_mid) {
    using namespace host;
    const auto dev = x.device();
    const int64_t M = x.size(0);
    if constexpr (kRowwise) {
      RuntimeCheck(
          sh_gu_s.ndim() == 1 && sh_gu_s.size(0) == 1280 && is_type<fp32_t>(sh_gu_s.dtype()),
          "rowwise sh_gu_s must be fp32 [1280]");
    }
    const MoeRouterSharedUpParams p{
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .router_w = static_cast<const __nv_bfloat16*>(router_w.data_ptr()),
        .logits_buf = static_cast<float*>(logits_buf.data_ptr()),
        .sh_gu_w = static_cast<const uint8_t*>(sh_gu_w.data_ptr()),
        .sh_gu_s = sh_gu_s.data_ptr(),
        .sh_mid = static_cast<__nv_bfloat16*>(sh_mid.data_ptr()),
    };
    if (M == 1) {
      LaunchKernel(dim3(768), 160, dev).enable_pdl(kUsePDL)(
          moe_router_shared_up_160t_pdl_kernel<1, kRowwise, kUsePDL>, p);
    } else if (M == 2) {
      LaunchKernel(dim3(768), 160, dev).enable_pdl(kUsePDL)(
          moe_router_shared_up_160t_pdl_kernel<2, kRowwise, kUsePDL>, p);
    } else if (M == 3) {
      LaunchKernel(dim3(768), 160, dev).enable_pdl(kUsePDL)(
          moe_router_shared_up_160t_pdl_kernel<3, kRowwise, kUsePDL>, p);
    } else if (M == 4) {
      LaunchKernel(dim3(768), 160, dev).enable_pdl(kUsePDL)(
          moe_router_shared_up_160t_pdl_kernel<4, kRowwise, kUsePDL>, p);
    } else {
      RuntimeCheck(false, "unsupported M for moe_router_shared_up");
    }
  }

  static void run_w13tk_shared_down(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView w13_scale,
      const tvm::ffi::TensorView w13_gscale,
      const tvm::ffi::TensorView logits_buf,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView inter_out,
      const tvm::ffi::TensorView sh_mid,
      const tvm::ffi::TensorView sh_dn_w,
      const tvm::ffi::TensorView sh_dn_s,
      const tvm::ffi::TensorView sh_out,
      int64_t renormalize,
      int64_t trigger_kt) {
    using namespace host;
    const auto dev = x.device();
    const uint32_t M = static_cast<uint32_t>(x.size(0));
    if constexpr (kRowwise) {
      RuntimeCheck(
          sh_dn_s.ndim() == 1 && sh_dn_s.size(0) == 2560 && is_type<fp32_t>(sh_dn_s.dtype()),
          "rowwise sh_dn_s must be fp32 [2560]");
    }
    const MoeW13SharedDownParams p{
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .w13 = static_cast<const uint32_t*>(w13.data_ptr()),
        .w13_scale = static_cast<const uint8_t*>(w13_scale.data_ptr()),
        .w13_gscale = static_cast<const __nv_bfloat16*>(w13_gscale.data_ptr()),
        .logits_buf = static_cast<const float*>(logits_buf.data_ptr()),
        .topk_ids = static_cast<int32_t*>(topk_ids.data_ptr()),
        .topk_weights = static_cast<float*>(topk_weights.data_ptr()),
        .inter_out = static_cast<__nv_bfloat16*>(inter_out.data_ptr()),
        .renormalize = static_cast<uint32_t>(renormalize),
        .sh_mid = static_cast<const __nv_bfloat16*>(sh_mid.data_ptr()),
        .sh_dn_w = static_cast<const uint8_t*>(sh_dn_w.data_ptr()),
        .sh_dn_s = sh_dn_s.data_ptr(),
        .sh_out = static_cast<__nv_bfloat16*>(sh_out.data_ptr()),
    };
    if (trigger_kt == 5) {
      LaunchKernel(dim3(720, M), 160, dev).enable_pdl(kUsePDL)(
          moe_w13tk_shared_down_160t_pdl_kernel<5, kRowwise, kUsePDL>, p);
    } else if (trigger_kt == 6) {
      LaunchKernel(dim3(720, M), 160, dev).enable_pdl(kUsePDL)(
          moe_w13tk_shared_down_160t_pdl_kernel<6, kRowwise, kUsePDL>, p);
    } else if (trigger_kt == 7) {
      LaunchKernel(dim3(720, M), 160, dev).enable_pdl(kUsePDL)(
          moe_w13tk_shared_down_160t_pdl_kernel<7, kRowwise, kUsePDL>, p);
    } else {
      LaunchKernel(dim3(720, M), 160, dev).enable_pdl(kUsePDL)(
          moe_w13tk_shared_down_160t_pdl_kernel<-1, kRowwise, kUsePDL>, p);
    }
  }

  static void run_w2_from_logits(
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w2_scale,
      const tvm::ffi::TensorView w2_gscale,
      const tvm::ffi::TensorView logits_buf,
      const tvm::ffi::TensorView shared_out,
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView shared_gate_w,
      const tvm::ffi::TensorView out,
      int64_t renormalize,
      int64_t pipe_depth,
      int64_t hc_trigger_slot) {
    using namespace host;
    const auto dev = inter.device();
    const uint32_t M = static_cast<uint32_t>(inter.size(0));
    const MoeW2FromLogitsParams p{
        .inter = static_cast<const __nv_bfloat16*>(inter.data_ptr()),
        .w2 = static_cast<const uint32_t*>(w2.data_ptr()),
        .w2_scale = static_cast<const uint8_t*>(w2_scale.data_ptr()),
        .w2_gscale = static_cast<const __nv_bfloat16*>(w2_gscale.data_ptr()),
        .logits_buf = static_cast<const float*>(logits_buf.data_ptr()),
        .shared_out = static_cast<const __nv_bfloat16*>(shared_out.data_ptr()),
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .shared_gate_w = static_cast<const __nv_bfloat16*>(shared_gate_w.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .renormalize = static_cast<uint32_t>(renormalize),
    };
    auto launch_d = [&](auto d_c) {
      constexpr int kD = decltype(d_c)::value;
      if (hc_trigger_slot == 8) {
        LaunchKernel(dim3(160, M), 320, dev).enable_pdl(kUsePDL)(
            moe_w2_from_logits_v9_pdl_kernel<kD, 8, kUsePDL>, p);
      } else {
        LaunchKernel(dim3(160, M), 320, dev).enable_pdl(kUsePDL)(
            moe_w2_from_logits_v9_pdl_kernel<kD, -1, kUsePDL>, p);
      }
    };
    if (pipe_depth == 3) launch_d(std::integral_constant<int, 3>{});
    else if (pipe_depth == 4) launch_d(std::integral_constant<int, 4>{});
    else launch_d(std::integral_constant<int, 2>{});
  }
};

}  // namespace colaunch
}  // namespace sglang
