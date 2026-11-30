#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace sglang {

struct HcMixSm120Params {
  const __nv_bfloat16* __restrict__ x;              // [M, 10240]
  const uint8_t* __restrict__ w_down;               // [320, 10240] fp8
  const float* __restrict__ down_scale;             // [320] fp32
  const uint8_t* __restrict__ w_up;                 // [10240, 320] fp8
  const float* __restrict__ up_scale;               // [10240] fp32
  const __nv_bfloat16* __restrict__ inject_weight;  // [4, 10240] bf16 or nullptr
  __half* __restrict__ t_buf;                       // [M, 320] fp16 scratch
  float* __restrict__ alpha_out;                    // [M, 4] fp32 or nullptr
  __nv_bfloat16* __restrict__ out;                  // [M, 2560] bf16
  float* __restrict__ partials_buf;                 // [162, 4, M, 2] fp32 scratch for split-K
  int32_t* __restrict__ done_buf;                   // [162] int32 atomic completion counters (0-init)
  uint32_t M;
};

struct HcMixCnSm120Params {
  const __nv_bfloat16* __restrict__ block_output;   // [M, 2560] bf16
  const __nv_bfloat16* __restrict__ residual;       // [M, 10240] bf16
  const float* __restrict__ prev_alpha;             // [M, 4] fp32
  const __nv_bfloat16* __restrict__ norm_weight;    // [10240] bf16 (Gemma 1 + w)
  const uint8_t* __restrict__ w_down;               // [320, 10240] fp8
  const float* __restrict__ down_scale;             // [320] fp32
  const uint8_t* __restrict__ w_up;                 // [10240, 320] fp8 (for fused mode)
  const float* __restrict__ up_scale;               // [10240] fp32 (for fused mode)
  const __nv_bfloat16* __restrict__ inject_weight;  // [4, 10240] bf16 or nullptr
  __nv_bfloat16* __restrict__ out_residual;         // [M, 10240] bf16
  __nv_bfloat16* __restrict__ out_normed;           // [M, 10240] bf16
  __half* __restrict__ t_buf;                       // [M, 320] fp16 scratch
  float* __restrict__ alpha_out;                    // [M, 4] fp32 or nullptr
  __nv_bfloat16* __restrict__ out;                  // [M, 2560] bf16 (for fused mode)
  uint32_t* barrier_buf;                            // [2] {count, gen} for fused mode
  float eps;
  uint32_t M;
};

SGL_DEVICE uint32_t hc_ld_cg_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

SGL_DEVICE void hc_st_cg_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

SGL_DEVICE uint32_t hc_atom_add_acq_rel_u32(uint32_t* ptr, uint32_t v) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old) : "l"(ptr), "r"(v) : "memory");
  return old;
}

SGL_DEVICE uint32_t hc_ld_cg_h2_u32(const __half2* ptr) {
  uint32_t v;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

SGL_DEVICE __half2 hc_cvt_e4m3x2_to_f16x2(uint16_t raw) {
  uint32_t out_bits;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out_bits) : "h"(raw));
  return *reinterpret_cast<__half2*>(&out_bits);
}

SGL_DEVICE float hc_ld_global_cg_f32(const float* ptr) {
  float val;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(ptr));
  return val;
}

SGL_DEVICE void hc_bf16_vec16_to_h2(const uint4 x_lo, const uint4 x_hi, __half2 xh[8]) {
  const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&x_lo);
  const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&x_hi);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    xh[i] = __float22half2_rn(__bfloat1622float2(x0[i]));
    xh[i + 4] = __float22half2_rn(__bfloat1622float2(x1[i]));
  }
}

SGL_DEVICE void hc_unpack_fp8x16_h2(const uint4 w_vec, __half2 wh[8]) {
  const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&w_vec);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    wh[i] = hc_cvt_e4m3x2_to_f16x2(w16[i]);
  }
}

SGL_DEVICE float hc_dot16_h2(const __half2 xh[8], const uint4 w_vec) {
  const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&w_vec);
  __half2 acc0 = __hmul2(xh[0], hc_cvt_e4m3x2_to_f16x2(w16[0]));
  __half2 acc1 = __hmul2(xh[1], hc_cvt_e4m3x2_to_f16x2(w16[1]));
  acc0 = __hfma2(xh[2], hc_cvt_e4m3x2_to_f16x2(w16[2]), acc0);
  acc1 = __hfma2(xh[3], hc_cvt_e4m3x2_to_f16x2(w16[3]), acc1);
  acc0 = __hfma2(xh[4], hc_cvt_e4m3x2_to_f16x2(w16[4]), acc0);
  acc1 = __hfma2(xh[5], hc_cvt_e4m3x2_to_f16x2(w16[5]), acc1);
  acc0 = __hfma2(xh[6], hc_cvt_e4m3x2_to_f16x2(w16[6]), acc0);
  acc1 = __hfma2(xh[7], hc_cvt_e4m3x2_to_f16x2(w16[7]), acc1);
  float2 f0 = __half22float2(__hadd2(acc0, acc1));
  return f0.x + f0.y;
}

SGL_DEVICE float hc_dot16_h2_pre(const __half2 xh[8], const __half2 wh[8]) {
  __half2 acc0 = __hmul2(xh[0], wh[0]);
  __half2 acc1 = __hmul2(xh[1], wh[1]);
  acc0 = __hfma2(xh[2], wh[2], acc0);
  acc1 = __hfma2(xh[3], wh[3], acc1);
  acc0 = __hfma2(xh[4], wh[4], acc0);
  acc1 = __hfma2(xh[5], wh[5], acc1);
  acc0 = __hfma2(xh[6], wh[6], acc0);
  acc1 = __hfma2(xh[7], wh[7], acc1);
  float2 f0 = __half22float2(__hadd2(acc0, acc1));
  return f0.x + f0.y;
}

SGL_DEVICE float hc_dot16_t_h2(const uint4 t_lo, const uint4 t_hi, const __half2 wh[8]) {
  const __half2* tp0 = reinterpret_cast<const __half2*>(&t_lo);
  const __half2* tp1 = reinterpret_cast<const __half2*>(&t_hi);
  __half2 s0 = __hmul2(tp0[0], wh[0]);
  __half2 s1 = __hmul2(tp0[1], wh[1]);
  s0 = __hfma2(tp0[2], wh[2], s0);
  s1 = __hfma2(tp0[3], wh[3], s1);
  s0 = __hfma2(tp1[0], wh[4], s0);
  s1 = __hfma2(tp1[1], wh[5], s1);
  s0 = __hfma2(tp1[2], wh[6], s0);
  s1 = __hfma2(tp1[3], wh[7], s1);
  float2 f0 = __half22float2(__hadd2(s0, s1));
  return f0.x + f0.y;
}

SGL_DEVICE float hc_dot8_t_h2(const uint4 t_vec, const __half2 wh[4]) {
  const __half2* tp = reinterpret_cast<const __half2*>(&t_vec);
  __half2 s0 = __hmul2(tp[0], wh[0]);
  __half2 s1 = __hmul2(tp[1], wh[1]);
  s0 = __hfma2(tp[2], wh[2], s0);
  s1 = __hfma2(tp[3], wh[3], s1);
  float2 f0 = __half22float2(__hadd2(s0, s1));
  return f0.x + f0.y;
}

// ============================================================================
// Mode 1 (baseline): 1-wave 160(+2)-CTA x 160t down_proj + 160-CTA up_gate
// ============================================================================


// Streamed (read-once) weights: L1::no_allocate + L2::evict_first so weight streaming
// never evicts GDN recurrent state, KV cache, or hot activations from Blackwell's 128 MB L2.
__device__ __forceinline__ uint4 sm120_ld_stream_u4(const void* p) {
  uint4 r;
  asm volatile(
      "{\n"
      ".reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
      "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], pol;\n"
      "}"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
      : "l"(p));
  return r;
}

__device__ __forceinline__ uint2 sm120_ld_stream_u2(const void* p) {
  uint2 r;
  asm volatile(
      "{\n"
      ".reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
      "ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], pol;\n"
      "}"
      : "=r"(r.x), "=r"(r.y)
      : "l"(p));
  return r;
}

__device__ __forceinline__ uint32_t sm120_ld_stream_u32(const void* p) {
  uint32_t r;
  asm volatile(
      "{\n"
      ".reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
      "ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], pol;\n"
      "}"
      : "=r"(r)
      : "l"(p));
  return r;
}

template <int kM, bool kFuseInject, bool kUsePDL>
__global__ __launch_bounds__(160) void hc_mix_down_pdl_fp8_kernel(
    const HcMixSm120Params __grid_constant__ params) {
  using namespace device;
  const uint32_t bid = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  constexpr uint32_t K = 10240;
  constexpr uint32_t R = 320;
  const uint32_t t_elem_off = tid << 4;

  if constexpr (kFuseInject) {
    if (bid >= 160) {
      const uint32_t c0 = (bid - 160) * 2;
      const __nv_bfloat16* __restrict__ iw0 = params.inject_weight + static_cast<int64_t>(c0) * K;
      const __nv_bfloat16* __restrict__ iw1 = iw0 + K;
      const uint4 w0_lo_0 = *reinterpret_cast<const uint4*>(iw0 + t_elem_off);
      const uint4 w0_hi_0 = *reinterpret_cast<const uint4*>(iw0 + t_elem_off + 8);
      const uint4 w1_lo_0 = *reinterpret_cast<const uint4*>(iw1 + t_elem_off);
      const uint4 w1_hi_0 = *reinterpret_cast<const uint4*>(iw1 + t_elem_off + 8);

      PDLWaitPrimary<kUsePDL>();

      float a0[kM], a1[kM];
#pragma unroll
      for (int m = 0; m < kM; ++m) { a0[m] = 0.f; a1[m] = 0.f; }
#pragma unroll
      for (uint32_t step = 0; step < 4; ++step) {
        const uint32_t k = step * 2560;
        const uint4 w0_lo = (step == 0) ? w0_lo_0 : __ldg(reinterpret_cast<const uint4*>(iw0 + k + t_elem_off));
        const uint4 w0_hi = (step == 0) ? w0_hi_0 : __ldg(reinterpret_cast<const uint4*>(iw0 + k + t_elem_off + 8));
        const uint4 w1_lo = (step == 0) ? w1_lo_0 : __ldg(reinterpret_cast<const uint4*>(iw1 + k + t_elem_off));
        const uint4 w1_hi = (step == 0) ? w1_hi_0 : __ldg(reinterpret_cast<const uint4*>(iw1 + k + t_elem_off + 8));
        const __nv_bfloat162* w0a = reinterpret_cast<const __nv_bfloat162*>(&w0_lo);
        const __nv_bfloat162* w0b = reinterpret_cast<const __nv_bfloat162*>(&w0_hi);
        const __nv_bfloat162* w1a = reinterpret_cast<const __nv_bfloat162*>(&w1_lo);
        const __nv_bfloat162* w1b = reinterpret_cast<const __nv_bfloat162*>(&w1_hi);
#pragma unroll
        for (int m = 0; m < kM; ++m) {
          const __nv_bfloat16* xp = params.x + static_cast<int64_t>(m) * K + k + t_elem_off;
          const uint4 x_lo = *reinterpret_cast<const uint4*>(xp);
          const uint4 x_hi = *reinterpret_cast<const uint4*>(xp + 8);
          const __nv_bfloat162* xa = reinterpret_cast<const __nv_bfloat162*>(&x_lo);
          const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x_hi);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            float2 xf0 = __bfloat1622float2(xa[i]), xf1 = __bfloat1622float2(xb[i]);
            float2 f0a = __bfloat1622float2(w0a[i]), f0b = __bfloat1622float2(w0b[i]);
            float2 f1a = __bfloat1622float2(w1a[i]), f1b = __bfloat1622float2(w1b[i]);
            a0[m] = fmaf(xf0.x, f0a.x, fmaf(xf0.y, f0a.y, a0[m]));
            a0[m] = fmaf(xf1.x, f0b.x, fmaf(xf1.y, f0b.y, a0[m]));
            a1[m] = fmaf(xf0.x, f1a.x, fmaf(xf0.y, f1a.y, a1[m]));
            a1[m] = fmaf(xf1.x, f1b.x, fmaf(xf1.y, f1b.y, a1[m]));
          }
        }
      }
      __shared__ float smem_i[2][5][kM];
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        float v0 = warp::reduce_sum(a0[m]);
        float v1 = warp::reduce_sum(a1[m]);
        if (lane == 0) { smem_i[0][warp_id][m] = v0; smem_i[1][warp_id][m] = v1; }
      }
      __syncthreads();
      if (tid < kM * 2) {
        const uint32_t row = tid & 1;
        const uint32_t m = tid >> 1;
        float tot = smem_i[row][0][m] + smem_i[row][1][m] + smem_i[row][2][m] +
                    smem_i[row][3][m] + smem_i[row][4][m];
        params.alpha_out[m * 4 + c0 + row] = 2.0f / (1.0f + __expf(-tot * 0.25f));
      }
      PDLTriggerSecondary<kUsePDL>();
      return;
    }
  }

  const uint32_t r0 = bid * 2;
  const uint8_t* __restrict__ w0 = params.w_down + static_cast<int64_t>(r0) * K;
  const uint8_t* __restrict__ w1 = w0 + K;

  __shared__ float smem_ds[2];
  const uint4 wv0_0 = *reinterpret_cast<const uint4*>(w0 + t_elem_off);
  const uint4 wv1_0 = *reinterpret_cast<const uint4*>(w1 + t_elem_off);
  if (tid < 2) smem_ds[tid] = params.down_scale[r0 + tid];

  PDLWaitPrimary<kUsePDL>();

  float a0[kM], a1[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) { a0[m] = 0.f; a1[m] = 0.f; }

#pragma unroll
  for (uint32_t step = 0; step < 4; ++step) {
    const uint32_t k = step * 2560;
    const uint4 wv0 = (step == 0) ? wv0_0 : __ldg(reinterpret_cast<const uint4*>(w0 + k + t_elem_off));
    const uint4 wv1 = (step == 0) ? wv1_0 : __ldg(reinterpret_cast<const uint4*>(w1 + k + t_elem_off));
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + t_elem_off;
      __half2 xh[8];
      hc_bf16_vec16_to_h2(*reinterpret_cast<const uint4*>(x_ptr),
                          *reinterpret_cast<const uint4*>(x_ptr + 8), xh);
      a0[m] += hc_dot16_h2(xh, wv0);
      a1[m] += hc_dot16_h2(xh, wv1);
    }
  }

  __shared__ float smem[2][5][kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    float v0 = warp::reduce_sum(a0[m]);
    float v1 = warp::reduce_sum(a1[m]);
    if (lane == 0) { smem[0][warp_id][m] = v0; smem[1][warp_id][m] = v1; }
  }
  __syncthreads();

  if (tid < kM * 2) {
    const uint32_t row = tid & 1;
    const uint32_t m = tid >> 1;
    float tot = smem[row][0][m] + smem[row][1][m] + smem[row][2][m] +
                smem[row][3][m] + smem[row][4][m];
    float d = tot * smem_ds[row] * 0.25f;
    float silu_d = d / (1.0f + __expf(-d));
    params.t_buf[m * R + r0 + row] = __float2half(silu_d);
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Stage 2: 1-WAVE 160-CTA up_proj + sigmoid + gate_mul + mean (16 cols/CTA, 256 thr)
// Prefetches static w_up + up_scale BEFORE PDLWaitPrimary; plain loads on primary-dependent t_buf/x!
template <int kM, bool kUsePDL>
__global__ __launch_bounds__(256) void hc_mix_up_gate_pdl_fp8_kernel(
    const HcMixSm120Params __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t kJPerCta = 16;
  constexpr uint32_t kHidden = 2560;
  constexpr uint32_t kRowSize = 10240;
  constexpr uint32_t kRank = 320;

  const uint32_t bid = blockIdx.x;
  const uint32_t tid = threadIdx.x;  // 0..255

  const uint32_t row_in_cta = (tid >> 2);  // 0..63
  const uint32_t sub = tid & 3;            // 0..3
  const uint32_t b = row_in_cta >> 4;      // 0..3
  const uint32_t j_loc = row_in_cta & 15;  // 0..15
  const uint32_t j = bid * kJPerCta + j_loc;
  const uint32_t up_row = b * kHidden + j;

  const uint8_t* __restrict__ w_row = params.w_up + static_cast<int64_t>(up_row) * kRank;
  const uint4 wv0 = sm120_ld_stream_u4(w_row + sub * 16);
  const float us = (sub == 0) ? params.up_scale[up_row] : 0.0f;

  PDLWaitPrimary<kUsePDL>();

  __shared__ __half2 smem_t[kM][kRank / 2];  // 640 B * kM
  for (uint32_t idx = tid; idx < kM * (kRank / 2); idx += 256) {
    const uint32_t m = idx / (kRank / 2);
    const uint32_t r2 = idx - m * (kRank / 2);
    smem_t[m][r2] = *reinterpret_cast<const __half2*>(params.t_buf + m * kRank + r2 * 2);
  }
  __syncthreads();

  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = 0.f;

#pragma unroll
  for (uint32_t c = 0; c < 5; ++c) {
    const uint32_t col = (c * 4 + sub) * 16;
    const uint4 wv = (c == 0) ? wv0 : sm120_ld_stream_u4(w_row + col);
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wv);
    __half2 wh[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) wh[i] = hc_cvt_e4m3x2_to_f16x2(w16[i]);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const __half2* tp = &smem_t[m][col >> 1];
      __half2 s0 = __hmul2(tp[0], wh[0]);
      __half2 s1 = __hmul2(tp[1], wh[1]);
      s0 = __hfma2(tp[2], wh[2], s0);
      s1 = __hfma2(tp[3], wh[3], s1);
      s0 = __hfma2(tp[4], wh[4], s0);
      s1 = __hfma2(tp[5], wh[5], s1);
      s0 = __hfma2(tp[6], wh[6], s0);
      s1 = __hfma2(tp[7], wh[7], s1);
      float2 f0 = __half22float2(__hadd2(s0, s1));
      acc[m] += f0.x + f0.y;
    }
  }

#pragma unroll
  for (int m = 0; m < kM; ++m) {
    acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 1);
    acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 2);
  }

  __shared__ float smem_b[kM][4][kJPerCta];
  if (sub == 0) {
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      float gate = 1.0f / (1.0f + __expf(-(acc[m] * us)));
      float xv = __bfloat162float(params.x[static_cast<int64_t>(m) * kRowSize + up_row]);
      smem_b[m][b][j_loc] = gate * xv;
    }
  }
  __syncthreads();

  if (tid < kM * kJPerCta) {
    const uint32_t m = tid / kJPerCta;
    const uint32_t jl = tid - m * kJPerCta;
    float mean_v = 0.25f * (smem_b[m][0][jl] + smem_b[m][1][jl] + smem_b[m][2][jl] + smem_b[m][3][jl]);
    params.out[static_cast<int64_t>(m) * kHidden + bid * kJPerCta + jl] = __float2bfloat16(mean_v);
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// Mode 6 (default): 1-wave 160(+2)-CTA x 640t (20 warps/CTA, ZERO K-loop,
//                   ZERO atomics, FULL PDL) down_proj + 160-CTA up_gate
// ============================================================================

template <int kM, bool kFuseInject, bool kUsePDL, bool kEarlyTrigger = false>
__global__ __launch_bounds__(640) void hc_mix_down_640t_fp8_kernel(
    const HcMixSm120Params __grid_constant__ params) {
  using namespace device;
  const uint32_t bid = blockIdx.x;    // 0..159 (w_down row pairs), 160..161 (inject row pairs)
  const uint32_t tid = threadIdx.x;   // 0..639
  const uint32_t warp_id = tid >> 5;  // 0..19
  const uint32_t lane = tid & 31;     // 0..31

  constexpr uint32_t K = 10240;
  constexpr uint32_t R = 320;
  const uint32_t t_elem_off = tid << 4;

  __shared__ float smem[2][kM][20];

  if constexpr (kFuseInject) {
    if (bid >= 160) {
      const uint32_t c0 = (bid - 160) * 2;
      const __nv_bfloat16* __restrict__ iw0 = params.inject_weight + static_cast<int64_t>(c0) * K + t_elem_off;
      const __nv_bfloat16* __restrict__ iw1 = iw0 + K;
      const uint4 w0_lo = *reinterpret_cast<const uint4*>(iw0);
      const uint4 w0_hi = *reinterpret_cast<const uint4*>(iw0 + 8);
      const uint4 w1_lo = *reinterpret_cast<const uint4*>(iw1);
      const uint4 w1_hi = *reinterpret_cast<const uint4*>(iw1 + 8);

      PDLWaitPrimary<kUsePDL>();
      if constexpr (kEarlyTrigger) { PDLTriggerSecondary<kUsePDL>(); }

      const __nv_bfloat162* w0a = reinterpret_cast<const __nv_bfloat162*>(&w0_lo);
      const __nv_bfloat162* w0b = reinterpret_cast<const __nv_bfloat162*>(&w0_hi);
      const __nv_bfloat162* w1a = reinterpret_cast<const __nv_bfloat162*>(&w1_lo);
      const __nv_bfloat162* w1b = reinterpret_cast<const __nv_bfloat162*>(&w1_hi);

#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const __nv_bfloat16* xp = params.x + static_cast<int64_t>(m) * K + t_elem_off;
        const uint4 x_lo = *reinterpret_cast<const uint4*>(xp);
        const uint4 x_hi = *reinterpret_cast<const uint4*>(xp + 8);
        const __nv_bfloat162* xa = reinterpret_cast<const __nv_bfloat162*>(&x_lo);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x_hi);
        float a0 = 0.0f;
        float a1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float2 xf0 = __bfloat1622float2(xa[i]), xf1 = __bfloat1622float2(xb[i]);
          float2 f0a = __bfloat1622float2(w0a[i]), f0b = __bfloat1622float2(w0b[i]);
          float2 f1a = __bfloat1622float2(w1a[i]), f1b = __bfloat1622float2(w1b[i]);
          a0 = fmaf(xf0.x, f0a.x, fmaf(xf0.y, f0a.y, a0));
          a0 = fmaf(xf1.x, f0b.x, fmaf(xf1.y, f0b.y, a0));
          a1 = fmaf(xf0.x, f1a.x, fmaf(xf0.y, f1a.y, a1));
          a1 = fmaf(xf1.x, f1b.x, fmaf(xf1.y, f1b.y, a1));
        }
        float v0 = warp::reduce_sum(a0);
        float v1 = warp::reduce_sum(a1);
        if (lane == 0) {
          smem[0][m][warp_id] = v0;
          smem[1][m][warp_id] = v1;
        }
      }

      __syncthreads();

      if (warp_id == 0) {
#pragma unroll
        for (int m = 0; m < kM; ++m) {
          float s0 = (lane < 20) ? smem[0][m][lane] : 0.0f;
          float s1 = (lane < 20) ? smem[1][m][lane] : 0.0f;
          s0 = warp::reduce_sum(s0);
          s1 = warp::reduce_sum(s1);
          if (lane == 0) {
            params.alpha_out[m * 4 + c0 + 0] = 2.0f / (1.0f + __expf(-s0 * 0.25f));
            params.alpha_out[m * 4 + c0 + 1] = 2.0f / (1.0f + __expf(-s1 * 0.25f));
          }
        }
      }

      if constexpr (!kEarlyTrigger) { PDLTriggerSecondary<kUsePDL>(); }
      return;
    }
  }

  const uint32_t r0 = bid * 2;
  const uint8_t* __restrict__ w0 = params.w_down + static_cast<int64_t>(r0) * K + t_elem_off;
  const uint8_t* __restrict__ w1 = w0 + K;

  __shared__ float smem_ds[2];
  const uint4 wv0 = *reinterpret_cast<const uint4*>(w0);
  const uint4 wv1 = *reinterpret_cast<const uint4*>(w1);
  if (tid < 2) smem_ds[tid] = params.down_scale[r0 + tid];

  if constexpr (kM <= 4) {
    __half2 wh0[8], wh1[8];
    hc_unpack_fp8x16_h2(wv0, wh0);
    hc_unpack_fp8x16_h2(wv1, wh1);

    PDLWaitPrimary<kUsePDL>();
    if constexpr (kEarlyTrigger) { PDLTriggerSecondary<kUsePDL>(); }

#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + t_elem_off;
      __half2 xh[8];
      hc_bf16_vec16_to_h2(*reinterpret_cast<const uint4*>(x_ptr),
                          *reinterpret_cast<const uint4*>(x_ptr + 8), xh);
      float v0 = warp::reduce_sum(hc_dot16_h2_pre(xh, wh0));
      float v1 = warp::reduce_sum(hc_dot16_h2_pre(xh, wh1));
      if (lane == 0) {
        smem[0][m][warp_id] = v0;
        smem[1][m][warp_id] = v1;
      }
    }
  } else {
    PDLWaitPrimary<kUsePDL>();
    if constexpr (kEarlyTrigger) { PDLTriggerSecondary<kUsePDL>(); }

#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + t_elem_off;
      __half2 xh[8];
      hc_bf16_vec16_to_h2(*reinterpret_cast<const uint4*>(x_ptr),
                          *reinterpret_cast<const uint4*>(x_ptr + 8), xh);
      float v0 = warp::reduce_sum(hc_dot16_h2(xh, wv0));
      float v1 = warp::reduce_sum(hc_dot16_h2(xh, wv1));
      if (lane == 0) {
        smem[0][m][warp_id] = v0;
        smem[1][m][warp_id] = v1;
      }
    }
  }

  __syncthreads();

  if (warp_id == 0) {
    const float ds0 = smem_ds[0];
    const float ds1 = smem_ds[1];
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      float s0 = (lane < 20) ? smem[0][m][lane] : 0.0f;
      float s1 = (lane < 20) ? smem[1][m][lane] : 0.0f;
      s0 = warp::reduce_sum(s0);
      s1 = warp::reduce_sum(s1);
      if (lane == 0) {
        float d0 = s0 * ds0 * 0.25f;
        float d1 = s1 * ds1 * 0.25f;
        params.t_buf[m * R + r0 + 0] = __float2half(d0 / (1.0f + __expf(-d0)));
        params.t_buf[m * R + r0 + 1] = __float2half(d1 / (1.0f + __expf(-d1)));
      }
    }
  }

  if constexpr (!kEarlyTrigger) { PDLTriggerSecondary<kUsePDL>(); }
}

// ============================================================================
// Fused hc_cn_apply_norm_precomputed + hc_mix_down_640t_fp8_kernel!
// grid = dim3(kFuseInject ? 162 : 160), block = 640 (4 branches x 5 warps x 32).
// Matches exact bf16-rounded residual variance of hc_cn_apply_norm_precomputed_kernel.
// CTA 0 writes out_residual and out_normed (so Stage 2 up_gate reads out_normed via PDL).
// ============================================================================
template <int kM, bool kFuseInject, bool kUsePDL, bool kEarlyTrigger = false>
__global__ __launch_bounds__(640) void hc_mix_cn_down_640t_fp8_kernel(
    const HcMixCnSm120Params __grid_constant__ params) {
  using namespace device;
  const uint32_t bid = blockIdx.x;    // 0..159 (w_down row pairs), 160..161 (inject row pairs)
  const uint32_t tid = threadIdx.x;   // 0..639
  const uint32_t warp_id = tid >> 5;  // 0..19
  const uint32_t lane = tid & 31;     // 0..31

  // Exact branch mapping: 5 full warps per branch (160 threads * 16 = 2560 elems/branch)
  const uint32_t b = warp_id / 5;          // 0..3
  const uint32_t w_in_b = warp_id - b * 5; // 0..4
  const uint32_t local = tid - b * 160;    // 0..159
  const uint32_t col = local << 4;         // 0, 16, ..., 2544
  const uint32_t t_elem_off = tid << 4;    // b * 2560 + col (0..10224)

  constexpr uint32_t K = 10240;
  constexpr uint32_t kHidden = 2560;
  constexpr uint32_t R = 320;

  __shared__ float smem[2][kM][20];
  __shared__ float smem_sq[kM][4][5];

  if constexpr (kFuseInject) {
    if (bid >= 160) {
      const uint32_t c0 = (bid - 160) * 2;
      const __nv_bfloat16* __restrict__ iw0 = params.inject_weight + static_cast<int64_t>(c0) * K + t_elem_off;
      const __nv_bfloat16* __restrict__ iw1 = iw0 + K;
      // Plain global loads BEFORE PDLWaitPrimary so SASS pins static prefetches strictly ABOVE ACQBULK
      const uint4 w0_lo = *reinterpret_cast<const uint4*>(iw0);
      const uint4 w0_hi = *reinterpret_cast<const uint4*>(iw0 + 8);
      const uint4 w1_lo = *reinterpret_cast<const uint4*>(iw1);
      const uint4 w1_hi = *reinterpret_cast<const uint4*>(iw1 + 8);
      const uint4 nw0 = *reinterpret_cast<const uint4*>(params.norm_weight + t_elem_off);
      const uint4 nw1 = *reinterpret_cast<const uint4*>(params.norm_weight + t_elem_off + 8);

      PDLWaitPrimary<kUsePDL>();
      if constexpr (kEarlyTrigger) { PDLTriggerSecondary<kUsePDL>(); }

      const __nv_bfloat162* w0a = reinterpret_cast<const __nv_bfloat162*>(&w0_lo);
      const __nv_bfloat162* w0b = reinterpret_cast<const __nv_bfloat162*>(&w0_hi);
      const __nv_bfloat162* w1a = reinterpret_cast<const __nv_bfloat162*>(&w1_lo);
      const __nv_bfloat162* w1b = reinterpret_cast<const __nv_bfloat162*>(&w1_hi);
      const __nv_bfloat162* nw0_2 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
      const __nv_bfloat162* nw1_2 = reinterpret_cast<const __nv_bfloat162*>(&nw1);

#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const int64_t r_off = static_cast<int64_t>(m) * K + t_elem_off;
        const int64_t y_off = static_cast<int64_t>(m) * kHidden + col;
        // Plain global loads on primary-dependent inputs (NEVER __ldg!)
        const float a = params.prev_alpha[m * 4 + b];
        const uint4 r0 = *reinterpret_cast<const uint4*>(params.residual + r_off);
        const uint4 r1 = *reinterpret_cast<const uint4*>(params.residual + r_off + 8);
        const uint4 y0 = *reinterpret_cast<const uint4*>(params.block_output + y_off);
        const uint4 y1 = *reinterpret_cast<const uint4*>(params.block_output + y_off + 8);

        const __nv_bfloat162* r0_2 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const __nv_bfloat162* r1_2 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        const __nv_bfloat162* y0_2 = reinterpret_cast<const __nv_bfloat162*>(&y0);
        const __nv_bfloat162* y1_2 = reinterpret_cast<const __nv_bfloat162*>(&y1);

        uint4 out_r0, out_r1;
        __nv_bfloat162* or0_2 = reinterpret_cast<__nv_bfloat162*>(&out_r0);
        __nv_bfloat162* or1_2 = reinterpret_cast<__nv_bfloat162*>(&out_r1);

        float sq_sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float2 rf = __bfloat1622float2(r0_2[i]);
          float2 yf = __bfloat1622float2(y0_2[i]);
          __nv_bfloat162 b2 = __floats2bfloat162_rn(fmaf(a, yf.x, rf.x), fmaf(a, yf.y, rf.y));
          or0_2[i] = b2;
          float2 bf = __bfloat1622float2(b2);
          sq_sum = fmaf(bf.x, bf.x, fmaf(bf.y, bf.y, sq_sum));
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float2 rf = __bfloat1622float2(r1_2[i]);
          float2 yf = __bfloat1622float2(y1_2[i]);
          __nv_bfloat162 b2 = __floats2bfloat162_rn(fmaf(a, yf.x, rf.x), fmaf(a, yf.y, rf.y));
          or1_2[i] = b2;
          float2 bf = __bfloat1622float2(b2);
          sq_sum = fmaf(bf.x, bf.x, fmaf(bf.y, bf.y, sq_sum));
        }

        sq_sum = warp::reduce_sum(sq_sum);
        if (lane == 0) smem_sq[m][b][w_in_b] = sq_sum;
        __syncthreads();

        const float inv_rms = rsqrtf(
            (smem_sq[m][b][0] + smem_sq[m][b][1] + smem_sq[m][b][2] +
             smem_sq[m][b][3] + smem_sq[m][b][4]) * (1.0f / static_cast<float>(kHidden)) + params.eps);

        float a0 = 0.0f;
        float a1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float2 bf0 = __bfloat1622float2(or0_2[i]);
          float2 wf0 = __bfloat1622float2(nw0_2[i]);
          __nv_bfloat162 n0 = __floats2bfloat162_rn(
              bf0.x * inv_rms * (1.0f + wf0.x), bf0.y * inv_rms * (1.0f + wf0.y));
          float2 bf1 = __bfloat1622float2(or1_2[i]);
          float2 wf1 = __bfloat1622float2(nw1_2[i]);
          __nv_bfloat162 n1 = __floats2bfloat162_rn(
              bf1.x * inv_rms * (1.0f + wf1.x), bf1.y * inv_rms * (1.0f + wf1.y));
          float2 xf0 = __bfloat1622float2(n0), xf1 = __bfloat1622float2(n1);
          float2 f0a = __bfloat1622float2(w0a[i]), f0b = __bfloat1622float2(w0b[i]);
          float2 f1a = __bfloat1622float2(w1a[i]), f1b = __bfloat1622float2(w1b[i]);
          a0 = fmaf(xf0.x, f0a.x, fmaf(xf0.y, f0a.y, a0));
          a0 = fmaf(xf1.x, f0b.x, fmaf(xf1.y, f0b.y, a0));
          a1 = fmaf(xf0.x, f1a.x, fmaf(xf0.y, f1a.y, a1));
          a1 = fmaf(xf1.x, f1b.x, fmaf(xf1.y, f1b.y, a1));
        }

        float v0 = warp::reduce_sum(a0);
        float v1 = warp::reduce_sum(a1);
        if (lane == 0) {
          smem[0][m][warp_id] = v0;
          smem[1][m][warp_id] = v1;
        }
      }

      __syncthreads();

      if (warp_id == 0) {
#pragma unroll
        for (int m = 0; m < kM; ++m) {
          float s0 = (lane < 20) ? smem[0][m][lane] : 0.0f;
          float s1 = (lane < 20) ? smem[1][m][lane] : 0.0f;
          s0 = warp::reduce_sum(s0);
          s1 = warp::reduce_sum(s1);
          if (lane == 0) {
            params.alpha_out[m * 4 + c0 + 0] = 2.0f / (1.0f + __expf(-s0 * 0.25f));
            params.alpha_out[m * 4 + c0 + 1] = 2.0f / (1.0f + __expf(-s1 * 0.25f));
          }
        }
      }

      if constexpr (!kEarlyTrigger) { PDLTriggerSecondary<kUsePDL>(); }
      return;
    }
  }

  const uint32_t r0 = bid * 2;
  const uint8_t* __restrict__ w0 = params.w_down + static_cast<int64_t>(r0) * K + t_elem_off;
  const uint8_t* __restrict__ w1 = w0 + K;

  // Plain global loads BEFORE PDLWaitPrimary so SASS pins static prefetches strictly ABOVE ACQBULK
  __shared__ float smem_ds[2];
  const uint4 wv0 = *reinterpret_cast<const uint4*>(w0);
  const uint4 wv1 = *reinterpret_cast<const uint4*>(w1);
  const uint4 nw0 = *reinterpret_cast<const uint4*>(params.norm_weight + t_elem_off);
  const uint4 nw1 = *reinterpret_cast<const uint4*>(params.norm_weight + t_elem_off + 8);
  if (tid < 2) smem_ds[tid] = params.down_scale[r0 + tid];
  // residual and prev_alpha were written by the previous HC layer (before immediate primary W2/out_proj/o_proj),
  // so preloading them before PDLWaitPrimary is 100% safe under one-kernel lookahead!
  float pre_a = 0.0f;
  uint4 pre_r0{}, pre_r1{};
  if constexpr (kM == 1) {
    pre_a = params.prev_alpha[b];
    pre_r0 = *reinterpret_cast<const uint4*>(params.residual + t_elem_off);
    pre_r1 = *reinterpret_cast<const uint4*>(params.residual + t_elem_off + 8);
  }

  PDLWaitPrimary<kUsePDL>();
  if constexpr (kEarlyTrigger) { PDLTriggerSecondary<kUsePDL>(); }

  const __nv_bfloat162* nw0_2 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
  const __nv_bfloat162* nw1_2 = reinterpret_cast<const __nv_bfloat162*>(&nw1);

#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const int64_t r_off = static_cast<int64_t>(m) * K + t_elem_off;
    const int64_t y_off = static_cast<int64_t>(m) * kHidden + col;
    const float a = (kM == 1) ? pre_a : params.prev_alpha[m * 4 + b];
    const uint4 r0_v = (kM == 1) ? pre_r0 : *reinterpret_cast<const uint4*>(params.residual + r_off);
    const uint4 r1_v = (kM == 1) ? pre_r1 : *reinterpret_cast<const uint4*>(params.residual + r_off + 8);
    const uint4 y0_v = *reinterpret_cast<const uint4*>(params.block_output + y_off);
    const uint4 y1_v = *reinterpret_cast<const uint4*>(params.block_output + y_off + 8);

    const __nv_bfloat162* r0_2 = reinterpret_cast<const __nv_bfloat162*>(&r0_v);
    const __nv_bfloat162* r1_2 = reinterpret_cast<const __nv_bfloat162*>(&r1_v);
    const __nv_bfloat162* y0_2 = reinterpret_cast<const __nv_bfloat162*>(&y0_v);
    const __nv_bfloat162* y1_2 = reinterpret_cast<const __nv_bfloat162*>(&y1_v);

    uint4 out_r0, out_r1;
    __nv_bfloat162* or0_2 = reinterpret_cast<__nv_bfloat162*>(&out_r0);
    __nv_bfloat162* or1_2 = reinterpret_cast<__nv_bfloat162*>(&out_r1);

    float sq_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 rf = __bfloat1622float2(r0_2[i]);
      float2 yf = __bfloat1622float2(y0_2[i]);
      __nv_bfloat162 b2 = __floats2bfloat162_rn(fmaf(a, yf.x, rf.x), fmaf(a, yf.y, rf.y));
      or0_2[i] = b2;
      float2 bf = __bfloat1622float2(b2);
      sq_sum = fmaf(bf.x, bf.x, fmaf(bf.y, bf.y, sq_sum));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 rf = __bfloat1622float2(r1_2[i]);
      float2 yf = __bfloat1622float2(y1_2[i]);
      __nv_bfloat162 b2 = __floats2bfloat162_rn(fmaf(a, yf.x, rf.x), fmaf(a, yf.y, rf.y));
      or1_2[i] = b2;
      float2 bf = __bfloat1622float2(b2);
      sq_sum = fmaf(bf.x, bf.x, fmaf(bf.y, bf.y, sq_sum));
    }

    if (bid == 0) {
      *reinterpret_cast<uint4*>(params.out_residual + r_off) = out_r0;
      *reinterpret_cast<uint4*>(params.out_residual + r_off + 8) = out_r1;
    }

    sq_sum = warp::reduce_sum(sq_sum);
    if (lane == 0) smem_sq[m][b][w_in_b] = sq_sum;
    __syncthreads();

    const float inv_rms = rsqrtf(
        (smem_sq[m][b][0] + smem_sq[m][b][1] + smem_sq[m][b][2] +
         smem_sq[m][b][3] + smem_sq[m][b][4]) * (1.0f / static_cast<float>(kHidden)) + params.eps);

    uint4 out_n0, out_n1;
    __nv_bfloat162* on0_2 = reinterpret_cast<__nv_bfloat162*>(&out_n0);
    __nv_bfloat162* on1_2 = reinterpret_cast<__nv_bfloat162*>(&out_n1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 bf = __bfloat1622float2(or0_2[i]);
      float2 wf = __bfloat1622float2(nw0_2[i]);
      on0_2[i] = __floats2bfloat162_rn(
          bf.x * inv_rms * (1.0f + wf.x), bf.y * inv_rms * (1.0f + wf.y));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 bf = __bfloat1622float2(or1_2[i]);
      float2 wf = __bfloat1622float2(nw1_2[i]);
      on1_2[i] = __floats2bfloat162_rn(
          bf.x * inv_rms * (1.0f + wf.x), bf.y * inv_rms * (1.0f + wf.y));
    }

    if (bid == 0) {
      *reinterpret_cast<uint4*>(params.out_normed + r_off) = out_n0;
      *reinterpret_cast<uint4*>(params.out_normed + r_off + 8) = out_n1;
    }

    __half2 xh[8];
    hc_bf16_vec16_to_h2(out_n0, out_n1, xh);
    float v0 = warp::reduce_sum(hc_dot16_h2(xh, wv0));
    float v1 = warp::reduce_sum(hc_dot16_h2(xh, wv1));
    if (lane == 0) {
      smem[0][m][warp_id] = v0;
      smem[1][m][warp_id] = v1;
    }
  }

  __syncthreads();

  if (warp_id == 0) {
    const float ds0 = smem_ds[0];
    const float ds1 = smem_ds[1];
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      float s0 = (lane < 20) ? smem[0][m][lane] : 0.0f;
      float s1 = (lane < 20) ? smem[1][m][lane] : 0.0f;
      s0 = warp::reduce_sum(s0);
      s1 = warp::reduce_sum(s1);
      if (lane == 0) {
        float d0 = s0 * ds0 * 0.25f;
        float d1 = s1 * ds1 * 0.25f;
        params.t_buf[m * R + r0 + 0] = __float2half(d0 / (1.0f + __expf(-d0)));
        params.t_buf[m * R + r0 + 1] = __float2half(d1 / (1.0f + __expf(-d1)));
      }
    }
  }

  if constexpr (!kEarlyTrigger) { PDLTriggerSecondary<kUsePDL>(); }
}

// ============================================================================
// Mode 2 (reference): High-occupancy split-K=4 atomic down (enable_pdl(false))
// ============================================================================

template <int kM, bool kFuseInject>
__global__ __launch_bounds__(160) void hc_mix_down_splitk4_fp8_kernel(
    const HcMixSm120Params __grid_constant__ params) {
  using namespace device;
  const uint32_t bid = blockIdx.x;
  const uint32_t split = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  constexpr uint32_t K = 10240;
  constexpr uint32_t R = 320;
  const uint32_t k_off = split * 2560 + (tid << 4);

  __shared__ float smem[2][5][kM];

  if constexpr (kFuseInject) {
    if (bid >= 160) {
      const uint32_t c0 = (bid - 160) * 2;
      const __nv_bfloat16* __restrict__ iw0 = params.inject_weight + static_cast<int64_t>(c0) * K + k_off;
      const __nv_bfloat16* __restrict__ iw1 = iw0 + K;
      const uint4 w0_lo = __ldg(reinterpret_cast<const uint4*>(iw0));
      const uint4 w0_hi = __ldg(reinterpret_cast<const uint4*>(iw0 + 8));
      const uint4 w1_lo = __ldg(reinterpret_cast<const uint4*>(iw1));
      const uint4 w1_hi = __ldg(reinterpret_cast<const uint4*>(iw1 + 8));
      const __nv_bfloat162* w0a = reinterpret_cast<const __nv_bfloat162*>(&w0_lo);
      const __nv_bfloat162* w0b = reinterpret_cast<const __nv_bfloat162*>(&w0_hi);
      const __nv_bfloat162* w1a = reinterpret_cast<const __nv_bfloat162*>(&w1_lo);
      const __nv_bfloat162* w1b = reinterpret_cast<const __nv_bfloat162*>(&w1_hi);
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const __nv_bfloat16* xp = params.x + static_cast<int64_t>(m) * K + k_off;
        const uint4 x_lo = *reinterpret_cast<const uint4*>(xp);
        const uint4 x_hi = *reinterpret_cast<const uint4*>(xp + 8);
        const __nv_bfloat162* xa = reinterpret_cast<const __nv_bfloat162*>(&x_lo);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x_hi);
        float a0 = 0.0f;
        float a1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float2 xf0 = __bfloat1622float2(xa[i]), xf1 = __bfloat1622float2(xb[i]);
          float2 f0a = __bfloat1622float2(w0a[i]), f0b = __bfloat1622float2(w0b[i]);
          float2 f1a = __bfloat1622float2(w1a[i]), f1b = __bfloat1622float2(w1b[i]);
          a0 = fmaf(xf0.x, f0a.x, fmaf(xf0.y, f0a.y, a0));
          a0 = fmaf(xf1.x, f0b.x, fmaf(xf1.y, f0b.y, a0));
          a1 = fmaf(xf0.x, f1a.x, fmaf(xf0.y, f1a.y, a1));
          a1 = fmaf(xf1.x, f1b.x, fmaf(xf1.y, f1b.y, a1));
        }
        float v0 = warp::reduce_sum(a0);
        float v1 = warp::reduce_sum(a1);
        if (lane == 0) {
          smem[0][warp_id][m] = v0;
          smem[1][warp_id][m] = v1;
        }
      }
    } else {
      const uint32_t r0 = bid * 2;
      const uint8_t* __restrict__ w0 = params.w_down + static_cast<int64_t>(r0) * K + k_off;
      const uint8_t* __restrict__ w1 = w0 + K;
      const uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(w0));
      const uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(w1));
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k_off;
        __half2 xh[8];
        hc_bf16_vec16_to_h2(*reinterpret_cast<const uint4*>(x_ptr),
                            *reinterpret_cast<const uint4*>(x_ptr + 8), xh);
        float v0 = warp::reduce_sum(hc_dot16_h2(xh, wv0));
        float v1 = warp::reduce_sum(hc_dot16_h2(xh, wv1));
        if (lane == 0) {
          smem[0][warp_id][m] = v0;
          smem[1][warp_id][m] = v1;
        }
      }
    }
  } else {
    const uint32_t r0 = bid * 2;
    const uint8_t* __restrict__ w0 = params.w_down + static_cast<int64_t>(r0) * K + k_off;
    const uint8_t* __restrict__ w1 = w0 + K;
    const uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(w0));
    const uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(w1));
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k_off;
      __half2 xh[8];
      hc_bf16_vec16_to_h2(*reinterpret_cast<const uint4*>(x_ptr),
                          *reinterpret_cast<const uint4*>(x_ptr + 8), xh);
      float v0 = warp::reduce_sum(hc_dot16_h2(xh, wv0));
      float v1 = warp::reduce_sum(hc_dot16_h2(xh, wv1));
      if (lane == 0) {
        smem[0][warp_id][m] = v0;
        smem[1][warp_id][m] = v1;
      }
    }
  }

  __syncthreads();

  if (tid < kM * 2) {
    const uint32_t row = tid & 1;
    const uint32_t m = tid >> 1;
    float part = smem[row][0][m] + smem[row][1][m] + smem[row][2][m] +
                 smem[row][3][m] + smem[row][4][m];
    params.partials_buf[((bid * 4 + split) * kM + m) * 2 + row] = part;
  }

  __threadfence();
  __syncthreads();

  __shared__ int s_last;
  if (tid == 0) {
    s_last = (atomicAdd(&params.done_buf[bid], 1) == 3) ? 1 : 0;
  }
  __syncthreads();

  if (s_last) {
    if (tid < kM * 2) {
      const uint32_t row = tid & 1;
      const uint32_t m = tid >> 1;
      constexpr uint32_t stride = kM * 2;
      const float* pbase = params.partials_buf + (bid * 4) * stride + m * 2 + row;
      float tot = hc_ld_global_cg_f32(pbase) +
                  hc_ld_global_cg_f32(pbase + stride) +
                  hc_ld_global_cg_f32(pbase + 2 * stride) +
                  hc_ld_global_cg_f32(pbase + 3 * stride);
      if constexpr (kFuseInject) {
        if (bid >= 160) {
          const uint32_t c0 = (bid - 160) * 2;
          params.alpha_out[m * 4 + c0 + row] = 2.0f / (1.0f + __expf(-tot * 0.25f));
        } else {
          const uint32_t r0 = bid * 2;
          float d = tot * __ldg(params.down_scale + r0 + row) * 0.25f;
          params.t_buf[m * R + r0 + row] = __float2half(d / (1.0f + __expf(-d)));
        }
      } else {
        const uint32_t r0 = bid * 2;
        float d = tot * __ldg(params.down_scale + r0 + row) * 0.25f;
        params.t_buf[m * R + r0 + row] = __float2half(d / (1.0f + __expf(-d)));
      }
    }
    if (tid == 0) {
      params.done_buf[bid] = 0;
    }
  }
}

// ============================================================================
// Stage 2 (modes 2/3/5/7): ZERO __syncthreads(), ZERO smem, 640 CTAs x 128 thr
// ============================================================================
template <int kM, bool kWaitPDL, bool kUsePDL>
__global__ __launch_bounds__(128) void hc_mix_up_gate_0bar_fp8_kernel(
    const HcMixSm120Params __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t kHidden = 2560;
  constexpr uint32_t kRowSize = 10240;
  constexpr uint32_t kRank = 320;

  const uint32_t bid = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  const uint32_t b = lane >> 3;
  const uint32_t sub = lane & 7;
  const uint32_t j = bid * 4 + warp_id;
  const uint32_t up_row = b * kHidden + j;

  const uint8_t* __restrict__ w_row = params.w_up + static_cast<int64_t>(up_row) * kRank;

  const uint4 wv0 = *reinterpret_cast<const uint4*>(w_row + (sub << 4));
  const uint4 wv1 = *reinterpret_cast<const uint4*>(w_row + 128 + (sub << 4));
  const uint2 wv2 = *reinterpret_cast<const uint2*>(w_row + 256 + (sub << 3));
  const float us = (sub == 0) ? params.up_scale[up_row] : 0.0f;

  __half2 wh0[8];
  hc_unpack_fp8x16_h2(wv0, wh0);

  PDLWaitPrimary<kWaitPDL>();

  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = 0.0f;

  {
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const __half* tp = params.t_buf + static_cast<int64_t>(m) * kRank + (sub << 4);
      const uint4 t_lo = *reinterpret_cast<const uint4*>(tp);
      const uint4 t_hi = *reinterpret_cast<const uint4*>(tp + 8);
      acc[m] += hc_dot16_t_h2(t_lo, t_hi, wh0);
    }
  }

  {
    __half2 wh1[8];
    hc_unpack_fp8x16_h2(wv1, wh1);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const __half* tp = params.t_buf + static_cast<int64_t>(m) * kRank + 128 + (sub << 4);
      const uint4 t_lo = *reinterpret_cast<const uint4*>(tp);
      const uint4 t_hi = *reinterpret_cast<const uint4*>(tp + 8);
      acc[m] += hc_dot16_t_h2(t_lo, t_hi, wh1);
    }
  }

  {
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wv2);
    __half2 wh2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) wh2[i] = hc_cvt_e4m3x2_to_f16x2(w16[i]);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const __half* tp = params.t_buf + static_cast<int64_t>(m) * kRank + 256 + (sub << 3);
      const uint4 t_vec = *reinterpret_cast<const uint4*>(tp);
      acc[m] += hc_dot8_t_h2(t_vec, wh2);
    }
  }

#pragma unroll
  for (int m = 0; m < kM; ++m) {
    float v = acc[m];
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);

    float val_b = 0.0f;
    if (sub == 0) {
      float gate = 1.0f / (1.0f + __expf(-(v * us)));
      float xv = __bfloat162float(params.x[static_cast<int64_t>(m) * kRowSize + up_row]);
      val_b = gate * xv;
    }
    val_b += __shfl_xor_sync(0xffffffffu, val_b, 8);
    val_b += __shfl_xor_sync(0xffffffffu, val_b, 16);

    if (lane == 0) {
      params.out[static_cast<int64_t>(m) * kHidden + j] = __float2bfloat16(0.25f * val_b);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}



// V19: 160 CTAs x 256 threads with ALL 5 uint4s (80B/thread = 100% of w_up!)
// prefetched with plain loads BEFORE PDLWaitPrimary so all 5 DRAM requests overlap
// concurrently with cn_down's tail via hardware PDL (zero c=1..4 DRAM stalls!).
template <int kM, bool kUsePDL, bool kEarlyTrigger = false, bool kStream = false>
__global__ __launch_bounds__(256) void hc_mix_up_gate_pdl_all5_fp8_kernel(
    const HcMixSm120Params __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t kJPerCta = 16;
  constexpr uint32_t kHidden = 2560;
  constexpr uint32_t kRowSize = 10240;
  constexpr uint32_t kRank = 320;

  const uint32_t bid = blockIdx.x;
  const uint32_t tid = threadIdx.x;  // 0..255

  const uint32_t row_in_cta = (tid >> 2);  // 0..63
  const uint32_t sub = tid & 3;            // 0..3
  const uint32_t b = row_in_cta >> 4;      // 0..3
  const uint32_t j_loc = row_in_cta & 15;  // 0..15
  const uint32_t j = bid * kJPerCta + j_loc;
  const uint32_t up_row = b * kHidden + j;

  const uint8_t* __restrict__ w_row = params.w_up + static_cast<int64_t>(up_row) * kRank;
  // All 5 static weight chunks prefetched BEFORE PDLWaitPrimary!
  uint4 wv_all[5];
#pragma unroll
  for (uint32_t c = 0; c < 5; ++c) {
    wv_all[c] = kStream ? sm120_ld_stream_u4(w_row + (c * 4 + sub) * 16) : *reinterpret_cast<const uint4*>(w_row + (c * 4 + sub) * 16);
  }
  const float us = (sub == 0) ? params.up_scale[up_row] : 0.0f;

  PDLWaitPrimary<kUsePDL>();
  if constexpr (kEarlyTrigger) { PDLTriggerSecondary<kUsePDL>(); }

  __shared__ __half2 smem_t[kM][kRank / 2];  // 640 B * kM
  for (uint32_t idx = tid; idx < kM * (kRank / 2); idx += 256) {
    const uint32_t m = idx / (kRank / 2);
    const uint32_t r2 = idx - m * (kRank / 2);
    smem_t[m][r2] = *reinterpret_cast<const __half2*>(params.t_buf + m * kRank + r2 * 2);
  }
  __syncthreads();

  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = 0.f;

#pragma unroll
  for (uint32_t c = 0; c < 5; ++c) {
    const uint32_t col = (c * 4 + sub) * 16;
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wv_all[c]);
    __half2 wh[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) wh[i] = hc_cvt_e4m3x2_to_f16x2(w16[i]);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const __half2* tp = &smem_t[m][col >> 1];
      __half2 s0 = __hmul2(tp[0], wh[0]);
      __half2 s1 = __hmul2(tp[1], wh[1]);
      s0 = __hfma2(tp[2], wh[2], s0); s1 = __hfma2(tp[3], wh[3], s1);
      s0 = __hfma2(tp[4], wh[4], s0); s1 = __hfma2(tp[5], wh[5], s1);
      s0 = __hfma2(tp[6], wh[6], s0); s1 = __hfma2(tp[7], wh[7], s1);
      float2 f0 = __half22float2(__hadd2(s0, s1));
      acc[m] += f0.x + f0.y;
    }
  }

#pragma unroll
  for (int m = 0; m < kM; ++m) {
    acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 1);
    acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 2);
  }

  __shared__ float smem_b[kM][4][kJPerCta];
  if (sub == 0) {
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      float gate = 1.0f / (1.0f + __expf(-(acc[m] * us)));
      float xv = __bfloat162float(params.x[static_cast<int64_t>(m) * kRowSize + up_row]);
      smem_b[m][b][j_loc] = gate * xv;
    }
  }
  __syncthreads();

  if (tid < kM * kJPerCta) {
    const uint32_t m = tid / kJPerCta;
    const uint32_t jl = tid - m * kJPerCta;
    float mean_v = 0.25f * (smem_b[m][0][jl] + smem_b[m][1][jl] + smem_b[m][2][jl] + smem_b[m][3][jl]);
    params.out[static_cast<int64_t>(m) * kHidden + bid * kJPerCta + jl] = __float2bfloat16(mean_v);
  }

  if constexpr (!kEarlyTrigger) { PDLTriggerSecondary<kUsePDL>(); }
}

// V20: 160 CTAs x 256 threads, ALL 5 w_up uint4s pre-PDL, 16-lane subgroup lane remap
// (ZERO smem_b, ZERO 2nd __syncthreads()!), optional early PDLTriggerSecondary for next GEMV!
template <int kM, bool kUsePDL, bool kEarlyTrigger = false>
__global__ __launch_bounds__(256) void hc_mix_up_gate_pdl_all5_1bar_fp8_kernel(
    const HcMixSm120Params __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t kJPerCta = 16;
  constexpr uint32_t kHidden = 2560;
  constexpr uint32_t kRowSize = 10240;
  constexpr uint32_t kRank = 320;

  const uint32_t bid = blockIdx.x;
  const uint32_t tid = threadIdx.x;

  const uint32_t j_loc = tid >> 4;
  const uint32_t b = (tid >> 2) & 3;
  const uint32_t sub = tid & 3;
  const uint32_t j = bid * kJPerCta + j_loc;
  const uint32_t up_row = b * kHidden + j;

  const uint8_t* __restrict__ w_row = params.w_up + static_cast<int64_t>(up_row) * kRank;
  uint4 wv_all[5];
#pragma unroll
  for (uint32_t c = 0; c < 5; ++c) {
    wv_all[c] = *reinterpret_cast<const uint4*>(w_row + (c * 4 + sub) * 16);
  }
  const float us = (sub == 0) ? params.up_scale[up_row] : 0.0f;

  PDLWaitPrimary<kUsePDL>();
  if constexpr (kEarlyTrigger) {
    PDLTriggerSecondary<kUsePDL>();
  }

  __shared__ __half2 smem_t[kM][kRank / 2];
  for (uint32_t idx = tid; idx < kM * (kRank / 2); idx += 256) {
    const uint32_t m = idx / (kRank / 2);
    const uint32_t r2 = idx - m * (kRank / 2);
    smem_t[m][r2] = *reinterpret_cast<const __half2*>(params.t_buf + m * kRank + r2 * 2);
  }
  __syncthreads();

  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = 0.f;

#pragma unroll
  for (uint32_t c = 0; c < 5; ++c) {
    const uint32_t col = (c * 4 + sub) * 16;
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wv_all[c]);
    __half2 wh[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) wh[i] = hc_cvt_e4m3x2_to_f16x2(w16[i]);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const __half2* tp = &smem_t[m][col >> 1];
      __half2 s0 = __hmul2(tp[0], wh[0]);
      __half2 s1 = __hmul2(tp[1], wh[1]);
      s0 = __hfma2(tp[2], wh[2], s0); s1 = __hfma2(tp[3], wh[3], s1);
      s0 = __hfma2(tp[4], wh[4], s0); s1 = __hfma2(tp[5], wh[5], s1);
      s0 = __hfma2(tp[6], wh[6], s0); s1 = __hfma2(tp[7], wh[7], s1);
      float2 f0 = __half22float2(__hadd2(s0, s1));
      acc[m] += f0.x + f0.y;
    }
  }

  const uint32_t hw_base = (tid & 16u);
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 1);
    acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 2);
    float prod = 0.0f;
    if (sub == 0) {
      float gate = 1.0f / (1.0f + __expf(-(acc[m] * us)));
      float xv = __bfloat162float(params.x[static_cast<int64_t>(m) * kRowSize + up_row]);
      prod = gate * xv;
    }
    float b0 = __shfl_sync(0xffffffffu, prod, hw_base + 0);
    float b1 = __shfl_sync(0xffffffffu, prod, hw_base + 4);
    float b2 = __shfl_sync(0xffffffffu, prod, hw_base + 8);
    float b3 = __shfl_sync(0xffffffffu, prod, hw_base + 12);
    if (b == 0 && sub == 0) {
      float mean_v = 0.25f * (((b0 + b1) + b2) + b3);
      params.out[static_cast<int64_t>(m) * kHidden + j] = __float2bfloat16(mean_v);
    }
  }

  if constexpr (!kEarlyTrigger) {
    PDLTriggerSecondary<kUsePDL>();
  }
}

// V15 Zero-K-loop, 100% pre-PDL static weight prefetch up_gate kernels:
// 8 threads/row (sub=0..7): sub<4 loads 3 uint4s, sub>=4 loads 2 uint4s (20 uint4s = 320 FP8 cols).
template <int kM, int kJPerCta, bool kUsePDL>
__global__ __launch_bounds__(kJPerCta * 32) void hc_mix_up_gate_zeroloop_pdl_fp8_kernel(
    const HcMixSm120Params __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t kHidden = 2560;
  constexpr uint32_t kRowSize = 10240;
  constexpr uint32_t kRank = 320;
  constexpr uint32_t kThreads = kJPerCta * 32;

  const uint32_t bid = blockIdx.x;
  const uint32_t tid = threadIdx.x;

  const uint32_t row_in_cta = tid >> 3;
  const uint32_t sub = tid & 7;
  const uint32_t b = row_in_cta / kJPerCta;
  const uint32_t j_loc = row_in_cta - b * kJPerCta;
  const uint32_t j = bid * kJPerCta + j_loc;
  const uint32_t up_row = b * kHidden + j;

  const uint8_t* __restrict__ w_row = params.w_up + static_cast<int64_t>(up_row) * kRank;
  const uint4 wv0 = sm120_ld_stream_u4(w_row + sub * 16);
  const uint4 wv1 = *reinterpret_cast<const uint4*>(w_row + (8 + sub) * 16);
  uint4 wv2 = make_uint4(0, 0, 0, 0);
  if (sub < 4) {
    wv2 = *reinterpret_cast<const uint4*>(w_row + (16 + sub) * 16);
  }
  const float us = (sub == 0) ? params.up_scale[up_row] : 0.0f;

  PDLWaitPrimary<kUsePDL>();

  __shared__ __half2 smem_t[kM][kRank / 2];
  for (uint32_t idx = tid; idx < kM * (kRank / 2); idx += kThreads) {
    const uint32_t m = idx / (kRank / 2);
    const uint32_t r2 = idx - m * (kRank / 2);
    smem_t[m][r2] = *reinterpret_cast<const __half2*>(params.t_buf + m * kRank + r2 * 2);
  }
  __syncthreads();

  const uint16_t* w0_16 = reinterpret_cast<const uint16_t*>(&wv0);
  const uint16_t* w1_16 = reinterpret_cast<const uint16_t*>(&wv1);
  const uint16_t* w2_16 = reinterpret_cast<const uint16_t*>(&wv2);
  __half2 wh0[8], wh1[8], wh2[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    wh0[i] = hc_cvt_e4m3x2_to_f16x2(w0_16[i]);
    wh1[i] = hc_cvt_e4m3x2_to_f16x2(w1_16[i]);
    if (sub < 4) wh2[i] = hc_cvt_e4m3x2_to_f16x2(w2_16[i]);
  }

  float acc[kM];
  const uint32_t col0 = sub * 8;
  const uint32_t col1 = (8 + sub) * 8;
  const uint32_t col2 = (16 + sub) * 8;

#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const __half2* tp0 = &smem_t[m][col0];
    const __half2* tp1 = &smem_t[m][col1];
    __half2 s0 = __hmul2(tp0[0], wh0[0]);
    __half2 s1 = __hmul2(tp0[1], wh0[1]);
    s0 = __hfma2(tp0[2], wh0[2], s0); s1 = __hfma2(tp0[3], wh0[3], s1);
    s0 = __hfma2(tp0[4], wh0[4], s0); s1 = __hfma2(tp0[5], wh0[5], s1);
    s0 = __hfma2(tp0[6], wh0[6], s0); s1 = __hfma2(tp0[7], wh0[7], s1);
    s0 = __hfma2(tp1[0], wh1[0], s0); s1 = __hfma2(tp1[1], wh1[1], s1);
    s0 = __hfma2(tp1[2], wh1[2], s0); s1 = __hfma2(tp1[3], wh1[3], s1);
    s0 = __hfma2(tp1[4], wh1[4], s0); s1 = __hfma2(tp1[5], wh1[5], s1);
    s0 = __hfma2(tp1[6], wh1[6], s0); s1 = __hfma2(tp1[7], wh1[7], s1);
    if (sub < 4) {
      const __half2* tp2 = &smem_t[m][col2];
      s0 = __hfma2(tp2[0], wh2[0], s0); s1 = __hfma2(tp2[1], wh2[1], s1);
      s0 = __hfma2(tp2[2], wh2[2], s0); s1 = __hfma2(tp2[3], wh2[3], s1);
      s0 = __hfma2(tp2[4], wh2[4], s0); s1 = __hfma2(tp2[5], wh2[5], s1);
      s0 = __hfma2(tp2[6], wh2[6], s0); s1 = __hfma2(tp2[7], wh2[7], s1);
    }
    float2 f0 = __half22float2(__hadd2(s0, s1));
    acc[m] = f0.x + f0.y;
  }

#pragma unroll
  for (int m = 0; m < kM; ++m) {
    acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 1);
    acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 2);
    acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 4);
  }

  __shared__ float smem_b[kM][4][kJPerCta];
  if (sub == 0) {
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      float gate = 1.0f / (1.0f + __expf(-(acc[m] * us)));
      float xv = __bfloat162float(params.x[static_cast<int64_t>(m) * kRowSize + up_row]);
      smem_b[m][b][j_loc] = gate * xv;
    }
  }
  __syncthreads();

  if (tid < kM * kJPerCta) {
    const uint32_t m = tid / kJPerCta;
    const uint32_t jl = tid - m * kJPerCta;
    float mean_v = 0.25f * (smem_b[m][0][jl] + smem_b[m][1][jl] + smem_b[m][2][jl] + smem_b[m][3][jl]);
    params.out[static_cast<int64_t>(m) * kHidden + bid * kJPerCta + jl] = __float2bfloat16(mean_v);
  }

  PDLTriggerSecondary<kUsePDL>();
}

// V15 Single-Launch Fused cn_down + up_gate (mode=10, M=1, 162 CTAs x 640t):
template <bool kFuseInject, bool kUsePDL>
__global__ __launch_bounds__(640) void hc_mix_cn_down_up_fused_162x640_fp8_kernel(
    const HcMixCnSm120Params __grid_constant__ params) {
  using namespace device;
  const uint32_t bid = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  constexpr uint32_t K = 10240;
  constexpr uint32_t kHidden = 2560;
  constexpr uint32_t kRank = 320;
  constexpr uint32_t kJPerCta = 16;
  constexpr uint32_t kDownGrid = kFuseInject ? 162u : 160u;

  const uint32_t b_dn = warp_id / 5;
  const uint32_t w_in_b = warp_id - b_dn * 5;
  const uint32_t local = tid - b_dn * 160;
  const uint32_t col = local << 4;
  const uint32_t t_elem_off = tid << 4;

  __shared__ float smem[2][20];
  __shared__ float smem_sq[4][5];
  __shared__ float smem_ds[2];
  __shared__ __half2 smem_t[kRank / 2];
  __shared__ float smem_b[4][kJPerCta];

  if constexpr (kFuseInject) {
    if (bid >= 160) {
      const uint32_t c0 = (bid - 160) * 2;
      const __nv_bfloat16* __restrict__ iw0 = params.inject_weight + static_cast<int64_t>(c0) * K + t_elem_off;
      const __nv_bfloat16* __restrict__ iw1 = iw0 + K;
      const uint4 w0_lo = *reinterpret_cast<const uint4*>(iw0);
      const uint4 w0_hi = *reinterpret_cast<const uint4*>(iw0 + 8);
      const uint4 w1_lo = *reinterpret_cast<const uint4*>(iw1);
      const uint4 w1_hi = *reinterpret_cast<const uint4*>(iw1 + 8);
      const uint4 nw0 = *reinterpret_cast<const uint4*>(params.norm_weight + t_elem_off);
      const uint4 nw1 = *reinterpret_cast<const uint4*>(params.norm_weight + t_elem_off + 8);

      PDLWaitPrimary<kUsePDL>();

      const float a = params.prev_alpha[b_dn];
      const uint4 r0_v = *reinterpret_cast<const uint4*>(params.residual + t_elem_off);
      const uint4 r1_v = *reinterpret_cast<const uint4*>(params.residual + t_elem_off + 8);
      const uint4 y0_v = *reinterpret_cast<const uint4*>(params.block_output + col);
      const uint4 y1_v = *reinterpret_cast<const uint4*>(params.block_output + col + 8);

      const __nv_bfloat162* r0_2 = reinterpret_cast<const __nv_bfloat162*>(&r0_v);
      const __nv_bfloat162* r1_2 = reinterpret_cast<const __nv_bfloat162*>(&r1_v);
      const __nv_bfloat162* y0_2 = reinterpret_cast<const __nv_bfloat162*>(&y0_v);
      const __nv_bfloat162* y1_2 = reinterpret_cast<const __nv_bfloat162*>(&y1_v);
      const __nv_bfloat162* nw0_2 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
      const __nv_bfloat162* nw1_2 = reinterpret_cast<const __nv_bfloat162*>(&nw1);
      const __nv_bfloat162* w0a = reinterpret_cast<const __nv_bfloat162*>(&w0_lo);
      const __nv_bfloat162* w0b = reinterpret_cast<const __nv_bfloat162*>(&w0_hi);
      const __nv_bfloat162* w1a = reinterpret_cast<const __nv_bfloat162*>(&w1_lo);
      const __nv_bfloat162* w1b = reinterpret_cast<const __nv_bfloat162*>(&w1_hi);

      uint4 out_r0, out_r1;
      __nv_bfloat162* or0_2 = reinterpret_cast<__nv_bfloat162*>(&out_r0);
      __nv_bfloat162* or1_2 = reinterpret_cast<__nv_bfloat162*>(&out_r1);
      float sq_sum = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 rf = __bfloat1622float2(r0_2[i]);
        float2 yf = __bfloat1622float2(y0_2[i]);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(fmaf(a, yf.x, rf.x), fmaf(a, yf.y, rf.y));
        or0_2[i] = b2;
        float2 bf = __bfloat1622float2(b2);
        sq_sum = fmaf(bf.x, bf.x, fmaf(bf.y, bf.y, sq_sum));
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 rf = __bfloat1622float2(r1_2[i]);
        float2 yf = __bfloat1622float2(y1_2[i]);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(fmaf(a, yf.x, rf.x), fmaf(a, yf.y, rf.y));
        or1_2[i] = b2;
        float2 bf = __bfloat1622float2(b2);
        sq_sum = fmaf(bf.x, bf.x, fmaf(bf.y, bf.y, sq_sum));
      }
      sq_sum = warp::reduce_sum(sq_sum);
      if (lane == 0) smem_sq[b_dn][w_in_b] = sq_sum;
      __syncthreads();
      const float inv_rms = rsqrtf(
          (smem_sq[b_dn][0] + smem_sq[b_dn][1] + smem_sq[b_dn][2] +
           smem_sq[b_dn][3] + smem_sq[b_dn][4]) * (1.0f / static_cast<float>(kHidden)) + params.eps);

      float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 bf0 = __bfloat1622float2(or0_2[i]), wf0 = __bfloat1622float2(nw0_2[i]);
        __nv_bfloat162 n0 = __floats2bfloat162_rn(bf0.x * inv_rms * (1.0f + wf0.x), bf0.y * inv_rms * (1.0f + wf0.y));
        float2 bf1 = __bfloat1622float2(or1_2[i]), wf1 = __bfloat1622float2(nw1_2[i]);
        __nv_bfloat162 n1 = __floats2bfloat162_rn(bf1.x * inv_rms * (1.0f + wf1.x), bf1.y * inv_rms * (1.0f + wf1.y));
        float2 xf0 = __bfloat1622float2(n0), xf1 = __bfloat1622float2(n1);
        float2 f0a = __bfloat1622float2(w0a[i]), f0b = __bfloat1622float2(w0b[i]);
        float2 f1a = __bfloat1622float2(w1a[i]), f1b = __bfloat1622float2(w1b[i]);
        a0 = fmaf(xf0.x, f0a.x, fmaf(xf0.y, f0a.y, a0));
        a0 = fmaf(xf1.x, f0b.x, fmaf(xf1.y, f0b.y, a0));
        a1 = fmaf(xf0.x, f1a.x, fmaf(xf0.y, f1a.y, a1));
        a1 = fmaf(xf1.x, f1b.x, fmaf(xf1.y, f1b.y, a1));
      }
      float v0 = warp::reduce_sum(a0);
      float v1 = warp::reduce_sum(a1);
      if (lane == 0) { smem[0][warp_id] = v0; smem[1][warp_id] = v1; }
      __syncthreads();
      if (warp_id == 0) {
        float s0 = warp::reduce_sum((lane < 20) ? smem[0][lane] : 0.0f);
        float s1 = warp::reduce_sum((lane < 20) ? smem[1][lane] : 0.0f);
        if (lane == 0) {
          params.alpha_out[c0 + 0] = 2.0f / (1.0f + __expf(-s0 * 0.25f));
          params.alpha_out[c0 + 1] = 2.0f / (1.0f + __expf(-s1 * 0.25f));
        }
      }
      __threadfence();
      __syncthreads();
      if (tid == 0) {
        uint32_t target = hc_ld_cg_u32(&params.barrier_buf[1]) + 1u;
        if (hc_atom_add_acq_rel_u32(&params.barrier_buf[0], 1u) == kDownGrid - 1u) {
          hc_st_cg_u32(&params.barrier_buf[0], 0u);
          __threadfence();
          hc_st_cg_u32(&params.barrier_buf[1], target);
        }
      }
      return;
    }
  }

  const uint32_t r0 = bid * 2;
  const uint8_t* __restrict__ w0 = params.w_down + static_cast<int64_t>(r0) * K + t_elem_off;
  const uint8_t* __restrict__ w1 = w0 + K;
  const uint4 wv0 = *reinterpret_cast<const uint4*>(w0);
  const uint4 wv1 = *reinterpret_cast<const uint4*>(w1);
  const uint4 nw0 = *reinterpret_cast<const uint4*>(params.norm_weight + t_elem_off);
  const uint4 nw1 = *reinterpret_cast<const uint4*>(params.norm_weight + t_elem_off + 8);
  if (tid < 2) smem_ds[tid] = params.down_scale[r0 + tid];

  PDLWaitPrimary<kUsePDL>();

  const float a = params.prev_alpha[b_dn];
  const uint4 r0_v = *reinterpret_cast<const uint4*>(params.residual + t_elem_off);
  const uint4 r1_v = *reinterpret_cast<const uint4*>(params.residual + t_elem_off + 8);
  const uint4 y0_v = *reinterpret_cast<const uint4*>(params.block_output + col);
  const uint4 y1_v = *reinterpret_cast<const uint4*>(params.block_output + col + 8);

  const __nv_bfloat162* r0_2 = reinterpret_cast<const __nv_bfloat162*>(&r0_v);
  const __nv_bfloat162* r1_2 = reinterpret_cast<const __nv_bfloat162*>(&r1_v);
  const __nv_bfloat162* y0_2 = reinterpret_cast<const __nv_bfloat162*>(&y0_v);
  const __nv_bfloat162* y1_2 = reinterpret_cast<const __nv_bfloat162*>(&y1_v);
  const __nv_bfloat162* nw0_2 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
  const __nv_bfloat162* nw1_2 = reinterpret_cast<const __nv_bfloat162*>(&nw1);

  uint4 out_r0, out_r1;
  __nv_bfloat162* or0_2 = reinterpret_cast<__nv_bfloat162*>(&out_r0);
  __nv_bfloat162* or1_2 = reinterpret_cast<__nv_bfloat162*>(&out_r1);
  float sq_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 rf = __bfloat1622float2(r0_2[i]);
    float2 yf = __bfloat1622float2(y0_2[i]);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(fmaf(a, yf.x, rf.x), fmaf(a, yf.y, rf.y));
    or0_2[i] = b2;
    float2 bf = __bfloat1622float2(b2);
    sq_sum = fmaf(bf.x, bf.x, fmaf(bf.y, bf.y, sq_sum));
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 rf = __bfloat1622float2(r1_2[i]);
    float2 yf = __bfloat1622float2(y1_2[i]);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(fmaf(a, yf.x, rf.x), fmaf(a, yf.y, rf.y));
    or1_2[i] = b2;
    float2 bf = __bfloat1622float2(b2);
    sq_sum = fmaf(bf.x, bf.x, fmaf(bf.y, bf.y, sq_sum));
  }
  sq_sum = warp::reduce_sum(sq_sum);
  if (lane == 0) smem_sq[b_dn][w_in_b] = sq_sum;
  __syncthreads();
  const float inv_rms = rsqrtf(
      (smem_sq[b_dn][0] + smem_sq[b_dn][1] + smem_sq[b_dn][2] +
       smem_sq[b_dn][3] + smem_sq[b_dn][4]) * (1.0f / static_cast<float>(kHidden)) + params.eps);

  uint4 out_n0, out_n1;
  __nv_bfloat162* on0_2 = reinterpret_cast<__nv_bfloat162*>(&out_n0);
  __nv_bfloat162* on1_2 = reinterpret_cast<__nv_bfloat162*>(&out_n1);
  __half2 xh[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 bf = __bfloat1622float2(or0_2[i]);
    float2 wf = __bfloat1622float2(nw0_2[i]);
    __nv_bfloat162 n2 = __floats2bfloat162_rn(bf.x * inv_rms * (1.0f + wf.x), bf.y * inv_rms * (1.0f + wf.y));
    on0_2[i] = n2;
    float2 nf = __bfloat1622float2(n2);
    xh[i] = __floats2half2_rn(nf.x, nf.y);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 bf = __bfloat1622float2(or1_2[i]);
    float2 wf = __bfloat1622float2(nw1_2[i]);
    __nv_bfloat162 n2 = __floats2bfloat162_rn(bf.x * inv_rms * (1.0f + wf.x), bf.y * inv_rms * (1.0f + wf.y));
    on1_2[i] = n2;
    float2 nf = __bfloat1622float2(n2);
    xh[4 + i] = __floats2half2_rn(nf.x, nf.y);
  }

  if (bid == 0) {
    *reinterpret_cast<uint4*>(params.out_residual + t_elem_off) = out_r0;
    *reinterpret_cast<uint4*>(params.out_residual + t_elem_off + 8) = out_r1;
    *reinterpret_cast<uint4*>(params.out_normed + t_elem_off) = out_n0;
    *reinterpret_cast<uint4*>(params.out_normed + t_elem_off + 8) = out_n1;
  }

  float v0 = warp::reduce_sum(hc_dot16_h2(xh, wv0));
  float v1 = warp::reduce_sum(hc_dot16_h2(xh, wv1));
  if (lane == 0) { smem[0][warp_id] = v0; smem[1][warp_id] = v1; }
  __syncthreads();

  if (warp_id == 0) {
    float s0 = warp::reduce_sum((lane < 20) ? smem[0][lane] : 0.0f);
    float s1 = warp::reduce_sum((lane < 20) ? smem[1][lane] : 0.0f);
    if (lane == 0) {
      float d0 = s0 * smem_ds[0] * 0.25f;
      float d1 = s1 * smem_ds[1] * 0.25f;
      params.t_buf[r0 + 0] = __float2half(d0 / (1.0f + __expf(-d0)));
      params.t_buf[r0 + 1] = __float2half(d1 / (1.0f + __expf(-d1)));
    }
  }
  __threadfence();
  __syncthreads();

  uint4 uw0 = make_uint4(0, 0, 0, 0);
  uint4 uw1 = make_uint4(0, 0, 0, 0);
  float us = 0.0f;
  uint32_t up_row = 0, sub = 0, b_up = 0, j_loc = 0;
  const uint8_t* __restrict__ w_row = nullptr;
  if (tid < 256) {
    const uint32_t row_in_cta = tid >> 2;  // 0..63
    sub = tid & 3;                         // 0..3
    b_up = row_in_cta >> 4;                // 0..3
    j_loc = row_in_cta & 15;               // 0..15
    const uint32_t j = bid * kJPerCta + j_loc;
    up_row = b_up * kHidden + j;
    w_row = params.w_up + static_cast<int64_t>(up_row) * kRank;
    uw0 = __ldg(reinterpret_cast<const uint4*>(w_row + sub * 16));
    uw1 = __ldg(reinterpret_cast<const uint4*>(w_row + (4 + sub) * 16));
    if (sub == 0) us = __ldg(&params.up_scale[up_row]);
  }

  if (tid == 0) {
    uint32_t target = hc_ld_cg_u32(&params.barrier_buf[1]) + 1u;
    if (hc_atom_add_acq_rel_u32(&params.barrier_buf[0], 1u) == kDownGrid - 1u) {
      hc_st_cg_u32(&params.barrier_buf[0], 0u);
      __threadfence();
      hc_st_cg_u32(&params.barrier_buf[1], target);
    } else {
      while (hc_ld_cg_u32(&params.barrier_buf[1]) < target) {}
    }
  }
  __syncthreads();

  if (tid < (kRank / 2)) {
    uint32_t raw = hc_ld_cg_h2_u32(reinterpret_cast<const __half2*>(params.t_buf) + tid);
    smem_t[tid] = *reinterpret_cast<const __half2*>(&raw);
  }
  __syncthreads();

  if (tid < 256) {
    float acc = 0.0f;
    uint4 wv = uw0;
    uint4 wv_next = uw1;
#pragma unroll
    for (uint32_t c = 0; c < 5; ++c) {
      const uint32_t col_u = (c * 4 + sub) * 16;
      uint4 wv_cur = wv;
      wv = wv_next;
      if (c + 2 < 5) {
        wv_next = __ldg(reinterpret_cast<const uint4*>(w_row + ((c + 2) * 4 + sub) * 16));
      }
      const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wv_cur);
      __half2 wh[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) wh[i] = hc_cvt_e4m3x2_to_f16x2(w16[i]);
      const __half2* tp = &smem_t[col_u >> 1];
      __half2 s0 = __hmul2(tp[0], wh[0]);
      __half2 s1 = __hmul2(tp[1], wh[1]);
      s0 = __hfma2(tp[2], wh[2], s0); s1 = __hfma2(tp[3], wh[3], s1);
      s0 = __hfma2(tp[4], wh[4], s0); s1 = __hfma2(tp[5], wh[5], s1);
      s0 = __hfma2(tp[6], wh[6], s0); s1 = __hfma2(tp[7], wh[7], s1);
      float2 f0 = __half22float2(__hadd2(s0, s1));
      acc += f0.x + f0.y;
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);

    if (sub == 0) {
      float gate = 1.0f / (1.0f + __expf(-(acc * us)));
      uint16_t x_raw;
      asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(x_raw) : "l"(params.out_normed + up_row) : "memory");
      __nv_bfloat16 xb = *reinterpret_cast<const __nv_bfloat16*>(&x_raw);
      smem_b[b_up][j_loc] = gate * __bfloat162float(xb);
    }
  }
  __syncthreads();

  if (tid < kJPerCta) {
    float mean_v = 0.25f * (smem_b[0][tid] + smem_b[1][tid] + smem_b[2][tid] + smem_b[3][tid]);
    params.out[bid * kJPerCta + tid] = __float2bfloat16(mean_v);
  }

  PDLTriggerSecondary<kUsePDL>();
}

// SM120 M=2..4 winning up+gate kernel (mode=44): 183 CTAs x 448t (kJPerCta=14, 97.3% of 188 SMs),
// 1 warp per output col j, uint2 ld.global.cs.v2.b32 weights, 0 smem_b, 1 __syncthreads(),
// L2-coherent ld.global.cg.u16 preX before PDLWaitPrimary.
template <int kM, int kJPerCta, bool kUsePDL, bool kEarlyTrigger = true, bool kStream = true, bool kPreX = false>
__global__ __launch_bounds__(kJPerCta * 32) void hc_mix_up_gate_1warp_u2_fp8_kernel(
    const HcMixSm120Params __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t kHidden = 2560;
  constexpr uint32_t kRowSize = 10240;
  constexpr uint32_t kRank = 320;
  constexpr uint32_t kThreads = kJPerCta * 32;

  const uint32_t bid = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t j_loc = tid >> 5;       // 0..kJPerCta-1 (warp_id)
  const uint32_t lane = tid & 31;        // 0..31
  const uint32_t b = lane >> 3;          // 0..3 (branch)
  const uint32_t sub = lane & 7;         // 0..7 (8 threads/row, 8B x 5 chunks = 40B/th)
  const uint32_t j = bid * kJPerCta + j_loc;
  const bool valid_j = (j < kHidden);
  const uint32_t up_row = b * kHidden + (valid_j ? j : 0u);

  const uint8_t* __restrict__ w_row = params.w_up + static_cast<int64_t>(up_row) * kRank;
  uint2 wv[5];
  if (valid_j) {
#pragma unroll
    for (uint32_t c = 0; c < 5; ++c) {
      const uint32_t off = (c * 8 + sub) * 8;  // 0..312 in 64B coalesced chunks!
      if constexpr (kStream) {
        uint32_t lo, hi;
        asm volatile("ld.global.cs.v2.b32 {%0, %1}, [%2];"
                     : "=r"(lo), "=r"(hi) : "l"(w_row + off));
        wv[c] = make_uint2(lo, hi);
      } else {
        wv[c] = *reinterpret_cast<const uint2*>(w_row + off);
      }
    }
  }
  const float us = (valid_j && sub == 0) ? params.up_scale[up_row] : 0.0f;
  float xv_pre[kM];
  if constexpr (kPreX) {
    if (valid_j && sub == 0) {
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        uint16_t raw_x;
        asm volatile("ld.global.cg.u16 %0, [%1];"
                     : "=h"(raw_x) : "l"(params.x + static_cast<int64_t>(m) * kRowSize + up_row));
        xv_pre[m] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw_x));
      }
    }
  }

  PDLWaitPrimary<kUsePDL>();
  if constexpr (kEarlyTrigger) { PDLTriggerSecondary<kUsePDL>(); }

  __shared__ __half2 smem_t[kM][kRank / 2];  // 640 B * kM
  for (uint32_t idx = tid; idx < kM * (kRank / 2); idx += kThreads) {
    const uint32_t m = idx / (kRank / 2);
    const uint32_t r2 = idx - m * (kRank / 2);
    smem_t[m][r2] = *reinterpret_cast<const __half2*>(params.t_buf + m * kRank + r2 * 2);
  }
  __syncthreads();

  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = 0.0f;

#pragma unroll
  for (uint32_t c = 0; c < 5; ++c) {
    const uint32_t col = (c * 8 + sub) * 8;
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wv[c]);
    __half2 wh[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) wh[i] = hc_cvt_e4m3x2_to_f16x2(w16[i]);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const __half2* tp = &smem_t[m][col >> 1];
      __half2 s0 = __hmul2(tp[0], wh[0]);
      __half2 s1 = __hmul2(tp[1], wh[1]);
      s0 = __hfma2(tp[2], wh[2], s0);
      s1 = __hfma2(tp[3], wh[3], s1);
      float2 f0 = __half22float2(__hadd2(s0, s1));
      acc[m] += f0.x + f0.y;
    }
  }

  // Reduce 8 sub-threads within each branch (xor 1, 2, 4), then apply gate*x on sub==0,
  // then reduce 4 branches across lanes 0, 8, 16, 24 via xor 8, 16 -> ZERO smem_b!
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 1);
    acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 2);
    acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 4);
    float gx = 0.0f;
    if (sub == 0) {
      float gate = 1.0f / (1.0f + __expf(-(acc[m] * us)));
      float xv = kPreX ? xv_pre[m] : __bfloat162float(params.x[static_cast<int64_t>(m) * kRowSize + up_row]);
      gx = gate * xv;
    }
    gx += __shfl_xor_sync(0xffffffffu, gx, 8);
    gx += __shfl_xor_sync(0xffffffffu, gx, 16);
    if (valid_j && lane == 0) {
      params.out[static_cast<int64_t>(m) * kHidden + j] = __float2bfloat16(gx * 0.25f);
    }
  }
  if constexpr (!kEarlyTrigger) { PDLTriggerSecondary<kUsePDL>(); }
}

template <bool kUsePDL>
struct HcMixSm120Kernel {
  template <int kM, bool kFuseInject>
  static void launch(const HcMixSm120Params& p, int64_t mode, DLDevice dev) {
    using namespace host;
    const uint32_t down_grid = kFuseInject ? 162 : 160;
    if (mode == 1) {
      LaunchKernel(dim3(down_grid), 160, dev).enable_pdl(kUsePDL)(
          hc_mix_down_pdl_fp8_kernel<kM, kFuseInject, kUsePDL>, p);
      LaunchKernel(dim3(160), 256, dev).enable_pdl(kUsePDL)(
          hc_mix_up_gate_pdl_fp8_kernel<kM, kUsePDL>, p);
    } else if (mode == 2) {
      LaunchKernel(dim3(down_grid, 4), 160, dev).enable_pdl(false)(
          hc_mix_down_splitk4_fp8_kernel<kM, kFuseInject>, p);
      LaunchKernel(dim3(640), 128, dev).enable_pdl(kUsePDL)(
          hc_mix_up_gate_0bar_fp8_kernel<kM, false, kUsePDL>, p);
    } else if (mode == 3) {
      LaunchKernel(dim3(down_grid), 160, dev).enable_pdl(false)(
          hc_mix_down_pdl_fp8_kernel<kM, kFuseInject, false>, p);
      LaunchKernel(dim3(640), 128, dev).enable_pdl(kUsePDL)(
          hc_mix_up_gate_0bar_fp8_kernel<kM, false, kUsePDL>, p);
    } else if (mode == 4) {
      LaunchKernel(dim3(down_grid, 4), 160, dev).enable_pdl(false)(
          hc_mix_down_splitk4_fp8_kernel<kM, kFuseInject>, p);
      LaunchKernel(dim3(160), 256, dev).enable_pdl(kUsePDL)(
          hc_mix_up_gate_pdl_fp8_kernel<kM, kUsePDL>, p);
    } else if (mode == 5) {
      LaunchKernel(dim3(down_grid), 640, dev).enable_pdl(kUsePDL)(
          hc_mix_down_640t_fp8_kernel<kM, kFuseInject, kUsePDL>, p);
      LaunchKernel(dim3(640), 128, dev).enable_pdl(kUsePDL)(
          hc_mix_up_gate_0bar_fp8_kernel<kM, kUsePDL, kUsePDL>, p);
    } else if (mode == 7) {
      LaunchKernel(dim3(down_grid), 160, dev).enable_pdl(kUsePDL)(
          hc_mix_down_pdl_fp8_kernel<kM, kFuseInject, kUsePDL>, p);
      LaunchKernel(dim3(640), 128, dev).enable_pdl(kUsePDL)(
          hc_mix_up_gate_0bar_fp8_kernel<kM, kUsePDL, kUsePDL>, p);
    } else if (mode == 8) {
      LaunchKernel(dim3(down_grid), 640, dev).enable_pdl(kUsePDL)(
          hc_mix_down_640t_fp8_kernel<kM, kFuseInject, kUsePDL>, p);
      LaunchKernel(dim3(320), 256, dev).enable_pdl(kUsePDL)(
          hc_mix_up_gate_zeroloop_pdl_fp8_kernel<kM, 8, kUsePDL>, p);
    } else if (mode == 9) {
      LaunchKernel(dim3(down_grid), 640, dev).enable_pdl(kUsePDL)(
          hc_mix_down_640t_fp8_kernel<kM, kFuseInject, kUsePDL>, p);
      LaunchKernel(dim3(160), 512, dev).enable_pdl(kUsePDL)(
          hc_mix_up_gate_zeroloop_pdl_fp8_kernel<kM, 16, kUsePDL>, p);
    } else if (mode == 11) {
      LaunchKernel(dim3(down_grid), 640, dev).enable_pdl(kUsePDL)(
          hc_mix_down_640t_fp8_kernel<kM, kFuseInject, kUsePDL>, p);
      LaunchKernel(dim3(160), 256, dev).enable_pdl(kUsePDL)(
          hc_mix_up_gate_pdl_all5_fp8_kernel<kM, kUsePDL>, p);
    } else if (mode == 44) {
      // 162x640(p) + 183x448(kJPerCta=14, 1-warp uint2, ld.global.cs, L2-coherent preX)
      LaunchKernel(dim3(down_grid), 640, dev).enable_pdl(kUsePDL)(
          hc_mix_down_640t_fp8_kernel<kM, kFuseInject, kUsePDL, true>, p);
      LaunchKernel(dim3(183), 448, dev).enable_pdl(kUsePDL)(
          hc_mix_up_gate_1warp_u2_fp8_kernel<kM, 14, kUsePDL, true, true, true>, p);
    } else if (mode == 17) {
      LaunchKernel(dim3(down_grid), 640, dev).enable_pdl(kUsePDL)(
          hc_mix_down_640t_fp8_kernel<kM, kFuseInject, kUsePDL, true>, p);
      LaunchKernel(dim3(160), 256, dev).enable_pdl(kUsePDL)(
          hc_mix_up_gate_pdl_all5_fp8_kernel<kM, kUsePDL, true, true>, p);
    } else {
      // Default (mode 0 / mode 6): 162x640t full-PDL down + baseline 160-CTA up_gate (full PDL, bit-exact)
      LaunchKernel(dim3(down_grid), 640, dev).enable_pdl(kUsePDL)(
          hc_mix_down_640t_fp8_kernel<kM, kFuseInject, kUsePDL>, p);
      LaunchKernel(dim3(160), 256, dev).enable_pdl(kUsePDL)(
          hc_mix_up_gate_pdl_fp8_kernel<kM, kUsePDL>, p);
    }
  }

  template <int kM, bool kFuseInject>
  static void launch_cn(
      const HcMixCnSm120Params& cn_p,
      const HcMixSm120Params& mix_p,
      int64_t mode,
      DLDevice dev) {
    using namespace host;
    const uint32_t down_grid = kFuseInject ? 162 : 160;
    if constexpr (kM == 1) {
      if (mode == 10) {
        LaunchKernel(dim3(down_grid), 640, dev).enable_pdl(kUsePDL)(
            hc_mix_cn_down_up_fused_162x640_fp8_kernel<kFuseInject, kUsePDL>, cn_p);
        return;
      }
    }
    if (mode == 12) {
      LaunchKernel(dim3(down_grid), 640, dev).enable_pdl(kUsePDL)(
          hc_mix_cn_down_640t_fp8_kernel<kM, kFuseInject, kUsePDL, true>, cn_p);
      LaunchKernel(dim3(160), 256, dev).enable_pdl(kUsePDL)(
          hc_mix_up_gate_pdl_all5_fp8_kernel<kM, kUsePDL>, mix_p);
    } else if (mode == 13) {
      LaunchKernel(dim3(down_grid), 640, dev).enable_pdl(kUsePDL)(
          hc_mix_cn_down_640t_fp8_kernel<kM, kFuseInject, kUsePDL, true>, cn_p);
      LaunchKernel(dim3(160), 256, dev).enable_pdl(kUsePDL)(
          hc_mix_up_gate_pdl_all5_1bar_fp8_kernel<kM, kUsePDL, false>, mix_p);
    } else if (mode == 14) {
      LaunchKernel(dim3(down_grid), 640, dev).enable_pdl(kUsePDL)(
          hc_mix_cn_down_640t_fp8_kernel<kM, kFuseInject, kUsePDL, true>, cn_p);
      LaunchKernel(dim3(160), 256, dev).enable_pdl(kUsePDL)(
          hc_mix_up_gate_pdl_all5_1bar_fp8_kernel<kM, kUsePDL, true>, mix_p);
    } else if (mode == 16) {
      LaunchKernel(dim3(down_grid), 640, dev).enable_pdl(kUsePDL)(
          hc_mix_cn_down_640t_fp8_kernel<kM, kFuseInject, kUsePDL, true>, cn_p);
      LaunchKernel(dim3(160), 256, dev).enable_pdl(kUsePDL)(
          hc_mix_up_gate_pdl_all5_fp8_kernel<kM, kUsePDL, true, false>, mix_p);
    } else if (mode == 17) {
      LaunchKernel(dim3(down_grid), 640, dev).enable_pdl(kUsePDL)(
          hc_mix_cn_down_640t_fp8_kernel<kM, kFuseInject, kUsePDL, true>, cn_p);
      LaunchKernel(dim3(160), 256, dev).enable_pdl(kUsePDL)(
          hc_mix_up_gate_pdl_all5_fp8_kernel<kM, kUsePDL, true, true>, mix_p);
    } else if (mode == 18) {
      LaunchKernel(dim3(down_grid), 640, dev).enable_pdl(kUsePDL)(
          hc_mix_cn_down_640t_fp8_kernel<kM, kFuseInject, kUsePDL, false>, cn_p);
      LaunchKernel(dim3(160), 256, dev).enable_pdl(kUsePDL)(
          hc_mix_up_gate_pdl_all5_fp8_kernel<kM, kUsePDL, true, false>, mix_p);
    } else if (mode == 15) {
      LaunchKernel(dim3(down_grid), 640, dev).enable_pdl(kUsePDL)(
          hc_mix_cn_down_640t_fp8_kernel<kM, kFuseInject, kUsePDL, true>, cn_p);
      LaunchKernel(dim3(160), 256, dev).enable_pdl(kUsePDL)(
          hc_mix_up_gate_pdl_fp8_kernel<kM, kUsePDL>, mix_p);
    } else {
      LaunchKernel(dim3(down_grid), 640, dev).enable_pdl(kUsePDL)(
          hc_mix_cn_down_640t_fp8_kernel<kM, kFuseInject, kUsePDL, false>, cn_p);
      if (mode == 8) {
        LaunchKernel(dim3(320), 256, dev).enable_pdl(kUsePDL)(
            hc_mix_up_gate_zeroloop_pdl_fp8_kernel<kM, 8, kUsePDL>, mix_p);
      } else if (mode == 9) {
        LaunchKernel(dim3(160), 512, dev).enable_pdl(kUsePDL)(
            hc_mix_up_gate_zeroloop_pdl_fp8_kernel<kM, 16, kUsePDL>, mix_p);
      } else if (mode == 11) {
        LaunchKernel(dim3(160), 256, dev).enable_pdl(kUsePDL)(
            hc_mix_up_gate_pdl_all5_fp8_kernel<kM, kUsePDL>, mix_p);
      } else {
        LaunchKernel(dim3(160), 256, dev).enable_pdl(kUsePDL)(
            hc_mix_up_gate_pdl_fp8_kernel<kM, kUsePDL>, mix_p);
      }
    }
  }

  static void run_impl(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w_down,
      const tvm::ffi::TensorView down_scale,
      const tvm::ffi::TensorView w_up,
      const tvm::ffi::TensorView up_scale,
      const __nv_bfloat16* inject_w_ptr,
      const tvm::ffi::TensorView t_buf,
      float* alpha_out_ptr,
      const tvm::ffi::TensorView partials_buf,
      const tvm::ffi::TensorView done_buf,
      const tvm::ffi::TensorView out,
      int64_t mode,
      bool fuse_inject) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M_, 10240}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({320, 10240}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w_down);
    TensorMatcher({320}).with_dtype<fp32_t>().with_device(device).verify(down_scale);
    TensorMatcher({10240, 320}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w_up);
    TensorMatcher({10240}).with_dtype<fp32_t>().with_device(device).verify(up_scale);
    TensorMatcher({M_, 320}).with_dtype<fp16_t>().with_device(device).verify(t_buf);
    TensorMatcher({162, 4, M_, 2}).with_dtype<fp32_t>().with_device(device).verify(partials_buf);
    TensorMatcher({162}).with_dtype<int32_t>().with_device(device).verify(done_buf);
    TensorMatcher({M_, 2560}).with_dtype<bf16_t>().with_device(device).verify(out);
    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    RuntimeCheck(M >= 1 && M <= 8, "M must be in 1..8");
    const HcMixSm120Params p{
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const uint8_t*>(w_down.data_ptr()),
        static_cast<const float*>(down_scale.data_ptr()),
        static_cast<const uint8_t*>(w_up.data_ptr()),
        static_cast<const float*>(up_scale.data_ptr()),
        inject_w_ptr,
        static_cast<__half*>(t_buf.data_ptr()),
        alpha_out_ptr,
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        static_cast<float*>(partials_buf.data_ptr()),
        static_cast<int32_t*>(done_buf.data_ptr()),
        M,
    };
    const auto dev = device.unwrap();
    if (fuse_inject) {
      switch (M) {
        case 1: launch<1, true>(p, mode, dev); break;
        case 2: launch<2, true>(p, mode, dev); break;
        case 3: launch<3, true>(p, mode, dev); break;
        case 4: launch<4, true>(p, mode, dev); break;
        case 5: launch<5, true>(p, mode, dev); break;
        case 6: launch<6, true>(p, mode, dev); break;
        case 7: launch<7, true>(p, mode, dev); break;
        case 8: launch<8, true>(p, mode, dev); break;
      }
    } else {
      switch (M) {
        case 1: launch<1, false>(p, mode, dev); break;
        case 2: launch<2, false>(p, mode, dev); break;
        case 3: launch<3, false>(p, mode, dev); break;
        case 4: launch<4, false>(p, mode, dev); break;
        case 5: launch<5, false>(p, mode, dev); break;
        case 6: launch<6, false>(p, mode, dev); break;
        case 7: launch<7, false>(p, mode, dev); break;
        case 8: launch<8, false>(p, mode, dev); break;
      }
    }
  }

  static void run_cn_impl(
      const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView prev_alpha,
      const tvm::ffi::TensorView norm_weight,
      double eps,
      const tvm::ffi::TensorView w_down,
      const tvm::ffi::TensorView down_scale,
      const tvm::ffi::TensorView w_up,
      const tvm::ffi::TensorView up_scale,
      const __nv_bfloat16* inject_w_ptr,
      const tvm::ffi::TensorView t_buf,
      float* alpha_out_ptr,
      const tvm::ffi::TensorView out_residual,
      const tvm::ffi::TensorView out_normed,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView barrier_buf,
      int64_t mode,
      bool fuse_inject) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M_, 2560}).with_dtype<bf16_t>().with_device(device).verify(block_output).verify(out);
    TensorMatcher({M_, 10240}).with_dtype<bf16_t>().with_device(device)
        .verify(residual).verify(out_residual).verify(out_normed);
    TensorMatcher({M_, 4}).with_dtype<fp32_t>().with_device(device).verify(prev_alpha);
    TensorMatcher({10240}).with_dtype<bf16_t>().with_device(device).verify(norm_weight);
    TensorMatcher({320, 10240}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w_down);
    TensorMatcher({320}).with_dtype<fp32_t>().with_device(device).verify(down_scale);
    TensorMatcher({10240, 320}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w_up);
    TensorMatcher({10240}).with_dtype<fp32_t>().with_device(device).verify(up_scale);
    TensorMatcher({M_, 320}).with_dtype<fp16_t>().with_device(device).verify(t_buf);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    RuntimeCheck(M >= 1 && M <= 8, "M must be in 1..4 for fused combine+norm+mix");
    auto* out_normed_ptr = static_cast<__nv_bfloat16*>(out_normed.data_ptr());
    TensorMatcher({2}).with_dtype<int32_t>().with_device(device).verify(barrier_buf);
    const HcMixCnSm120Params cn_p{
        static_cast<const __nv_bfloat16*>(block_output.data_ptr()),
        static_cast<const __nv_bfloat16*>(residual.data_ptr()),
        static_cast<const float*>(prev_alpha.data_ptr()),
        static_cast<const __nv_bfloat16*>(norm_weight.data_ptr()),
        static_cast<const uint8_t*>(w_down.data_ptr()),
        static_cast<const float*>(down_scale.data_ptr()),
        static_cast<const uint8_t*>(w_up.data_ptr()),
        static_cast<const float*>(up_scale.data_ptr()),
        inject_w_ptr,
        static_cast<__nv_bfloat16*>(out_residual.data_ptr()),
        out_normed_ptr,
        static_cast<__half*>(t_buf.data_ptr()),
        alpha_out_ptr,
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        static_cast<uint32_t*>(barrier_buf.data_ptr()),
        static_cast<float>(eps),
        M,
    };
    const HcMixSm120Params mix_p{
        out_normed_ptr,
        static_cast<const uint8_t*>(w_down.data_ptr()),
        static_cast<const float*>(down_scale.data_ptr()),
        static_cast<const uint8_t*>(w_up.data_ptr()),
        static_cast<const float*>(up_scale.data_ptr()),
        inject_w_ptr,
        static_cast<__half*>(t_buf.data_ptr()),
        alpha_out_ptr,
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        nullptr,
        nullptr,
        M,
    };
    const auto dev = device.unwrap();
    if (fuse_inject) {
      switch (M) {
        case 1: launch_cn<1, true>(cn_p, mix_p, mode, dev); break;
        case 2: launch_cn<2, true>(cn_p, mix_p, mode, dev); break;
        case 3: launch_cn<3, true>(cn_p, mix_p, mode, dev); break;
        case 4: launch_cn<4, true>(cn_p, mix_p, mode, dev); break;
        case 5: launch_cn<5, true>(cn_p, mix_p, mode, dev); break;
        case 6: launch_cn<6, true>(cn_p, mix_p, mode, dev); break;
        case 7: launch_cn<7, true>(cn_p, mix_p, mode, dev); break;
        case 8: launch_cn<8, true>(cn_p, mix_p, mode, dev); break;
      }
    } else {
      switch (M) {
        case 1: launch_cn<1, false>(cn_p, mix_p, mode, dev); break;
        case 2: launch_cn<2, false>(cn_p, mix_p, mode, dev); break;
        case 3: launch_cn<3, false>(cn_p, mix_p, mode, dev); break;
        case 4: launch_cn<4, false>(cn_p, mix_p, mode, dev); break;
        case 5: launch_cn<5, false>(cn_p, mix_p, mode, dev); break;
        case 6: launch_cn<6, false>(cn_p, mix_p, mode, dev); break;
        case 7: launch_cn<7, false>(cn_p, mix_p, mode, dev); break;
        case 8: launch_cn<8, false>(cn_p, mix_p, mode, dev); break;
      }
    }
  }

  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w_down,
      const tvm::ffi::TensorView down_scale,
      const tvm::ffi::TensorView w_up,
      const tvm::ffi::TensorView up_scale,
      const tvm::ffi::TensorView t_buf,
      const tvm::ffi::TensorView partials_buf,
      const tvm::ffi::TensorView done_buf,
      const tvm::ffi::TensorView out,
      int64_t mode) {
    run_impl(
        x, w_down, down_scale, w_up, up_scale, nullptr,
        t_buf, nullptr, partials_buf, done_buf, out, mode, false);
  }

  static void run_with_inject(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w_down,
      const tvm::ffi::TensorView down_scale,
      const tvm::ffi::TensorView w_up,
      const tvm::ffi::TensorView up_scale,
      const tvm::ffi::TensorView inject_weight,
      const tvm::ffi::TensorView t_buf,
      const tvm::ffi::TensorView alpha_out,
      const tvm::ffi::TensorView partials_buf,
      const tvm::ffi::TensorView done_buf,
      const tvm::ffi::TensorView out,
      int64_t mode) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({4, 10240}).with_dtype<bf16_t>().with_device(device).verify(inject_weight);
    TensorMatcher({M_, 4}).with_dtype<fp32_t>().with_device(device).verify(alpha_out);
    run_impl(
        x, w_down, down_scale, w_up, up_scale,
        static_cast<const __nv_bfloat16*>(inject_weight.data_ptr()),
        t_buf,
        static_cast<float*>(alpha_out.data_ptr()),
        partials_buf,
        done_buf,
        out,
        mode,
        true);
  }

  static void run_cn(
      const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView prev_alpha,
      const tvm::ffi::TensorView norm_weight,
      double eps,
      const tvm::ffi::TensorView w_down,
      const tvm::ffi::TensorView down_scale,
      const tvm::ffi::TensorView w_up,
      const tvm::ffi::TensorView up_scale,
      const tvm::ffi::TensorView t_buf,
      const tvm::ffi::TensorView out_residual,
      const tvm::ffi::TensorView out_normed,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView barrier_buf,
      int64_t mode) {
    run_cn_impl(
        block_output, residual, prev_alpha, norm_weight, eps,
        w_down, down_scale, w_up, up_scale, nullptr,
        t_buf, nullptr, out_residual, out_normed, out, barrier_buf, mode, false);
  }

  static void run_cn_with_inject(
      const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView prev_alpha,
      const tvm::ffi::TensorView norm_weight,
      double eps,
      const tvm::ffi::TensorView w_down,
      const tvm::ffi::TensorView down_scale,
      const tvm::ffi::TensorView w_up,
      const tvm::ffi::TensorView up_scale,
      const tvm::ffi::TensorView inject_weight,
      const tvm::ffi::TensorView t_buf,
      const tvm::ffi::TensorView alpha_out,
      const tvm::ffi::TensorView out_residual,
      const tvm::ffi::TensorView out_normed,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView barrier_buf,
      int64_t mode) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({4, 10240}).with_dtype<bf16_t>().with_device(device).verify(inject_weight);
    TensorMatcher({M_, 4}).with_dtype<fp32_t>().with_device(device).verify(alpha_out);
    run_cn_impl(
        block_output, residual, prev_alpha, norm_weight, eps,
        w_down, down_scale, w_up, up_scale,
        static_cast<const __nv_bfloat16*>(inject_weight.data_ptr()),
        t_buf,
        static_cast<float*>(alpha_out.data_ptr()),
        out_residual, out_normed, out, barrier_buf, mode, true);
  }
};

}  // namespace sglang
