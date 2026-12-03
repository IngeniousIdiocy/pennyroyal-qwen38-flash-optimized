#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace sglang {

struct Mxfp8W8A16GemvParams {
  const __nv_bfloat16* __restrict__ x;     // [M, K]
  const uint8_t* __restrict__ w;           // [N, K] float8_e4m3fn
  const uint8_t* __restrict__ s;           // [N, K/32] uint8 UE8M0
  const __nv_bfloat16* __restrict__ bias;  // [N] or nullptr
  __nv_bfloat16* __restrict__ out;         // [M, N]
  uint32_t M;
  uint32_t N;
  uint32_t K;
};

struct Mxfp8GatedNormGemvParams {
  const __nv_bfloat16* __restrict__ x;       // [M, 6144] contiguous bf16
  const __nv_bfloat16* __restrict__ z;       // [M, 48, 128] bf16 (stride(-1) == 1)
  const void* __restrict__ norm_w;           // [128] bf16 or fp32
  const uint8_t* __restrict__ w;             // [N, 6144] float8_e4m3fn
  const uint8_t* __restrict__ s;             // [N, 192] uint8 UE8M0
  __nv_bfloat16* __restrict__ out;           // [M, N] bf16
  int64_t z_stride_m;                        // z.stride(0) in elements
  int64_t z_stride_h;                        // z.stride(1) in elements
  float eps;
  uint32_t M;
  uint32_t N;
};

SGL_DEVICE __half2 cvt_e4m3x2_to_f16x2(uint16_t raw) {
  uint32_t out_bits;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out_bits) : "h"(raw));
  return *reinterpret_cast<__half2*>(&out_bits);
}

SGL_DEVICE float ue8m0_to_fp32(uint8_t e) {
  uint32_t bits = static_cast<uint32_t>(e) << 23;
  return __uint_as_float(bits);
}

SGL_DEVICE void unpack_fp8x16(const uint4 w_vec, float2 wf[8]) {
  const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&w_vec);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    wf[i] = __half22float2(cvt_e4m3x2_to_f16x2(w16[i]));
  }
}

// Dual-accumulator dot of 16 BF16 activations with 16 unpacked FP8 weights
SGL_DEVICE float dot16_bf16_f2(const uint4 x_lo, const uint4 x_hi, const float2 w[8]) {
  const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&x_lo);
  const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&x_hi);
  float a0 = 0.0f;
  float a1 = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 xf = __bfloat1622float2(x0[i]);
    a0 = fmaf(xf.x, w[i].x, a0);
    a1 = fmaf(xf.y, w[i].y, a1);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 xf = __bfloat1622float2(x1[i]);
    a0 = fmaf(xf.x, w[i + 4].x, a0);
    a1 = fmaf(xf.y, w[i + 4].y, a1);
  }
  return a0 + a1;
}

SGL_DEVICE float dot4_bf16_f2(const uint2 x_raw, const float2 w[2]) {
  const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&x_raw);
  float2 xf0 = __bfloat1622float2(x0[0]);
  float2 xf1 = __bfloat1622float2(x0[1]);
  float a0 = fmaf(xf1.x, w[1].x, xf0.x * w[0].x);
  float a1 = fmaf(xf1.y, w[1].y, xf0.y * w[0].y);
  return a0 + a1;
}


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

// Warp-per-row kernel (modes 2/4/8) with first-chunk weight prefetch BEFORE PDLWaitPrimary
// Plain global loads on params.x so ptxas never hoists activations above ACQBULK.
template <int kM, int kWarpsPerCta, bool kHasBias, bool kUsePDL>
__global__ __launch_bounds__(kWarpsPerCta * 32) void mxfp8_w8a16_gemv_kernel(
    const Mxfp8W8A16GemvParams __grid_constant__ params) {
  using namespace device;
  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint32_t n = blockIdx.x * kWarpsPerCta + warp_id;
  if (n >= params.N) return;

  const uint32_t K = params.K;
  const uint32_t K_scales = K >> 5;
  const uint8_t* __restrict__ w_row = params.w + static_cast<int64_t>(n) * K;
  const uint8_t* __restrict__ s_row = params.s + static_cast<int64_t>(n) * K_scales;

  const uint32_t k_main = K & ~511u;
  const uint32_t lane_byte_off = lane << 4;
  const uint32_t lane_blk_off = lane >> 1;

  // Prefetch k=0 static weight + scale BEFORE PDLWaitPrimary (plain load pinned above ACQBULK),
  // then stream k >= 512 with L1::no_allocate + L2::evict_first (.nc) for max throughput!
  uint4 w_vec0{};
  float scale0 = 0.0f;
  float2 wf0[8];
  if (k_main > 0) {
    w_vec0 = *reinterpret_cast<const uint4*>(w_row + lane_byte_off);
    scale0 = ue8m0_to_fp32(s_row[lane_blk_off]);
    unpack_fp8x16(w_vec0, wf0);
  }

  PDLWaitPrimary<kUsePDL>();

  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    acc[m] = 0.0f;
  }

  if (k_main > 0) {
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + lane_byte_off;
      const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
      const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
      acc[m] = fmaf(dot16_bf16_f2(x_lo, x_hi, wf0), scale0, acc[m]);
    }
  }

  for (uint32_t k = 512; k < k_main; k += 512) {
    const uint4 w_vec = sm120_ld_stream_u4(w_row + k + lane_byte_off);
    const float scale = ue8m0_to_fp32(__ldg(s_row + (k >> 5) + lane_blk_off));
    float2 wf[8];
    unpack_fp8x16(w_vec, wf);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + lane_byte_off;
      const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
      const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
      acc[m] = fmaf(dot16_bf16_f2(x_lo, x_hi, wf), scale, acc[m]);
    }
  }

  for (uint32_t k = k_main; k < K; k += 128) {
    const uint32_t w4 = sm120_ld_stream_u32(w_row + k + (lane << 2));
    const float scale = ue8m0_to_fp32(__ldg(s_row + (k >> 5) + (lane >> 3)));
    float2 wf[2];
    wf[0] = __half22float2(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w4 & 0xFFFFu)));
    wf[1] = __half22float2(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w4 >> 16)));
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + (lane << 2);
      const uint2 x_raw = *reinterpret_cast<const uint2*>(x_ptr);
      acc[m] = fmaf(dot4_bf16_f2(x_raw, wf), scale, acc[m]);
    }
  }

#pragma unroll
  for (int m = 0; m < kM; ++m) {
    acc[m] = warp::reduce_sum(acc[m]);
  }

  if (lane == 0) {
    float b = 0.0f;
    if constexpr (kHasBias) {
      b = __bfloat162float(__ldg(params.bias + n));
    }
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      params.out[static_cast<int64_t>(m) * params.N + n] = __float2bfloat16(acc[m] + b);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// 1-row-per-CTA kernel (128 threads, mode 1) with pre-PDL k=0 prefetch and
// software-pipelined k+1 weight+scale prefetch across k_step=2048 iterations.
template <int kM, bool kHasBias, bool kUsePDL>
__global__ __launch_bounds__(128) void mxfp8_w8a16_gemv_1row_cta_kernel(
    const Mxfp8W8A16GemvParams __grid_constant__ params) {
  using namespace device;
  const uint32_t n = blockIdx.x;
  if (n >= params.N) return;
  const uint32_t tid = threadIdx.x;  // 0..127
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  const uint32_t K = params.K;
  const uint32_t K_scales = K >> 5;
  const uint8_t* __restrict__ w_row = params.w + static_cast<int64_t>(n) * K;
  const uint8_t* __restrict__ s_row = params.s + static_cast<int64_t>(n) * K_scales;

  const uint32_t k_step = 2048;
  const uint32_t k_main = (K / k_step) * k_step;
  const uint32_t t_byte_off = tid << 4;
  const uint32_t t_blk_off = tid >> 1;

  // Prefetch & unpack k=0 static weight+scale BEFORE waiting on primary activations
  float scale_cur = 0.0f;
  float2 wf_cur[8];
  if (k_main > 0) {
    const uint4 w_vec0 = sm120_ld_stream_u4(w_row + t_byte_off);
    scale_cur = ue8m0_to_fp32(__ldg(s_row + t_blk_off));
    unpack_fp8x16(w_vec0, wf_cur);
  }

  PDLWaitPrimary<kUsePDL>();

  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    acc[m] = 0.0f;
  }

  if (k_main > 0) {
    uint4 w_next{};
    uint8_t s_next = 0;
    for (uint32_t k = 0; k < k_main; k += k_step) {
      const uint32_t k_next = k + k_step;
      if (k_next < k_main) {
        w_next = sm120_ld_stream_u4(w_row + k_next + t_byte_off);
        s_next = __ldg(s_row + (k_next >> 5) + t_blk_off);
      }
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + t_byte_off;
        const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
        const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
        acc[m] = fmaf(dot16_bf16_f2(x_lo, x_hi, wf_cur), scale_cur, acc[m]);
      }
      if (k_next < k_main) {
        scale_cur = ue8m0_to_fp32(s_next);
        unpack_fp8x16(w_next, wf_cur);
      }
    }
  }

  const uint32_t k_rem512 = K & ~511u;
  for (uint32_t k = k_main; k < k_rem512; k += 512) {
    const uint32_t w4 = sm120_ld_stream_u32(w_row + k + (tid << 2));
    const float scale = ue8m0_to_fp32(__ldg(s_row + (k >> 5) + (tid >> 3)));
    float2 wf[2];
    wf[0] = __half22float2(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w4 & 0xFFFFu)));
    wf[1] = __half22float2(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w4 >> 16)));
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + (tid << 2);
      const uint2 x_raw = *reinterpret_cast<const uint2*>(x_ptr);
      acc[m] = fmaf(dot4_bf16_f2(x_raw, wf), scale, acc[m]);
    }
  }

  if (warp_id == 0) {
    for (uint32_t k = k_rem512; k < K; k += 128) {
      const uint32_t w4 = sm120_ld_stream_u32(w_row + k + (lane << 2));
      const float scale = ue8m0_to_fp32(__ldg(s_row + (k >> 5) + (lane >> 3)));
      float2 wf[2];
      wf[0] = __half22float2(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w4 & 0xFFFFu)));
      wf[1] = __half22float2(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w4 >> 16)));
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + (lane << 2);
        const uint2 x_raw = *reinterpret_cast<const uint2*>(x_ptr);
        acc[m] = fmaf(dot4_bf16_f2(x_raw, wf), scale, acc[m]);
      }
    }
  }

  __shared__ float smem[4][kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    float v = warp::reduce_sum(acc[m]);
    if (lane == 0) smem[warp_id][m] = v;
  }
  __syncthreads();

  if (tid < kM) {
    float total = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
    if constexpr (kHasBias) {
      total += __bfloat162float(__ldg(params.bias + n));
    }
    params.out[static_cast<int64_t>(tid) * params.N + n] = __float2bfloat16(total);
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Specialized zero-K-loop kernel for K == 2560 (mode 5):
// 160 threads (5 warps) * 16 bytes = 2560 bytes -> EXACTLY ONE K-STEP!
// Prefetches & unpacks ALL static weights+scales BEFORE PDLWaitPrimary.
template <int kM, bool kHasBias, bool kUsePDL>
__global__ __launch_bounds__(160) void mxfp8_w8a16_gemv_k2560_1row_kernel(
    const Mxfp8W8A16GemvParams __grid_constant__ params) {
  using namespace device;
  const uint32_t n = blockIdx.x;
  if (n >= params.N) return;
  const uint32_t tid = threadIdx.x;  // 0..159
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  constexpr uint32_t kK = 2560;
  constexpr uint32_t kKScales = kK >> 5;  // 80
  const uint32_t t_byte_off = tid << 4;
  const uint32_t t_blk_off = tid >> 1;

  const uint8_t* __restrict__ w_row = params.w + static_cast<int64_t>(n) * kK;
  const uint8_t* __restrict__ s_row = params.s + static_cast<int64_t>(n) * kKScales;

  // Plain loads (not __ldg) so ptxas honors the memory clobber and keeps prefetch ABOVE ACQBULK
  const uint4 w_vec = sm120_ld_stream_u4(w_row + t_byte_off);
  const float scale = ue8m0_to_fp32(s_row[t_blk_off]);
  float2 wf[8];
  unpack_fp8x16(w_vec, wf);

  PDLWaitPrimary<kUsePDL>();

  __shared__ float smem[5][kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * kK + t_byte_off;
    const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
    const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
    float v = dot16_bf16_f2(x_lo, x_hi, wf) * scale;
    v = warp::reduce_sum(v);
    if (lane == 0) smem[warp_id][m] = v;
  }
  __syncthreads();

  if (tid < kM) {
    float total = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid] + smem[4][tid];
    if constexpr (kHasBias) {
      total += __bfloat162float(__ldg(params.bias + n));
    }
    params.out[static_cast<int64_t>(tid) * params.N + n] = __float2bfloat16(total);
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Specialized zero-K-loop kernel for K == 6144 (mode 6):
// 384 threads (12 warps) * 16 bytes = 6144 bytes -> EXACTLY ONE K-STEP!
// Prefetches & unpacks ALL static weights+scales BEFORE PDLWaitPrimary.
template <int kM, bool kHasBias, bool kUsePDL>
__global__ __launch_bounds__(384) void mxfp8_w8a16_gemv_k6144_1row_kernel(
    const Mxfp8W8A16GemvParams __grid_constant__ params) {
  using namespace device;
  const uint32_t n = blockIdx.x;
  if (n >= params.N) return;
  const uint32_t tid = threadIdx.x;  // 0..383
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  constexpr uint32_t kK = 6144;
  constexpr uint32_t kKScales = kK >> 5;  // 192
  const uint32_t t_byte_off = tid << 4;
  const uint32_t t_blk_off = tid >> 1;

  const uint8_t* __restrict__ w_row = params.w + static_cast<int64_t>(n) * kK;
  const uint8_t* __restrict__ s_row = params.s + static_cast<int64_t>(n) * kKScales;

  // Plain loads (not __ldg) so ptxas honors the memory clobber and keeps prefetch ABOVE ACQBULK
  const uint4 w_vec = sm120_ld_stream_u4(w_row + t_byte_off);
  const float scale = ue8m0_to_fp32(s_row[t_blk_off]);
  float2 wf[8];
  unpack_fp8x16(w_vec, wf);

  PDLWaitPrimary<kUsePDL>();

  __shared__ float smem[12][kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * kK + t_byte_off;
    const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
    const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
    float v = dot16_bf16_f2(x_lo, x_hi, wf) * scale;
    v = warp::reduce_sum(v);
    if (lane == 0) smem[warp_id][m] = v;
  }
  __syncthreads();

  if (tid < kM) {
    float total = (smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid]) +
                  (smem[4][tid] + smem[5][tid] + smem[6][tid] + smem[7][tid]) +
                  (smem[8][tid] + smem[9][tid] + smem[10][tid] + smem[11][tid]);
    if constexpr (kHasBias) {
      total += __bfloat162float(__ldg(params.bias + n));
    }
    params.out[static_cast<int64_t>(tid) * params.N + n] = __float2bfloat16(total);
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Specialized zero-K-loop kernel for K == 4096 (mode 7):
// 256 threads (8 warps) * 16 bytes = 4096 bytes -> EXACTLY ONE K-STEP!
// Prefetches & unpacks ALL static weights+scales BEFORE PDLWaitPrimary.
template <int kM, bool kHasBias, bool kUsePDL>
__global__ __launch_bounds__(256) void mxfp8_w8a16_gemv_k4096_1row_kernel(
    const Mxfp8W8A16GemvParams __grid_constant__ params) {
  using namespace device;
  const uint32_t n = blockIdx.x;
  if (n >= params.N) return;
  const uint32_t tid = threadIdx.x;  // 0..255
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  constexpr uint32_t kK = 4096;
  constexpr uint32_t kKScales = kK >> 5;  // 128
  const uint32_t t_byte_off = tid << 4;
  const uint32_t t_blk_off = tid >> 1;

  const uint8_t* __restrict__ w_row = params.w + static_cast<int64_t>(n) * kK;
  const uint8_t* __restrict__ s_row = params.s + static_cast<int64_t>(n) * kKScales;

  // Plain loads (not __ldg) so ptxas honors the memory clobber and keeps prefetch ABOVE ACQBULK
  const uint4 w_vec = sm120_ld_stream_u4(w_row + t_byte_off);
  const float scale = ue8m0_to_fp32(s_row[t_blk_off]);
  float2 wf[8];
  unpack_fp8x16(w_vec, wf);

  PDLWaitPrimary<kUsePDL>();

  __shared__ float smem[8][kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * kK + t_byte_off;
    const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
    const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
    float v = dot16_bf16_f2(x_lo, x_hi, wf) * scale;
    v = warp::reduce_sum(v);
    if (lane == 0) smem[warp_id][m] = v;
  }
  __syncthreads();

  if (tid < kM) {
    float total = (smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid]) +
                  (smem[4][tid] + smem[5][tid] + smem[6][tid] + smem[7][tid]);
    if constexpr (kHasBias) {
      total += __bfloat162float(__ldg(params.bias + n));
    }
    params.out[static_cast<int64_t>(tid) * params.N + n] = __float2bfloat16(total);
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// Fused GDN RMSNormGated (head_dim=128, norm_before_gate=True, silu) +
// MXFP8 W8A16 GEMV (K == 6144 = 48 heads * 128 dims).
// grid = dim3(N), block = 384 (12 warps; 8 consecutive lanes per head -> 3
// warp shuffles for per-head RMSNorm with ZERO smem and ZERO extra barriers!).
// ============================================================================
template <int kM, bool kNormWIsFp32, bool kIsSigmoid, bool kUsePDL>
__global__ __launch_bounds__(384) void mxfp8_w8a16_gemv_gated_norm_k6144_kernel(
    const Mxfp8GatedNormGemvParams __grid_constant__ params) {
  using namespace device;
  const uint32_t n = blockIdx.x;
  if (n >= params.N) return;
  const uint32_t tid = threadIdx.x;   // 0..383
  const uint32_t warp_id = tid >> 5;  // 0..11
  const uint32_t lane = tid & 31;     // 0..31

  constexpr uint32_t kK = 6144;
  constexpr uint32_t kKScales = kK >> 5;  // 192
  const uint32_t head = tid >> 3;         // 0..47
  const uint32_t sub = tid & 7;           // 0..7 (8 consecutive lanes/head inside one warp)
  const uint32_t dim_off = sub << 4;      // 0, 16, ..., 112
  const uint32_t t_byte_off = tid << 4;   // head * 128 + dim_off
  const uint32_t t_blk_off = tid >> 1;    // 0..191

  const uint8_t* __restrict__ w_row = params.w + static_cast<int64_t>(n) * kK;
  const uint8_t* __restrict__ s_row = params.s + static_cast<int64_t>(n) * kKScales;

  // Prefetch static weight + scale + norm_w BEFORE PDLWaitPrimary using plain global loads
  // so ptxas honors the memory clobber and keeps all static prefetches strictly ABOVE ACQBULK.
  const uint4 w_vec = sm120_ld_stream_u4(w_row + t_byte_off);
  const float scale = ue8m0_to_fp32(s_row[t_blk_off]);

  // Pre-multiply static norm_w into unpacked FP8 weights wf[8] BEFORE ACQBULK!
  // Since (x_i * rstd * nw_i * silu(z_i)) * w_i * scale == (x_i * silu(z_i)) * (nw_i * w_i) * (rstd * scale),
  // folding nw_i into wf[i] saves 16 regs AND 16 FP32 muls per token!
  float2 wf[8];
  if constexpr (kNormWIsFp32) {
    const float* __restrict__ nw_ptr = static_cast<const float*>(params.norm_w) + dim_off;
    const float4 nw0 = *reinterpret_cast<const float4*>(nw_ptr);
    const float4 nw1 = *reinterpret_cast<const float4*>(nw_ptr + 4);
    const float4 nw2 = *reinterpret_cast<const float4*>(nw_ptr + 8);
    const float4 nw3 = *reinterpret_cast<const float4*>(nw_ptr + 12);
    unpack_fp8x16(w_vec, wf);
    wf[0].x *= nw0.x; wf[0].y *= nw0.y;
    wf[1].x *= nw0.z; wf[1].y *= nw0.w;
    wf[2].x *= nw1.x; wf[2].y *= nw1.y;
    wf[3].x *= nw1.z; wf[3].y *= nw1.w;
    wf[4].x *= nw2.x; wf[4].y *= nw2.y;
    wf[5].x *= nw2.z; wf[5].y *= nw2.w;
    wf[6].x *= nw3.x; wf[6].y *= nw3.y;
    wf[7].x *= nw3.z; wf[7].y *= nw3.w;
  } else {
    const __nv_bfloat16* __restrict__ nw_ptr = static_cast<const __nv_bfloat16*>(params.norm_w) + dim_off;
    const uint4 nw_lo = *reinterpret_cast<const uint4*>(nw_ptr);
    const uint4 nw_hi = *reinterpret_cast<const uint4*>(nw_ptr + 8);
    const __nv_bfloat162* nw0 = reinterpret_cast<const __nv_bfloat162*>(&nw_lo);
    const __nv_bfloat162* nw1 = reinterpret_cast<const __nv_bfloat162*>(&nw_hi);
    unpack_fp8x16(w_vec, wf);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 n0 = __bfloat1622float2(nw0[i]);
      float2 n1 = __bfloat1622float2(nw1[i]);
      wf[i].x *= n0.x;     wf[i].y *= n0.y;
      wf[i + 4].x *= n1.x; wf[i + 4].y *= n1.y;
    }
  }

  PDLWaitPrimary<kUsePDL>();

  __shared__ float smem[12][kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    // Plain global loads (NOT __ldg) on primary-dependent x and z so ptxas never hoists above ACQBULK
    const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * kK + t_byte_off;
    const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
    const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);

    const __nv_bfloat16* z_ptr =
        params.z + static_cast<int64_t>(m) * params.z_stride_m +
        static_cast<int64_t>(head) * params.z_stride_h + dim_off;
    const uint4 z_lo = *reinterpret_cast<const uint4*>(z_ptr);
    const uint4 z_hi = *reinterpret_cast<const uint4*>(z_ptr + 8);

    const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&x_lo);
    const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&x_hi);
    const __nv_bfloat162* z0 = reinterpret_cast<const __nv_bfloat162*>(&z_lo);
    const __nv_bfloat162* z1 = reinterpret_cast<const __nv_bfloat162*>(&z_hi);

    float sq = 0.0f;
    float a0 = 0.0f;
    float a1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 xf = __bfloat1622float2(x0[i]);
      float2 zf = __bfloat1622float2(z0[i]);
      sq = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, sq));
      float sx = kIsSigmoid ? (1.0f / (1.0f + __expf(-zf.x))) : (zf.x / (1.0f + __expf(-zf.x)));
      float sy = kIsSigmoid ? (1.0f / (1.0f + __expf(-zf.y))) : (zf.y / (1.0f + __expf(-zf.y)));
      a0 = fmaf(xf.x * sx, wf[i].x, a0);
      a1 = fmaf(xf.y * sy, wf[i].y, a1);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 xf = __bfloat1622float2(x1[i]);
      float2 zf = __bfloat1622float2(z1[i]);
      sq = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, sq));
      float sx = kIsSigmoid ? (1.0f / (1.0f + __expf(-zf.x))) : (zf.x / (1.0f + __expf(-zf.x)));
      float sy = kIsSigmoid ? (1.0f / (1.0f + __expf(-zf.y))) : (zf.y / (1.0f + __expf(-zf.y)));
      a0 = fmaf(xf.x * sx, wf[i + 4].x, a0);
      a1 = fmaf(xf.y * sy, wf[i + 4].y, a1);
    }

    // Reduce sq across the 8 consecutive lanes of this head (ZERO smem, ZERO extra barriers)
    sq += __shfl_xor_sync(0xffffffffu, sq, 4);
    sq += __shfl_xor_sync(0xffffffffu, sq, 2);
    sq += __shfl_xor_sync(0xffffffffu, sq, 1);
    const float rstd = rsqrtf(sq * (1.0f / 128.0f) + params.eps);

    float v = (a0 + a1) * (rstd * scale);
    v = warp::reduce_sum(v);
    if (lane == 0) smem[warp_id][m] = v;
  }
  __syncthreads();

  if (tid < kM) {
    float total = (smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid]) +
                  (smem[4][tid] + smem[5][tid] + smem[6][tid] + smem[7][tid]) +
                  (smem[8][tid] + smem[9][tid] + smem[10][tid] + smem[11][tid]);
    params.out[static_cast<int64_t>(tid) * params.N + n] = __float2bfloat16(total);
  }

  PDLTriggerSecondary<kUsePDL>();
}


struct Mxfp8SigmoidMulK6144Params {
  const __nv_bfloat16* __restrict__ x;     // [M, 6144] contiguous
  const __nv_bfloat16* __restrict__ gate;  // [M, H, D] with gate_stride_d == 1, H*D == 6144, D%16 == 0
  const uint8_t* __restrict__ w;           // [N, 6144] fp8_e4m3
  const uint8_t* __restrict__ s;           // [N, 192] ue8m0
  __nv_bfloat16* __restrict__ out;         // [M, N] bf16
  uint32_t M;
  uint32_t N;
  uint32_t gate_head_dim;
  int64_t gate_stride_m;
  int64_t gate_stride_h;
};

template <int kM, bool kUsePDL>
__global__ __launch_bounds__(384) void mxfp8_w8a16_gemv_sigmoid_mul_k6144_kernel(
    const Mxfp8SigmoidMulK6144Params __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t kK = 6144;
  constexpr uint32_t kNumBlocks = kK >> 5;  // 192
  const uint32_t n = blockIdx.x;
  const uint32_t tid = threadIdx.x;  // 0..383
  const uint32_t warp_id = tid >> 5; // 0..11
  const uint32_t lane = tid & 31;
  const uint32_t t_byte_off = tid << 4;  // 0, 16, ..., 6128
  const uint32_t blk_id = tid >> 1;      // 0..191

  const uint8_t* __restrict__ w_row = params.w + static_cast<int64_t>(n) * kK;
  const uint8_t* __restrict__ s_row = params.s + static_cast<int64_t>(n) * kNumBlocks;
  const uint4 w_vec = sm120_ld_stream_u4(w_row + t_byte_off);
  const float scale = ue8m0_to_fp32(s_row[blk_id]);

  float2 wf[8];
  unpack_fp8x16(w_vec, wf);

  const uint32_t head = t_byte_off / params.gate_head_dim;
  const uint32_t dim_off = t_byte_off - head * params.gate_head_dim;

  PDLWaitPrimary<kUsePDL>();

  __shared__ float smem[12][kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * kK + t_byte_off;
    const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
    const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);

    const __nv_bfloat16* g_ptr =
        params.gate + static_cast<int64_t>(m) * params.gate_stride_m +
        static_cast<int64_t>(head) * params.gate_stride_h + dim_off;
    const uint4 g_lo = *reinterpret_cast<const uint4*>(g_ptr);
    const uint4 g_hi = *reinterpret_cast<const uint4*>(g_ptr + 8);

    const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&x_lo);
    const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&x_hi);
    const __nv_bfloat162* g0 = reinterpret_cast<const __nv_bfloat162*>(&g_lo);
    const __nv_bfloat162* g1 = reinterpret_cast<const __nv_bfloat162*>(&g_hi);

    float a0 = 0.0f;
    float a1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 xf = __bfloat1622float2(x0[i]);
      float2 gf = __bfloat1622float2(g0[i]);
      float sx = 1.0f / (1.0f + __expf(-gf.x));
      float sy = 1.0f / (1.0f + __expf(-gf.y));
      a0 = fmaf(xf.x * sx, wf[i].x, a0);
      a1 = fmaf(xf.y * sy, wf[i].y, a1);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 xf = __bfloat1622float2(x1[i]);
      float2 gf = __bfloat1622float2(g1[i]);
      float sx = 1.0f / (1.0f + __expf(-gf.x));
      float sy = 1.0f / (1.0f + __expf(-gf.y));
      a0 = fmaf(xf.x * sx, wf[i + 4].x, a0);
      a1 = fmaf(xf.y * sy, wf[i + 4].y, a1);
    }
    float v = (a0 + a1) * scale;
    v = warp::reduce_sum(v);
    if (lane == 0) smem[warp_id][m] = v;
  }
  __syncthreads();

  if (tid < kM) {
    float total = (smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid]) +
                  (smem[4][tid] + smem[5][tid] + smem[6][tid] + smem[7][tid]) +
                  (smem[8][tid] + smem[9][tid] + smem[10][tid] + smem[11][tid]);
    params.out[static_cast<int64_t>(tid) * params.N + n] = __float2bfloat16(total);
  }

  PDLTriggerSecondary<kUsePDL>();
}


struct Mxfp8WithBf16AuxParams {
  const __nv_bfloat16* __restrict__ x;        // [M, K] bf16
  const uint8_t* __restrict__ w_fp8;          // [N_fp8, K] float8_e4m3fn
  const uint8_t* __restrict__ s_fp8;          // [N_fp8, K/32] uint8 UE8M0
  __nv_bfloat16* __restrict__ out_fp8;        // [M, N_fp8] bf16
  const __nv_bfloat16* __restrict__ w_bf16;   // [N_bf16, K] bf16
  __nv_bfloat16* __restrict__ out_bf16;       // [M, N_bf16] bf16 (when out_b == nullptr)
  __nv_bfloat16* __restrict__ out_b;          // optional split [M, N_bf16/2] bf16
  __nv_bfloat16* __restrict__ out_a;          // optional split [M, N_bf16/2] bf16
  uint32_t M;
  uint32_t N_fp8;
  uint32_t N_bf16;
  uint32_t K;
  uint32_t bf16_ctas;
};

SGL_DEVICE float bf16_dot8_aux(const uint4 x_vec, const uint4 w_vec) {
  const __nv_bfloat162* xv = reinterpret_cast<const __nv_bfloat162*>(&x_vec);
  const __nv_bfloat162* wv = reinterpret_cast<const __nv_bfloat162*>(&w_vec);
  float a0 = 0.0f;
  float a1 = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 xf = __bfloat1622float2(xv[i]);
    const float2 wf = __bfloat1622float2(wv[i]);
    a0 = fmaf(xf.x, wf.x, a0);
    a1 = fmaf(xf.y, wf.y, a1);
  }
  return a0 + a1;
}

// Co-launched MXFP8 GEMV (N_fp8 rows, 8 warps/CTA) + BF16 Aux GEMV (N_bf16 rows, 8 warps/CTA).
// Eliminates GDN alt_stream fork+join across all 36 layers and keeps unbroken PDL chain!
template <int kM, bool kUsePDL>
__global__ __launch_bounds__(256) void mxfp8_w8a16_gemv_with_bf16_aux_kernel(
    const Mxfp8WithBf16AuxParams __grid_constant__ params) {
  using namespace device;
  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint32_t bid = blockIdx.x;
  const uint32_t K = params.K;

  if (bid >= params.bf16_ctas) {
    const uint32_t n = (bid - params.bf16_ctas) * 8 + warp_id;
    if (n >= params.N_fp8) {
      PDLTriggerSecondary<kUsePDL>();
      return;
    }
    const uint32_t K_scales = K >> 5;
    const uint8_t* __restrict__ w_row = params.w_fp8 + static_cast<int64_t>(n) * K;
    const uint8_t* __restrict__ s_row = params.s_fp8 + static_cast<int64_t>(n) * K_scales;

    const uint32_t k_main = K & ~511u;
    const uint32_t lane_byte_off = lane << 4;
    const uint32_t lane_blk_off = lane >> 1;

    uint4 w_vec0{};
    float scale0 = 0.0f;
    float2 wf0[8];
    if (k_main > 0) {
      w_vec0 = *reinterpret_cast<const uint4*>(w_row + lane_byte_off);
      scale0 = ue8m0_to_fp32(s_row[lane_blk_off]);
      unpack_fp8x16(w_vec0, wf0);
    }

    PDLWaitPrimary<kUsePDL>();

    float acc[kM];
#pragma unroll
    for (int m = 0; m < kM; ++m) acc[m] = 0.0f;

    if (k_main > 0) {
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + lane_byte_off;
        const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
        const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
        acc[m] = fmaf(dot16_bf16_f2(x_lo, x_hi, wf0), scale0, acc[m]);
      }
    }

    for (uint32_t k = 512; k < k_main; k += 512) {
      const uint4 w_vec = sm120_ld_stream_u4(w_row + k + lane_byte_off);
      const float scale = ue8m0_to_fp32(__ldg(s_row + (k >> 5) + lane_blk_off));
      float2 wf[8];
      unpack_fp8x16(w_vec, wf);
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + lane_byte_off;
        const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
        const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
        acc[m] = fmaf(dot16_bf16_f2(x_lo, x_hi, wf), scale, acc[m]);
      }
    }

    for (uint32_t k = k_main; k < K; k += 128) {
      const uint32_t w4 = sm120_ld_stream_u32(w_row + k + (lane << 2));
      const float scale = ue8m0_to_fp32(__ldg(s_row + (k >> 5) + (lane >> 3)));
      float2 wf[2];
      wf[0] = __half22float2(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w4 & 0xFFFFu)));
      wf[1] = __half22float2(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w4 >> 16)));
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + (lane << 2);
        const uint2 x_raw = *reinterpret_cast<const uint2*>(x_ptr);
        acc[m] = fmaf(dot4_bf16_f2(x_raw, wf), scale, acc[m]);
      }
    }

#pragma unroll
    for (int m = 0; m < kM; ++m) {
      acc[m] = warp::reduce_sum(acc[m]);
    }
    if (lane == 0) {
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        params.out_fp8[static_cast<int64_t>(m) * params.N_fp8 + n] = __float2bfloat16(acc[m]);
      }
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  // BF16 aux rows: 1 warp per row, 8 bf16/lane = 256 elems/iter (K % 256 == 0)
  const uint32_t ba_n = bid * 8 + warp_id;
  if (ba_n >= params.N_bf16) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }
  const __nv_bfloat16* __restrict__ w_row = params.w_bf16 + static_cast<int64_t>(ba_n) * K;
  const uint32_t lane_elem_off = lane << 3;  // 8 bf16 per lane

  const uint4 wv0 = *reinterpret_cast<const uint4*>(w_row + lane_elem_off);

  PDLWaitPrimary<kUsePDL>();

  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const uint4 xv = *reinterpret_cast<const uint4*>(
        params.x + static_cast<int64_t>(m) * K + lane_elem_off);
    acc[m] = bf16_dot8_aux(xv, wv0);
  }

  for (uint32_t k = 256; k < K; k += 256) {
    const uint4 wv = sm120_ld_stream_u4(w_row + k + lane_elem_off);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const uint4 xv = *reinterpret_cast<const uint4*>(
          params.x + static_cast<int64_t>(m) * K + k + lane_elem_off);
      acc[m] += bf16_dot8_aux(xv, wv);
    }
  }

#pragma unroll
  for (int m = 0; m < kM; ++m) {
    acc[m] = warp::reduce_sum(acc[m]);
  }
  if (lane == 0) {
    const uint32_t half_n = params.N_bf16 >> 1;
    const bool use_split = (params.out_b != nullptr);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const __nv_bfloat16 val = __float2bfloat16(acc[m]);
      if (use_split) {
        if (ba_n < half_n) {
          params.out_b[static_cast<int64_t>(m) * half_n + ba_n] = val;
        } else {
          params.out_a[static_cast<int64_t>(m) * half_n + (ba_n - half_n)] = val;
        }
      } else {
        params.out_bf16[static_cast<int64_t>(m) * params.N_bf16 + ba_n] = val;
      }
    }
  }
  PDLTriggerSecondary<kUsePDL>();
}

struct GdnGatedRmsNormD128Params {
  const __nv_bfloat16* __restrict__ x;       // [M*H, 128] contiguous bf16
  const __nv_bfloat16* __restrict__ z;       // [M, H, 128] bf16 (stride_d == 1)
  const void* __restrict__ norm_w;           // [128] bf16 or fp32
  __nv_bfloat16* __restrict__ out;           // [M*H, 128] contiguous bf16
  int64_t z_stride_m;
  int64_t z_stride_h;
  float eps;
  uint32_t M;
  uint32_t H;
};

// Standalone SM120 PDL GDN gated RMSNorm (D == 128, norm_before_gate=True).
// 8 warps/CTA (256 threads, 24 CTAs for M=4, H=48), 1 warp per (m, h) row,
// ZERO SMEM, ZERO __syncthreads(), ZERO Rstd store.
// Fires PDLTriggerSecondary right after PDLWaitPrimary so o_proj starts
// prefetching its k=0 weights while x/z load + warp-reduce + store complete.
template <bool kNormWIsFp32, bool kIsSigmoid, bool kUsePDL>
__global__ __launch_bounds__(256)
void gdn_gated_rmsnorm_d128_kernel(const GdnGatedRmsNormD128Params __grid_constant__ params) {
  using namespace device;
  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint32_t global_row = (blockIdx.x << 3) + warp_id;
  const uint32_t total_rows = params.M * params.H;
  if (global_row >= total_rows) return;

  const uint32_t m = global_row / params.H;
  const uint32_t h = global_row - m * params.H;
  const uint32_t d_off = lane << 2;  // 0, 4, ..., 124

  // Static norm_w can safely load before PDLWaitPrimary
  float w0, w1, w2, w3;
  if constexpr (kNormWIsFp32) {
    const float4 wf = *reinterpret_cast<const float4*>(
        static_cast<const float*>(params.norm_w) + d_off);
    w0 = wf.x; w1 = wf.y; w2 = wf.z; w3 = wf.w;
  } else {
    const uint2 wb = *reinterpret_cast<const uint2*>(
        static_cast<const __nv_bfloat16*>(params.norm_w) + d_off);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wb);
    float2 f0 = __bfloat1622float2(wp[0]);
    float2 f1 = __bfloat1622float2(wp[1]);
    w0 = f0.x; w1 = f0.y; w2 = f1.x; w3 = f1.y;
  }

  PDLWaitPrimary<kUsePDL>();
  PDLTriggerSecondary<kUsePDL>();

  const int64_t row_off = static_cast<int64_t>(global_row) * 128 + d_off;
  const uint2 xb = *reinterpret_cast<const uint2*>(params.x + row_off);
  const __nv_bfloat16* z_ptr =
      params.z + static_cast<int64_t>(m) * params.z_stride_m +
      static_cast<int64_t>(h) * params.z_stride_h + d_off;
  const uint2 zb = *reinterpret_cast<const uint2*>(z_ptr);

  const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xb);
  const __nv_bfloat162* zp = reinterpret_cast<const __nv_bfloat162*>(&zb);
  float2 x0 = __bfloat1622float2(xp[0]);
  float2 x1 = __bfloat1622float2(xp[1]);
  float2 z0 = __bfloat1622float2(zp[0]);
  float2 z1 = __bfloat1622float2(zp[1]);

  float sq = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
  sq = warp::reduce_sum(sq);
  const float rstd = rsqrtf(sq * (1.0f / 128.0f) + params.eps);

  float g0, g1, g2, g3;
  if constexpr (kIsSigmoid) {
    g0 = w0 / (1.0f + __expf(-z0.x));
    g1 = w1 / (1.0f + __expf(-z0.y));
    g2 = w2 / (1.0f + __expf(-z1.x));
    g3 = w3 / (1.0f + __expf(-z1.y));
  } else {
    g0 = w0 * z0.x / (1.0f + __expf(-z0.x));
    g1 = w1 * z0.y / (1.0f + __expf(-z0.y));
    g2 = w2 * z1.x / (1.0f + __expf(-z1.x));
    g3 = w3 * z1.y / (1.0f + __expf(-z1.y));
  }

  __nv_bfloat162 o0 = __float22bfloat162_rn(make_float2(x0.x * rstd * g0, x0.y * rstd * g1));
  __nv_bfloat162 o1 = __float22bfloat162_rn(make_float2(x1.x * rstd * g2, x1.y * rstd * g3));
  uint2 ob;
  reinterpret_cast<__nv_bfloat162*>(&ob)[0] = o0;
  reinterpret_cast<__nv_bfloat162*>(&ob)[1] = o1;
  *reinterpret_cast<uint2*>(params.out + row_off) = ob;
}

template <bool kUsePDL>
struct Mxfp8W8A16GemvKernel {
  template <int kM, bool kHasBias>
  static void dispatch_m(const Mxfp8W8A16GemvParams& params, int64_t mode, DLDevice dev) {
    using namespace host;
    const uint32_t N = params.N;
    if (mode == 6 && params.K == 6144) {
      LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(
          mxfp8_w8a16_gemv_k6144_1row_kernel<kM, kHasBias, kUsePDL>, params);
    } else if (mode == 7 && params.K == 4096) {
      LaunchKernel(dim3(N), 256, dev).enable_pdl(kUsePDL)(
          mxfp8_w8a16_gemv_k4096_1row_kernel<kM, kHasBias, kUsePDL>, params);
    } else if (mode == 5 && params.K == 2560) {
      LaunchKernel(dim3(N), 160, dev).enable_pdl(kUsePDL)(
          mxfp8_w8a16_gemv_k2560_1row_kernel<kM, kHasBias, kUsePDL>, params);
    } else if (mode == 1) {
      LaunchKernel(dim3(N), 128, dev).enable_pdl(kUsePDL)(
          mxfp8_w8a16_gemv_1row_cta_kernel<kM, kHasBias, kUsePDL>, params);
    } else if (mode == 2) {
      LaunchKernel(dim3((N + 1) / 2), 64, dev).enable_pdl(kUsePDL)(
          mxfp8_w8a16_gemv_kernel<kM, 2, kHasBias, kUsePDL>, params);
    } else if (mode == 4) {
      LaunchKernel(dim3((N + 3) / 4), 128, dev).enable_pdl(kUsePDL)(
          mxfp8_w8a16_gemv_kernel<kM, 4, kHasBias, kUsePDL>, params);
    } else {
      LaunchKernel(dim3((N + 7) / 8), 256, dev).enable_pdl(kUsePDL)(
          mxfp8_w8a16_gemv_kernel<kM, 8, kHasBias, kUsePDL>, params);
    }
  }

  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView s,
      const tvm::ffi::TensorView out,
      int64_t mode) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto N_ = SymbolicSize{"N"};
    auto K_ = SymbolicSize{"K"};
    auto Ks_ = SymbolicSize{"Ks"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, K_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({N_, K_}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w);
    TensorMatcher({N_, Ks_}).with_dtype<uint8_t>().with_device(device).verify(s);
    TensorMatcher({M_, N_}).with_dtype<bf16_t>().with_device(device).verify(out);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t N = static_cast<uint32_t>(N_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());
    RuntimeCheck(K % 128 == 0, "K must be multiple of 128");
    RuntimeCheck(Ks_.unwrap() == K / 32, "scale cols must equal K/32");
    RuntimeCheck(M >= 1 && M <= 8, "M must be in 1..8");

    if (mode == 0) {
      if (K == 6144) {
        mode = (M == 1) ? 6 : 1;
      } else if (K == 4096) {
        mode = (M == 1) ? 7 : 1;
      } else if (K == 2560) {
        if (N >= 12288) {
          mode = 8;
        } else if (N >= 2560) {
          mode = (M == 1) ? ((N == 2560) ? 8 : 5) : 4;
        } else {
          mode = 5;
        }
      } else if (K < 2048 && (N % 8 == 0)) {
        mode = 8;
      } else {
        mode = 1;
      }
    }

    const Mxfp8W8A16GemvParams params{
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .w = static_cast<const uint8_t*>(w.data_ptr()),
        .s = static_cast<const uint8_t*>(s.data_ptr()),
        .bias = nullptr,
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .M = M,
        .N = N,
        .K = K,
    };

    const auto dev = device.unwrap();
    switch (M) {
      case 1: dispatch_m<1, false>(params, mode, dev); break;
      case 2: dispatch_m<2, false>(params, mode, dev); break;
      case 3: dispatch_m<3, false>(params, mode, dev); break;
      case 4: dispatch_m<4, false>(params, mode, dev); break;
      case 5: dispatch_m<5, false>(params, mode, dev); break;
      case 6: dispatch_m<6, false>(params, mode, dev); break;
      case 7: dispatch_m<7, false>(params, mode, dev); break;
      case 8: dispatch_m<8, false>(params, mode, dev); break;
    }
  }

  template <bool kNormWIsFp32, bool kIsSigmoid>
  static void dispatch_gated_norm_m(const Mxfp8GatedNormGemvParams& params, DLDevice dev) {
    using namespace host;
    const uint32_t N = params.N;
    switch (params.M) {
      case 1:
        LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(
            mxfp8_w8a16_gemv_gated_norm_k6144_kernel<1, kNormWIsFp32, kIsSigmoid, kUsePDL>, params);
        break;
      case 2:
        LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(
            mxfp8_w8a16_gemv_gated_norm_k6144_kernel<2, kNormWIsFp32, kIsSigmoid, kUsePDL>, params);
        break;
      case 3:
        LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(
            mxfp8_w8a16_gemv_gated_norm_k6144_kernel<3, kNormWIsFp32, kIsSigmoid, kUsePDL>, params);
        break;
      case 4:
        LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(
            mxfp8_w8a16_gemv_gated_norm_k6144_kernel<4, kNormWIsFp32, kIsSigmoid, kUsePDL>, params);
        break;
      case 5:
        LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(
            mxfp8_w8a16_gemv_gated_norm_k6144_kernel<5, kNormWIsFp32, kIsSigmoid, kUsePDL>, params);
        break;
      case 6:
        LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(
            mxfp8_w8a16_gemv_gated_norm_k6144_kernel<6, kNormWIsFp32, kIsSigmoid, kUsePDL>, params);
        break;
      case 7:
        LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(
            mxfp8_w8a16_gemv_gated_norm_k6144_kernel<7, kNormWIsFp32, kIsSigmoid, kUsePDL>, params);
        break;
      case 8:
        LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(
            mxfp8_w8a16_gemv_gated_norm_k6144_kernel<8, kNormWIsFp32, kIsSigmoid, kUsePDL>, params);
        break;
    }
  }

  static void run_gated_norm_k6144(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView z,
      const tvm::ffi::TensorView norm_w,
      double eps,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView s,
      const tvm::ffi::TensorView out,
      bool is_sigmoid) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto N_ = SymbolicSize{"N"};
    auto nw_dtype = SymbolicDType{};
    nw_dtype.set_options<bf16_t, fp32_t>();
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, 6144}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({128}).with_dtype(nw_dtype).with_device(device).verify(norm_w);
    TensorMatcher({N_, 6144}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w);
    TensorMatcher({N_, 192}).with_dtype<uint8_t>().with_device(device).verify(s);
    TensorMatcher({M_, N_}).with_dtype<bf16_t>().with_device(device).verify(out);

    // z may be non-contiguous 3D [M, 48, 128] with stride(-1) == 1
    RuntimeCheck(z.ndim() == 3, "z must be 3D [M, 48, 128]");
    RuntimeCheck(is_type<bf16_t>(z.dtype()), "z must be bf16");
    RuntimeCheck(z.device().device_type == kDLCUDA && z.device().device_id == device.unwrap().device_id,
                 "z must be on same CUDA device");
    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t N = static_cast<uint32_t>(N_.unwrap());
    RuntimeCheck(M >= 1 && M <= 8, "M must be in 1..8");
    RuntimeCheck(z.size(0) == M && z.size(1) == 48 && z.size(2) == 128, "z shape must be [M, 48, 128]");
    RuntimeCheck(z.stride(2) == 1, "z must be contiguous along head_dim");
    RuntimeCheck((z.stride(0) % 8 == 0) && (z.stride(1) % 8 == 0), "z strides must be 16B aligned");

    const Mxfp8GatedNormGemvParams params{
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .z = static_cast<const __nv_bfloat16*>(z.data_ptr()),
        .norm_w = norm_w.data_ptr(),
        .w = static_cast<const uint8_t*>(w.data_ptr()),
        .s = static_cast<const uint8_t*>(s.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .z_stride_m = z.stride(0),
        .z_stride_h = z.stride(1),
        .eps = static_cast<float>(eps),
        .M = M,
        .N = N,
    };

    const auto dev = device.unwrap();
    if (is_type<fp32_t>(nw_dtype.unwrap())) {
      if (is_sigmoid) {
        dispatch_gated_norm_m<true, true>(params, dev);
      } else {
        dispatch_gated_norm_m<true, false>(params, dev);
      }
    } else {
      if (is_sigmoid) {
        dispatch_gated_norm_m<false, true>(params, dev);
      } else {
        dispatch_gated_norm_m<false, false>(params, dev);
      }
    }
  }

  static void run_sigmoid_mul_k6144(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView gate,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView s,
      const tvm::ffi::TensorView out,
      int64_t gate_head_dim,
      int64_t gate_stride_m,
      int64_t gate_stride_h) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto N_ = SymbolicSize{"N"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M_, 6144}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({N_, 6144}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w);
    TensorMatcher({N_, 192}).with_dtype<uint8_t>().with_device(device).verify(s);
    TensorMatcher({M_, N_}).with_dtype<bf16_t>().with_device(device).verify(out);
    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t N = static_cast<uint32_t>(N_.unwrap());
    RuntimeCheck(M >= 1 && M <= 4, "M must be in 1..4");
    RuntimeCheck(gate_head_dim > 0 && (6144 % gate_head_dim) == 0 && (gate_head_dim % 16) == 0,
                 "gate_head_dim must divide 6144 and be multiple of 16");
    const Mxfp8SigmoidMulK6144Params params{
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const __nv_bfloat16*>(gate.data_ptr()),
        static_cast<const uint8_t*>(w.data_ptr()),
        static_cast<const uint8_t*>(s.data_ptr()),
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        M,
        N,
        static_cast<uint32_t>(gate_head_dim),
        gate_stride_m,
        gate_stride_h,
    };
    const auto dev = device.unwrap();
    switch (M) {
      case 1: LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(mxfp8_w8a16_gemv_sigmoid_mul_k6144_kernel<1, kUsePDL>, params); break;
      case 2: LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(mxfp8_w8a16_gemv_sigmoid_mul_k6144_kernel<2, kUsePDL>, params); break;
      case 3: LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(mxfp8_w8a16_gemv_sigmoid_mul_k6144_kernel<3, kUsePDL>, params); break;
      case 4: LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(mxfp8_w8a16_gemv_sigmoid_mul_k6144_kernel<4, kUsePDL>, params); break;
    }
  }

  static void run_with_bf16_aux(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w_fp8,
      const tvm::ffi::TensorView s_fp8,
      const tvm::ffi::TensorView out_fp8,
      const tvm::ffi::TensorView w_bf16,
      const tvm::ffi::TensorView out_bf16) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto Nf_ = SymbolicSize{"N_fp8"};
    auto Nb_ = SymbolicSize{"N_bf16"};
    auto K_ = SymbolicSize{"K"};
    auto Ks_ = SymbolicSize{"Ks"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, K_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({Nf_, K_}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w_fp8);
    TensorMatcher({Nf_, Ks_}).with_dtype<uint8_t>().with_device(device).verify(s_fp8);
    TensorMatcher({M_, Nf_}).with_dtype<bf16_t>().with_device(device).verify(out_fp8);
    TensorMatcher({Nb_, K_}).with_dtype<bf16_t>().with_device(device).verify(w_bf16);
    TensorMatcher({M_, Nb_}).with_dtype<bf16_t>().with_device(device).verify(out_bf16);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t N_fp8 = static_cast<uint32_t>(Nf_.unwrap());
    const uint32_t N_bf16 = static_cast<uint32_t>(Nb_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());
    RuntimeCheck(M >= 1 && M <= 4, "M must be in 1..4");
    RuntimeCheck(K % 256 == 0, "K must be multiple of 256");
    RuntimeCheck(Ks_.unwrap() == K / 32, "scale cols must equal K/32");

    const uint32_t fp8_ctas = (N_fp8 + 7u) / 8u;
    const uint32_t bf16_ctas = (N_bf16 + 7u) / 8u;
    const uint32_t total_ctas = fp8_ctas + bf16_ctas;
    const Mxfp8WithBf16AuxParams params{
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .w_fp8 = static_cast<const uint8_t*>(w_fp8.data_ptr()),
        .s_fp8 = static_cast<const uint8_t*>(s_fp8.data_ptr()),
        .out_fp8 = static_cast<__nv_bfloat16*>(out_fp8.data_ptr()),
        .w_bf16 = static_cast<const __nv_bfloat16*>(w_bf16.data_ptr()),
        .out_bf16 = static_cast<__nv_bfloat16*>(out_bf16.data_ptr()),
        .out_b = nullptr,
        .out_a = nullptr,
        .M = M,
        .N_fp8 = N_fp8,
        .N_bf16 = N_bf16,
        .K = K,
        .bf16_ctas = bf16_ctas,
    };
    const auto dev = device.unwrap();
    switch (M) {
      case 1: LaunchKernel(dim3(total_ctas), 256, dev).enable_pdl(kUsePDL)(mxfp8_w8a16_gemv_with_bf16_aux_kernel<1, kUsePDL>, params); break;
      case 2: LaunchKernel(dim3(total_ctas), 256, dev).enable_pdl(kUsePDL)(mxfp8_w8a16_gemv_with_bf16_aux_kernel<2, kUsePDL>, params); break;
      case 3: LaunchKernel(dim3(total_ctas), 256, dev).enable_pdl(kUsePDL)(mxfp8_w8a16_gemv_with_bf16_aux_kernel<3, kUsePDL>, params); break;
      case 4: LaunchKernel(dim3(total_ctas), 256, dev).enable_pdl(kUsePDL)(mxfp8_w8a16_gemv_with_bf16_aux_kernel<4, kUsePDL>, params); break;
    }
  }

  static void run_with_bf16_aux_split(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w_fp8,
      const tvm::ffi::TensorView s_fp8,
      const tvm::ffi::TensorView out_fp8,
      const tvm::ffi::TensorView w_bf16,
      const tvm::ffi::TensorView out_b,
      const tvm::ffi::TensorView out_a) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto Nf_ = SymbolicSize{"N_fp8"};
    auto Nb_ = SymbolicSize{"N_bf16"};
    auto Nbh_ = SymbolicSize{"N_bf16_half"};
    auto K_ = SymbolicSize{"K"};
    auto Ks_ = SymbolicSize{"Ks"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, K_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({Nf_, K_}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w_fp8);
    TensorMatcher({Nf_, Ks_}).with_dtype<uint8_t>().with_device(device).verify(s_fp8);
    TensorMatcher({M_, Nf_}).with_dtype<bf16_t>().with_device(device).verify(out_fp8);
    TensorMatcher({Nb_, K_}).with_dtype<bf16_t>().with_device(device).verify(w_bf16);
    TensorMatcher({M_, Nbh_}).with_dtype<bf16_t>().with_device(device).verify(out_b);
    TensorMatcher({M_, Nbh_}).with_dtype<bf16_t>().with_device(device).verify(out_a);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t N_fp8 = static_cast<uint32_t>(Nf_.unwrap());
    const uint32_t N_bf16 = static_cast<uint32_t>(Nb_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());
    RuntimeCheck(M >= 1 && M <= 4, "M must be in 1..4");
    RuntimeCheck(K % 256 == 0, "K must be multiple of 256");
    RuntimeCheck(Ks_.unwrap() == K / 32, "scale cols must equal K/32");
    RuntimeCheck(N_bf16 % 2 == 0 && Nbh_.unwrap() == N_bf16 / 2, "out_b/out_a cols must equal N_bf16/2");

    const uint32_t fp8_ctas = (N_fp8 + 7u) / 8u;
    const uint32_t bf16_ctas = (N_bf16 + 7u) / 8u;
    const uint32_t total_ctas = fp8_ctas + bf16_ctas;
    const Mxfp8WithBf16AuxParams params{
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .w_fp8 = static_cast<const uint8_t*>(w_fp8.data_ptr()),
        .s_fp8 = static_cast<const uint8_t*>(s_fp8.data_ptr()),
        .out_fp8 = static_cast<__nv_bfloat16*>(out_fp8.data_ptr()),
        .w_bf16 = static_cast<const __nv_bfloat16*>(w_bf16.data_ptr()),
        .out_bf16 = nullptr,
        .out_b = static_cast<__nv_bfloat16*>(out_b.data_ptr()),
        .out_a = static_cast<__nv_bfloat16*>(out_a.data_ptr()),
        .M = M,
        .N_fp8 = N_fp8,
        .N_bf16 = N_bf16,
        .K = K,
        .bf16_ctas = bf16_ctas,
    };
    const auto dev = device.unwrap();
    switch (M) {
      case 1: LaunchKernel(dim3(total_ctas), 256, dev).enable_pdl(kUsePDL)(mxfp8_w8a16_gemv_with_bf16_aux_kernel<1, kUsePDL>, params); break;
      case 2: LaunchKernel(dim3(total_ctas), 256, dev).enable_pdl(kUsePDL)(mxfp8_w8a16_gemv_with_bf16_aux_kernel<2, kUsePDL>, params); break;
      case 3: LaunchKernel(dim3(total_ctas), 256, dev).enable_pdl(kUsePDL)(mxfp8_w8a16_gemv_with_bf16_aux_kernel<3, kUsePDL>, params); break;
      case 4: LaunchKernel(dim3(total_ctas), 256, dev).enable_pdl(kUsePDL)(mxfp8_w8a16_gemv_with_bf16_aux_kernel<4, kUsePDL>, params); break;
    }
  }

  static void run_gdn_gated_norm_d128(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView z,
      const tvm::ffi::TensorView norm_w,
      double eps,
      const tvm::ffi::TensorView out,
      bool is_sigmoid) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto H_ = SymbolicSize{"H"};
    auto D_ = SymbolicSize{"D"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    const uint32_t M = static_cast<uint32_t>(z.size(0));
    const uint32_t H = static_cast<uint32_t>(z.size(1));
    RuntimeCheck(z.size(2) == 128, "z last dim must be 128");
    RuntimeCheck(z.stride(2) == 1, "z must be contiguous in last dim");
    RuntimeCheck(norm_w.size(0) == 128, "norm_w must have 128 elements");
    const bool norm_w_fp32 = (norm_w.dtype().code == kDLFloat && norm_w.dtype().bits == 32);

    const GdnGatedRmsNormD128Params params{
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .z = static_cast<const __nv_bfloat16*>(z.data_ptr()),
        .norm_w = norm_w.data_ptr(),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .z_stride_m = z.stride(0),
        .z_stride_h = z.stride(1),
        .eps = static_cast<float>(eps),
        .M = M,
        .H = H,
    };
    const uint32_t total = M * H;
    const uint32_t grid_x = (total + 7u) >> 3;
    const auto dev = x.device();
    if (norm_w_fp32) {
      if (is_sigmoid) {
        LaunchKernel(dim3(grid_x), 256, dev).enable_pdl(kUsePDL)(
            gdn_gated_rmsnorm_d128_kernel<true, true, kUsePDL>, params);
      } else {
        LaunchKernel(dim3(grid_x), 256, dev).enable_pdl(kUsePDL)(
            gdn_gated_rmsnorm_d128_kernel<true, false, kUsePDL>, params);
      }
    } else {
      if (is_sigmoid) {
        LaunchKernel(dim3(grid_x), 256, dev).enable_pdl(kUsePDL)(
            gdn_gated_rmsnorm_d128_kernel<false, true, kUsePDL>, params);
      } else {
        LaunchKernel(dim3(grid_x), 256, dev).enable_pdl(kUsePDL)(
            gdn_gated_rmsnorm_d128_kernel<false, false, kUsePDL>, params);
      }
    }
  }
};

// ============================================================================
// Row-Wise FP8 W8A16 GEMV & Fusions (SM120 Blackwell)
// Weight: [N, K] float8_e4m3fn contiguous, Scale: [N] float32 per-output-row.
// Activation: [M, K] BF16 (M in 1..16), Output: [M, N] BF16.
// Per-row scale is applied ONCE in the epilogue (zero scale traffic in K-loop).
// ============================================================================

struct RowwiseFp8GemvParams {
  const __nv_bfloat16* __restrict__ x;  // [M, K] BF16
  const uint8_t* __restrict__ w;        // [N, K] float8_e4m3fn
  const float* __restrict__ s;          // [N] FP32 per-row scale
  __nv_bfloat16* __restrict__ out;      // [M, N] BF16
  float* __restrict__ partials;         // optional split-K partials
  int32_t* __restrict__ counters;       // optional split-K counters (0-init)
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t split_k;
};

struct RowwiseFp8GatedNormGemvParams {
  const __nv_bfloat16* __restrict__ x;  // [M, 6144] contiguous bf16
  const __nv_bfloat16* __restrict__ z;  // [M, 48, 128] bf16 (stride(-1) == 1)
  const void* __restrict__ norm_w;      // [128] bf16 or fp32
  const uint8_t* __restrict__ w;        // [N, 6144] float8_e4m3fn
  const float* __restrict__ s;          // [N] fp32 per-row scale
  __nv_bfloat16* __restrict__ out;      // [M, N] bf16
  int64_t z_stride_m;
  int64_t z_stride_h;
  float eps;
  uint32_t M;
  uint32_t N;
};

struct RowwiseFp8SigmoidMulK6144Params {
  const __nv_bfloat16* __restrict__ x;     // [M, 6144] contiguous
  const __nv_bfloat16* __restrict__ gate;  // [M, H, D] with gate_stride_d == 1, H*D == 6144
  const uint8_t* __restrict__ w;           // [N, 6144] float8_e4m3fn
  const float* __restrict__ s;             // [N] fp32 per-row scale
  __nv_bfloat16* __restrict__ out;         // [M, N] bf16
  uint32_t M;
  uint32_t N;
  uint32_t gate_head_dim;
  int64_t gate_stride_m;
  int64_t gate_stride_h;
};

struct RowwiseFp8WithBf16AuxParams {
  const __nv_bfloat16* __restrict__ x;       // [M, K] bf16
  const uint8_t* __restrict__ w_fp8;         // [N_fp8, K] float8_e4m3fn
  const float* __restrict__ s_fp8;           // [N_fp8] fp32 per-row scale
  __nv_bfloat16* __restrict__ out_fp8;       // [M, N_fp8] bf16
  const __nv_bfloat16* __restrict__ w_bf16;  // [N_bf16, K] bf16
  __nv_bfloat16* __restrict__ out_bf16;      // [M, N_bf16] bf16 (when out_b == nullptr)
  __nv_bfloat16* __restrict__ out_b;         // optional split [M, N_bf16/2] bf16
  __nv_bfloat16* __restrict__ out_a;         // optional split [M, N_bf16/2] bf16
  uint32_t M;
  uint32_t N_fp8;
  uint32_t N_bf16;
  uint32_t K;
  uint32_t bf16_ctas;
};

SGL_DEVICE float sm120_ld_cg_f32(const float* ptr) {
  float val;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(ptr) : "memory");
  return val;
}

SGL_DEVICE void sm120_st_cg_f32(float* ptr, float val) {
  asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(ptr), "f"(val) : "memory");
}

SGL_DEVICE uint32_t sm120_atom_add_acq_rel_u32(int32_t* ptr, uint32_t val) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(ptr), "r"(val)
               : "memory");
  return old;
}

SGL_DEVICE void sm120_st_cg_u32(int32_t* ptr, uint32_t val) {
  asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

// Mode 2/4/8: Warp-per-row row-wise FP8 GEMV with pre-PDL k=0 prefetch and
// software-pipelined k+512 streaming weight loads. Supports any K % 16 == 0.
template <int kMaxM, bool kExactM, int kWarpsPerCta, bool kUsePDL>
__global__ __launch_bounds__(kWarpsPerCta * 32) void rowwise_fp8_gemv_warp_kernel(
    const RowwiseFp8GemvParams __grid_constant__ params) {
  using namespace device;
  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint32_t n = blockIdx.x * kWarpsPerCta + warp_id;
  if (n >= params.N) return;

  const uint32_t K = params.K;
  const uint8_t* __restrict__ w_row = params.w + static_cast<int64_t>(n) * K;
  const uint32_t k_main = K & ~511u;
  const uint32_t lane_byte_off = lane << 4;

  // Prefetch static k=0 weight + per-row scale BEFORE PDLWaitPrimary.
  float2 wf_cur[8];
  if (k_main > 0) {
    const uint4 w_vec0 = sm120_ld_stream_u4(w_row + lane_byte_off);
    unpack_fp8x16(w_vec0, wf_cur);
  }
  const float row_scale = (lane == 0) ? params.s[n] : 0.0f;

  PDLWaitPrimary<kUsePDL>();

  float acc[kMaxM];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    acc[m] = 0.0f;
  }

  if (k_main > 0) {
    uint4 w_next{};
    for (uint32_t k = 0; k < k_main; k += 512u) {
      const uint32_t k_next = k + 512u;
      if (k_next < k_main) {
        w_next = sm120_ld_stream_u4(w_row + k_next + lane_byte_off);
      }
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (kExactM || static_cast<uint32_t>(m) < params.M) {
          const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + lane_byte_off;
          const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
          const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
          acc[m] += dot16_bf16_f2(x_lo, x_hi, wf_cur);
        }
      }
      if (k_next < k_main) {
        unpack_fp8x16(w_next, wf_cur);
      }
    }
  }

  const uint32_t k_rem128 = K & ~127u;
  for (uint32_t k = k_main; k < k_rem128; k += 128u) {
    const uint32_t w4 = sm120_ld_stream_u32(w_row + k + (lane << 2));
    float2 wf[2];
    wf[0] = __half22float2(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w4 & 0xFFFFu)));
    wf[1] = __half22float2(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w4 >> 16)));
#pragma unroll
    for (int m = 0; m < kMaxM; ++m) {
      if (kExactM || static_cast<uint32_t>(m) < params.M) {
        const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + (lane << 2);
        const uint2 x_raw = *reinterpret_cast<const uint2*>(x_ptr);
        acc[m] += dot4_bf16_f2(x_raw, wf);
      }
    }
  }

  if (k_rem128 < K) {
    const uint32_t off = k_rem128 + lane_byte_off;
    if (off < K) {
      const uint4 wv = sm120_ld_stream_u4(w_row + off);
      float2 wf[8];
      unpack_fp8x16(wv, wf);
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (kExactM || static_cast<uint32_t>(m) < params.M) {
          const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + off;
          const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
          const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
          acc[m] += dot16_bf16_f2(x_lo, x_hi, wf);
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    if (kExactM || static_cast<uint32_t>(m) < params.M) {
      acc[m] = warp::reduce_sum(acc[m]);
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < kMaxM; ++m) {
      if (kExactM || static_cast<uint32_t>(m) < params.M) {
        params.out[static_cast<int64_t>(m) * params.N + n] = __float2bfloat16(acc[m] * row_scale);
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Mode 9: Multi-row-per-warp SMEM-cached activation GEMV (256 threads = 8 warps,
// 8 * kRowsPerWarp rows/CTA, K % 512 == 0). Cuts L2 activation bandwidth 16x at M=4..16
// with mathematically zero-bank-conflict s_x layout (pad(u) = u + (u >> 3)).
template <int kMaxM, bool kExactM, int kRowsPerWarp, bool kUsePDL>
__global__ __launch_bounds__(256) void rowwise_fp8_gemv_smem_multi_row_kernel(
    const RowwiseFp8GemvParams __grid_constant__ params) {
  using namespace device;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;
  constexpr uint32_t kRowsPerCta = 8u * kRowsPerWarp;
  const uint32_t n_base = blockIdx.x * kRowsPerCta + warp_id * kRowsPerWarp;
  const uint32_t K = params.K;
  const uint32_t lane_byte_off = lane << 4;

  uint4 w_cur[kRowsPerWarp];
  float row_s[kRowsPerWarp];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    const uint32_t row_n = n_base + r;
    if (row_n < params.N) {
      w_cur[r] = sm120_ld_stream_u4(
          params.w + static_cast<int64_t>(row_n) * K + lane_byte_off);
      row_s[r] = (lane == 0) ? params.s[row_n] : 0.0f;
    } else {
      row_s[r] = 0.0f;
    }
  }

  PDLWaitPrimary<kUsePDL>();

  __shared__ uint4 s_x[kMaxM][72];
  const uint32_t u0 = lane << 1;
  const uint32_t u1 = u0 + 1u;
  const uint32_t pu0 = u0 + (u0 >> 3);
  const uint32_t pu1 = u1 + (u1 >> 3);
  const uint32_t active_m = kExactM ? static_cast<uint32_t>(kMaxM) : params.M;

  float acc[kRowsPerWarp][kMaxM];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
    for (int m = 0; m < kMaxM; ++m) {
      acc[r][m] = 0.0f;
    }
  }

  for (uint32_t k = 0; k < K; k += 512u) {
    for (uint32_t j = tid; j < active_m * 64u; j += 256u) {
      const uint32_t mm = j >> 6;
      const uint32_t u = j & 63u;
      s_x[mm][u + (u >> 3)] = *reinterpret_cast<const uint4*>(
          params.x + static_cast<int64_t>(mm) * K + k + (u << 3));
    }
    __syncthreads();

    const uint32_t k_next = k + 512u;
    uint4 w_next[kRowsPerWarp];
    if (k_next < K) {
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        const uint32_t row_n = n_base + r;
        if (row_n < params.N) {
          w_next[r] = sm120_ld_stream_u4(
              params.w + static_cast<int64_t>(row_n) * K + k_next + lane_byte_off);
        }
      }
    }

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      if (n_base + r < params.N) {
        float2 wf[8];
        unpack_fp8x16(w_cur[r], wf);
#pragma unroll
        for (int m = 0; m < kMaxM; ++m) {
          if (kExactM || static_cast<uint32_t>(m) < params.M) {
            const uint4 x_lo = s_x[m][pu0];
            const uint4 x_hi = s_x[m][pu1];
            acc[r][m] += dot16_bf16_f2(x_lo, x_hi, wf);
          }
        }
      }
    }

    if (k_next < K) {
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        w_cur[r] = w_next[r];
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    const uint32_t row_n = n_base + r;
    if (row_n < params.N) {
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (kExactM || static_cast<uint32_t>(m) < params.M) {
          acc[r][m] = warp::reduce_sum(acc[r][m]);
        }
      }
      if (lane == 0) {
        const float rs = row_s[r];
#pragma unroll
        for (int m = 0; m < kMaxM; ++m) {
          if (kExactM || static_cast<uint32_t>(m) < params.M) {
            params.out[static_cast<int64_t>(m) * params.N + row_n] =
                __float2bfloat16(acc[r][m] * rs);
          }
        }
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Mode 1: 1-row-per-CTA (128 threads = 4 warps), software-pipelined k_step=2048.
// Supports any K % 16 == 0.
template <int kMaxM, bool kExactM, bool kUsePDL>
__global__ __launch_bounds__(128) void rowwise_fp8_gemv_1row_cta_kernel(
    const RowwiseFp8GemvParams __grid_constant__ params) {
  using namespace device;
  const uint32_t n = blockIdx.x;
  if (n >= params.N) return;
  const uint32_t tid = threadIdx.x;  // 0..127
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  const uint32_t K = params.K;
  const uint8_t* __restrict__ w_row = params.w + static_cast<int64_t>(n) * K;

  constexpr uint32_t kStep = 2048u;
  const uint32_t k_main = (K / kStep) * kStep;
  const uint32_t t_byte_off = tid << 4;

  float2 wf_cur[8];
  if (k_main > 0) {
    const uint4 w_vec0 = sm120_ld_stream_u4(w_row + t_byte_off);
    unpack_fp8x16(w_vec0, wf_cur);
  }
  const float row_scale = (tid < kMaxM) ? params.s[n] : 0.0f;

  PDLWaitPrimary<kUsePDL>();

  float acc[kMaxM];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    acc[m] = 0.0f;
  }

  if (k_main > 0) {
    uint4 w_next{};
    for (uint32_t k = 0; k < k_main; k += kStep) {
      const uint32_t k_next = k + kStep;
      if (k_next < k_main) {
        w_next = sm120_ld_stream_u4(w_row + k_next + t_byte_off);
      }
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (kExactM || static_cast<uint32_t>(m) < params.M) {
          const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + t_byte_off;
          const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
          const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
          acc[m] += dot16_bf16_f2(x_lo, x_hi, wf_cur);
        }
      }
      if (k_next < k_main) {
        unpack_fp8x16(w_next, wf_cur);
      }
    }
  }

  const uint32_t k_rem512 = K & ~511u;
  for (uint32_t k = k_main; k < k_rem512; k += 512u) {
    const uint32_t w4 = sm120_ld_stream_u32(w_row + k + (tid << 2));
    float2 wf[2];
    wf[0] = __half22float2(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w4 & 0xFFFFu)));
    wf[1] = __half22float2(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w4 >> 16)));
#pragma unroll
    for (int m = 0; m < kMaxM; ++m) {
      if (kExactM || static_cast<uint32_t>(m) < params.M) {
        const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + (tid << 2);
        const uint2 x_raw = *reinterpret_cast<const uint2*>(x_ptr);
        acc[m] += dot4_bf16_f2(x_raw, wf);
      }
    }
  }

  const uint32_t k_rem128 = K & ~127u;
  if (warp_id == 0) {
    for (uint32_t k = k_rem512; k < k_rem128; k += 128u) {
      const uint32_t w4 = sm120_ld_stream_u32(w_row + k + (lane << 2));
      float2 wf[2];
      wf[0] = __half22float2(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w4 & 0xFFFFu)));
      wf[1] = __half22float2(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w4 >> 16)));
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (kExactM || static_cast<uint32_t>(m) < params.M) {
          const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + (lane << 2);
          const uint2 x_raw = *reinterpret_cast<const uint2*>(x_ptr);
          acc[m] += dot4_bf16_f2(x_raw, wf);
        }
      }
    }
    if (k_rem128 < K) {
      const uint32_t off = k_rem128 + (lane << 4);
      if (off < K) {
        const uint4 wv = sm120_ld_stream_u4(w_row + off);
        float2 wf[8];
        unpack_fp8x16(wv, wf);
#pragma unroll
        for (int m = 0; m < kMaxM; ++m) {
          if (kExactM || static_cast<uint32_t>(m) < params.M) {
            const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + off;
            const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
            const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
            acc[m] += dot16_bf16_f2(x_lo, x_hi, wf);
          }
        }
      }
    }
  }

  __shared__ float smem[4][kMaxM];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    if (kExactM || static_cast<uint32_t>(m) < params.M) {
      const float v = warp::reduce_sum(acc[m]);
      if (lane == 0) smem[warp_id][m] = v;
    }
  }
  __syncthreads();

  if (tid < kMaxM) {
    if (kExactM || tid < params.M) {
      const float total = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
      params.out[static_cast<int64_t>(tid) * params.N + n] = __float2bfloat16(total * row_scale);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Specialized zero-K-loop 1-row-per-CTA kernels for K in {2560, 4096, 6144}.
// kWarps = K / 512 (5 for K=2560, 8 for K=4096, 12 for K=6144).
// Prefetches & unpacks 100% of weights + per-row scale BEFORE PDLWaitPrimary.
template <int kMaxM, bool kExactM, int kWarps, bool kUsePDL>
__global__ __launch_bounds__(kWarps * 32) void rowwise_fp8_gemv_zeroloop_1row_kernel(
    const RowwiseFp8GemvParams __grid_constant__ params) {
  using namespace device;
  const uint32_t n = blockIdx.x;
  if (n >= params.N) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  constexpr uint32_t kK = static_cast<uint32_t>(kWarps) * 512u;
  const uint32_t t_byte_off = tid << 4;
  const uint8_t* __restrict__ w_row = params.w + static_cast<int64_t>(n) * kK;

  const uint4 w_vec = sm120_ld_stream_u4(w_row + t_byte_off);
  const float row_scale = (tid < kMaxM) ? params.s[n] : 0.0f;
  float2 wf[8];
  unpack_fp8x16(w_vec, wf);

  PDLWaitPrimary<kUsePDL>();

  __shared__ float smem[kWarps][kMaxM];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    if (kExactM || static_cast<uint32_t>(m) < params.M) {
      const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * kK + t_byte_off;
      const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
      const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
      float v = dot16_bf16_f2(x_lo, x_hi, wf);
      v = warp::reduce_sum(v);
      if (lane == 0) smem[warp_id][m] = v;
    }
  }
  __syncthreads();

  if (tid < kMaxM) {
    if (kExactM || tid < params.M) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        total += smem[w][tid];
      }
      params.out[static_cast<int64_t>(tid) * params.N + n] = __float2bfloat16(total * row_scale);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Mode 10: Zero-K-loop kernel for K == 640 (shared_expert.down_proj: 2560 x 640).
// 160 threads (5 warps), 4 rows/CTA, 40 threads/row * 16B = 640B -> 640 CTAs (3.4 CTAs/SM).
// Zero split-K scratch, zero atomics, 100% pre-PDL weight prefetch.
template <int kMaxM, bool kExactM, bool kUsePDL>
__global__ __launch_bounds__(160) void rowwise_fp8_gemv_k640_4row_kernel(
    const RowwiseFp8GemvParams __grid_constant__ params) {
  using namespace device;
  const uint32_t tid = threadIdx.x;  // 0..159
  const uint32_t r = tid / 40u;      // 0..3
  const uint32_t c = tid - r * 40u;  // 0..39
  const uint32_t n_base = blockIdx.x * 4u;
  const uint32_t n = n_base + r;
  const uint32_t col_off = c << 4;

  __shared__ float s_scale[4];
  if (tid < 4u && n_base + tid < params.N) {
    s_scale[tid] = params.s[n_base + tid];
  }
  float2 wf[8];
  if (n < params.N) {
    const uint4 w_vec = sm120_ld_stream_u4(
        params.w + static_cast<int64_t>(n) * 640 + col_off);
    unpack_fp8x16(w_vec, wf);
  }

  PDLWaitPrimary<kUsePDL>();

  __shared__ float smem[kMaxM][4][40];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    if (kExactM || static_cast<uint32_t>(m) < params.M) {
      float v = 0.0f;
      if (n < params.N) {
        const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * 640 + col_off;
        const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
        const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
        v = dot16_bf16_f2(x_lo, x_hi, wf);
      }
      smem[m][r][c] = v;
    }
  }
  __syncthreads();

  // 20 groups of 8 lanes (4 groups per warp, 100% warp-uniform for any M).
  const uint32_t group = tid >> 3;  // 0..19
  const uint32_t sub = tid & 7u;    // 0..7
  const uint32_t total_pairs = (kExactM ? static_cast<uint32_t>(kMaxM) : params.M) * 4u;
  for (uint32_t idx = group; idx < total_pairs; idx += 20u) {
    const uint32_t m = idx >> 2;
    const uint32_t rr = idx & 3u;
    float v = (smem[m][rr][sub] + smem[m][rr][sub + 8]) +
              (smem[m][rr][sub + 16] + smem[m][rr][sub + 24]) +
              smem[m][rr][sub + 32];
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    const uint32_t out_n = n_base + rr;
    if (sub == 0 && out_n < params.N) {
      params.out[static_cast<int64_t>(m) * params.N + out_n] =
          __float2bfloat16(v * s_scale[rr]);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Mode 11: Zero-SMEM, zero-barrier kernel for K == 320 (e.g., 10240 x 320).
// 32 threads (1 warp), 4 lanes/row (8 rows/CTA -> 1280 CTAs = 6.81 CTAs/SM at N=10240).
// All 5 uint4 streaming weight chunks (80B/thread = 100% of row) prefetched BEFORE PDLWaitPrimary.
template <int kMaxM, bool kExactM, bool kUsePDL>
__global__ __launch_bounds__(32) void rowwise_fp8_gemv_k320_kernel(
    const RowwiseFp8GemvParams __grid_constant__ params) {
  using namespace device;
  const uint32_t tid = threadIdx.x;      // 0..31
  const uint32_t row_in_cta = tid >> 2;  // 0..7
  const uint32_t sub = tid & 3u;         // 0..3
  const uint32_t n = blockIdx.x * 8u + row_in_cta;
  const bool valid_n = (n < params.N);

  uint4 wv[5];
  float row_s = 0.0f;
  if (valid_n) {
    const uint8_t* __restrict__ w_row = params.w + static_cast<int64_t>(n) * 320;
#pragma unroll
    for (uint32_t c = 0; c < 5u; ++c) {
      wv[c] = sm120_ld_stream_u4(w_row + ((c * 4u + sub) << 4));
    }
    if (sub == 0) row_s = params.s[n];
  }

  PDLWaitPrimary<kUsePDL>();

  float acc[kMaxM];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    acc[m] = 0.0f;
  }

#pragma unroll
  for (uint32_t c = 0; c < 5u; ++c) {
    const uint32_t col = (c * 4u + sub) << 4;
    if (valid_n) {
      float2 wf[8];
      unpack_fp8x16(wv[c], wf);
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (kExactM || static_cast<uint32_t>(m) < params.M) {
          const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * 320 + col;
          const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
          const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
          acc[m] += dot16_bf16_f2(x_lo, x_hi, wf);
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    if (kExactM || static_cast<uint32_t>(m) < params.M) {
      acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 2);
      acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 1);
      if (sub == 0 && valid_n) {
        params.out[static_cast<int64_t>(m) * params.N + n] = __float2bfloat16(acc[m] * row_s);
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Mode 12: Single-launch split-K kernel for small-N, large-K shapes (e.g., 320 x 10240).
// Grid = (N, split_k), block = 128 threads. Uses L2-coherent partials + acq_rel atomic
// counter so the last arriving split reduces, applies scale[n] once, writes BF16 out,
// and resets counters[n] = 0 (CUDA-graph replay safe, zero memset).
template <int kMaxM, bool kExactM, bool kUsePDL>
__global__ __launch_bounds__(128) void rowwise_fp8_gemv_splitk_kernel(
    const RowwiseFp8GemvParams __grid_constant__ params) {
  using namespace device;
  const uint32_t n = blockIdx.x;
  const uint32_t split = blockIdx.y;
  const uint32_t split_k = params.split_k;
  if (n >= params.N || split >= split_k) return;

  const uint32_t tid = threadIdx.x;  // 0..127
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint32_t K = params.K;

  const uint32_t k_chunks = (K + 127u) >> 7;
  const uint32_t chunks_per_split = (k_chunks + split_k - 1u) / split_k;
  const uint32_t raw_start = split * chunks_per_split * 128u;
  const uint32_t raw_end = (split + 1u) * chunks_per_split * 128u;
  const uint32_t k_start = (raw_start < K) ? raw_start : K;
  const uint32_t k_end = (raw_end < K) ? raw_end : K;

  const uint8_t* __restrict__ w_row = params.w + static_cast<int64_t>(n) * K;
  constexpr uint32_t kStep = 2048u;
  const uint32_t k_len = k_end - k_start;
  const uint32_t k_main = k_start + (k_len / kStep) * kStep;
  const uint32_t t_byte_off = tid << 4;

  float2 wf_cur[8];
  if (k_start < k_main) {
    const uint4 w_vec0 = sm120_ld_stream_u4(w_row + k_start + t_byte_off);
    unpack_fp8x16(w_vec0, wf_cur);
  }

  PDLWaitPrimary<kUsePDL>();

  float acc[kMaxM];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    acc[m] = 0.0f;
  }

  if (k_start < k_main) {
    uint4 w_next{};
    for (uint32_t k = k_start; k < k_main; k += kStep) {
      const uint32_t k_next = k + kStep;
      if (k_next < k_main) {
        w_next = sm120_ld_stream_u4(w_row + k_next + t_byte_off);
      }
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (kExactM || static_cast<uint32_t>(m) < params.M) {
          const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + t_byte_off;
          const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
          const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
          acc[m] += dot16_bf16_f2(x_lo, x_hi, wf_cur);
        }
      }
      if (k_next < k_main) {
        unpack_fp8x16(w_next, wf_cur);
      }
    }
  }

  const uint32_t k_rem512 = k_main + ((k_end - k_main) & ~511u);
  for (uint32_t k = k_main; k < k_rem512; k += 512u) {
    const uint32_t w4 = sm120_ld_stream_u32(w_row + k + (tid << 2));
    float2 wf[2];
    wf[0] = __half22float2(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w4 & 0xFFFFu)));
    wf[1] = __half22float2(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w4 >> 16)));
#pragma unroll
    for (int m = 0; m < kMaxM; ++m) {
      if (kExactM || static_cast<uint32_t>(m) < params.M) {
        const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + (tid << 2);
        const uint2 x_raw = *reinterpret_cast<const uint2*>(x_ptr);
        acc[m] += dot4_bf16_f2(x_raw, wf);
      }
    }
  }

  const uint32_t k_rem128 = k_rem512 + ((k_end - k_rem512) & ~127u);
  if (warp_id == 0) {
    for (uint32_t k = k_rem512; k < k_rem128; k += 128u) {
      const uint32_t w4 = sm120_ld_stream_u32(w_row + k + (lane << 2));
      float2 wf[2];
      wf[0] = __half22float2(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w4 & 0xFFFFu)));
      wf[1] = __half22float2(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w4 >> 16)));
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (kExactM || static_cast<uint32_t>(m) < params.M) {
          const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + (lane << 2);
          const uint2 x_raw = *reinterpret_cast<const uint2*>(x_ptr);
          acc[m] += dot4_bf16_f2(x_raw, wf);
        }
      }
    }
    if (k_rem128 < k_end) {
      const uint32_t off = k_rem128 + (lane << 4);
      if (off < k_end) {
        const uint4 wv = sm120_ld_stream_u4(w_row + off);
        float2 wf[8];
        unpack_fp8x16(wv, wf);
#pragma unroll
        for (int m = 0; m < kMaxM; ++m) {
          if (kExactM || static_cast<uint32_t>(m) < params.M) {
            const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + off;
            const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
            const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
            acc[m] += dot16_bf16_f2(x_lo, x_hi, wf);
          }
        }
      }
    }
  }

  __shared__ float smem[4][kMaxM];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    if (kExactM || static_cast<uint32_t>(m) < params.M) {
      const float v = warp::reduce_sum(acc[m]);
      if (lane == 0) smem[warp_id][m] = v;
    }
  }
  __syncthreads();

  if (tid < kMaxM) {
    if (kExactM || tid < params.M) {
      const float part = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid];
      sm120_st_cg_f32(
          params.partials + (static_cast<int64_t>(n) * split_k + split) * kMaxM + tid,
          part);
    }
  }
  __syncthreads();

  __shared__ int s_last;
  if (tid == 0) {
    const uint32_t old = sm120_atom_add_acq_rel_u32(params.counters + n, 1u);
    s_last = (old == split_k - 1u) ? 1 : 0;
  }
  __syncthreads();

  if (s_last) {
    if (tid < kMaxM) {
      if (kExactM || tid < params.M) {
        float total = 0.0f;
        const float* pbase = params.partials + static_cast<int64_t>(n) * split_k * kMaxM + tid;
        for (uint32_t s = 0; s < split_k; ++s) {
          total += sm120_ld_cg_f32(pbase + static_cast<int64_t>(s) * kMaxM);
        }
        const float row_scale = __ldg(params.s + n);
        params.out[static_cast<int64_t>(tid) * params.N + n] = __float2bfloat16(total * row_scale);
      }
    }
    __syncthreads();
    if (tid == 0) {
      sm120_st_cg_u32(params.counters + n, 0u);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// Fused GDN RMSNormGated (head_dim=128, norm_before_gate=True) +
// Row-Wise FP8 W8A16 GEMV (K == 6144 = 48 heads * 128 dims).
// ============================================================================
template <int kMaxM, bool kExactM, bool kNormWIsFp32, bool kIsSigmoid, bool kUsePDL>
__global__ __launch_bounds__(384) void rowwise_fp8_w8a16_gemv_gated_norm_k6144_kernel(
    const RowwiseFp8GatedNormGemvParams __grid_constant__ params) {
  using namespace device;
  const uint32_t n = blockIdx.x;
  if (n >= params.N) return;
  const uint32_t tid = threadIdx.x;   // 0..383
  const uint32_t warp_id = tid >> 5;  // 0..11
  const uint32_t lane = tid & 31;     // 0..31

  constexpr uint32_t kK = 6144;
  const uint32_t head = tid >> 3;        // 0..47
  const uint32_t sub = tid & 7;          // 0..7
  const uint32_t dim_off = sub << 4;     // 0, 16, ..., 112
  const uint32_t t_byte_off = tid << 4;  // head * 128 + dim_off

  const uint8_t* __restrict__ w_row = params.w + static_cast<int64_t>(n) * kK;
  const uint4 w_vec = sm120_ld_stream_u4(w_row + t_byte_off);
  const float row_scale = (tid < kMaxM) ? params.s[n] : 0.0f;

  float2 wf[8];
  if constexpr (kNormWIsFp32) {
    const float* __restrict__ nw_ptr = static_cast<const float*>(params.norm_w) + dim_off;
    const float4 nw0 = *reinterpret_cast<const float4*>(nw_ptr);
    const float4 nw1 = *reinterpret_cast<const float4*>(nw_ptr + 4);
    const float4 nw2 = *reinterpret_cast<const float4*>(nw_ptr + 8);
    const float4 nw3 = *reinterpret_cast<const float4*>(nw_ptr + 12);
    unpack_fp8x16(w_vec, wf);
    wf[0].x *= nw0.x; wf[0].y *= nw0.y;
    wf[1].x *= nw0.z; wf[1].y *= nw0.w;
    wf[2].x *= nw1.x; wf[2].y *= nw1.y;
    wf[3].x *= nw1.z; wf[3].y *= nw1.w;
    wf[4].x *= nw2.x; wf[4].y *= nw2.y;
    wf[5].x *= nw2.z; wf[5].y *= nw2.w;
    wf[6].x *= nw3.x; wf[6].y *= nw3.y;
    wf[7].x *= nw3.z; wf[7].y *= nw3.w;
  } else {
    const __nv_bfloat16* __restrict__ nw_ptr = static_cast<const __nv_bfloat16*>(params.norm_w) + dim_off;
    const uint4 nw_lo = *reinterpret_cast<const uint4*>(nw_ptr);
    const uint4 nw_hi = *reinterpret_cast<const uint4*>(nw_ptr + 8);
    const __nv_bfloat162* nw0 = reinterpret_cast<const __nv_bfloat162*>(&nw_lo);
    const __nv_bfloat162* nw1 = reinterpret_cast<const __nv_bfloat162*>(&nw_hi);
    unpack_fp8x16(w_vec, wf);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 n0 = __bfloat1622float2(nw0[i]);
      float2 n1 = __bfloat1622float2(nw1[i]);
      wf[i].x *= n0.x;     wf[i].y *= n0.y;
      wf[i + 4].x *= n1.x; wf[i + 4].y *= n1.y;
    }
  }

  PDLWaitPrimary<kUsePDL>();

  __shared__ float smem[12][kMaxM];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    if (kExactM || static_cast<uint32_t>(m) < params.M) {
      const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * kK + t_byte_off;
      const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
      const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);

      const __nv_bfloat16* z_ptr =
          params.z + static_cast<int64_t>(m) * params.z_stride_m +
          static_cast<int64_t>(head) * params.z_stride_h + dim_off;
      const uint4 z_lo = *reinterpret_cast<const uint4*>(z_ptr);
      const uint4 z_hi = *reinterpret_cast<const uint4*>(z_ptr + 8);

      const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&x_lo);
      const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&x_hi);
      const __nv_bfloat162* z0 = reinterpret_cast<const __nv_bfloat162*>(&z_lo);
      const __nv_bfloat162* z1 = reinterpret_cast<const __nv_bfloat162*>(&z_hi);

      float sq = 0.0f;
      float a0 = 0.0f;
      float a1 = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 xf = __bfloat1622float2(x0[i]);
        float2 zf = __bfloat1622float2(z0[i]);
        sq = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, sq));
        float sx = kIsSigmoid ? (1.0f / (1.0f + __expf(-zf.x))) : (zf.x / (1.0f + __expf(-zf.x)));
        float sy = kIsSigmoid ? (1.0f / (1.0f + __expf(-zf.y))) : (zf.y / (1.0f + __expf(-zf.y)));
        a0 = fmaf(xf.x * sx, wf[i].x, a0);
        a1 = fmaf(xf.y * sy, wf[i].y, a1);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 xf = __bfloat1622float2(x1[i]);
        float2 zf = __bfloat1622float2(z1[i]);
        sq = fmaf(xf.x, xf.x, fmaf(xf.y, xf.y, sq));
        float sx = kIsSigmoid ? (1.0f / (1.0f + __expf(-zf.x))) : (zf.x / (1.0f + __expf(-zf.x)));
        float sy = kIsSigmoid ? (1.0f / (1.0f + __expf(-zf.y))) : (zf.y / (1.0f + __expf(-zf.y)));
        a0 = fmaf(xf.x * sx, wf[i + 4].x, a0);
        a1 = fmaf(xf.y * sy, wf[i + 4].y, a1);
      }

      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 2);
      sq += __shfl_xor_sync(0xffffffffu, sq, 1);
      const float rstd = rsqrtf(sq * (1.0f / 128.0f) + params.eps);

      float v = (a0 + a1) * rstd;
      v = warp::reduce_sum(v);
      if (lane == 0) smem[warp_id][m] = v;
    }
  }
  __syncthreads();

  if (tid < kMaxM) {
    if (kExactM || tid < params.M) {
      const float total = (smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid]) +
                          (smem[4][tid] + smem[5][tid] + smem[6][tid] + smem[7][tid]) +
                          (smem[8][tid] + smem[9][tid] + smem[10][tid] + smem[11][tid]);
      params.out[static_cast<int64_t>(tid) * params.N + n] = __float2bfloat16(total * row_scale);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// Fused QSA Sigmoid Gate + Row-Wise FP8 W8A16 o_proj GEMV (K == 6144).
// ============================================================================
template <int kMaxM, bool kExactM, bool kUsePDL>
__global__ __launch_bounds__(384) void rowwise_fp8_w8a16_gemv_sigmoid_mul_k6144_kernel(
    const RowwiseFp8SigmoidMulK6144Params __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t kK = 6144;
  const uint32_t n = blockIdx.x;
  if (n >= params.N) return;
  const uint32_t tid = threadIdx.x;   // 0..383
  const uint32_t warp_id = tid >> 5;  // 0..11
  const uint32_t lane = tid & 31;
  const uint32_t t_byte_off = tid << 4;

  const uint8_t* __restrict__ w_row = params.w + static_cast<int64_t>(n) * kK;
  const uint4 w_vec = sm120_ld_stream_u4(w_row + t_byte_off);
  const float row_scale = (tid < kMaxM) ? params.s[n] : 0.0f;

  float2 wf[8];
  unpack_fp8x16(w_vec, wf);

  const uint32_t head = t_byte_off / params.gate_head_dim;
  const uint32_t dim_off = t_byte_off - head * params.gate_head_dim;

  PDLWaitPrimary<kUsePDL>();

  __shared__ float smem[12][kMaxM];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    if (kExactM || static_cast<uint32_t>(m) < params.M) {
      const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * kK + t_byte_off;
      const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
      const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);

      const __nv_bfloat16* g_ptr =
          params.gate + static_cast<int64_t>(m) * params.gate_stride_m +
          static_cast<int64_t>(head) * params.gate_stride_h + dim_off;
      const uint4 g_lo = *reinterpret_cast<const uint4*>(g_ptr);
      const uint4 g_hi = *reinterpret_cast<const uint4*>(g_ptr + 8);

      const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&x_lo);
      const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&x_hi);
      const __nv_bfloat162* g0 = reinterpret_cast<const __nv_bfloat162*>(&g_lo);
      const __nv_bfloat162* g1 = reinterpret_cast<const __nv_bfloat162*>(&g_hi);

      float a0 = 0.0f;
      float a1 = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 xf = __bfloat1622float2(x0[i]);
        float2 gf = __bfloat1622float2(g0[i]);
        float sx = 1.0f / (1.0f + __expf(-gf.x));
        float sy = 1.0f / (1.0f + __expf(-gf.y));
        a0 = fmaf(xf.x * sx, wf[i].x, a0);
        a1 = fmaf(xf.y * sy, wf[i].y, a1);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 xf = __bfloat1622float2(x1[i]);
        float2 gf = __bfloat1622float2(g1[i]);
        float sx = 1.0f / (1.0f + __expf(-gf.x));
        float sy = 1.0f / (1.0f + __expf(-gf.y));
        a0 = fmaf(xf.x * sx, wf[i + 4].x, a0);
        a1 = fmaf(xf.y * sy, wf[i + 4].y, a1);
      }
      float v = warp::reduce_sum(a0 + a1);
      if (lane == 0) smem[warp_id][m] = v;
    }
  }
  __syncthreads();

  if (tid < kMaxM) {
    if (kExactM || tid < params.M) {
      const float total = (smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid]) +
                          (smem[4][tid] + smem[5][tid] + smem[6][tid] + smem[7][tid]) +
                          (smem[8][tid] + smem[9][tid] + smem[10][tid] + smem[11][tid]);
      params.out[static_cast<int64_t>(tid) * params.N + n] = __float2bfloat16(total * row_scale);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// Co-launched Row-Wise FP8 in_proj_qkvz + BF16 in_proj_ba (optional b/a split).
// Eliminates GDN alt_stream fork+join across all 36 layers with unbroken PDL!
// ============================================================================
template <int kMaxM, bool kExactM, bool kUsePDL>
__global__ __launch_bounds__(256) void rowwise_fp8_w8a16_gemv_with_bf16_aux_kernel(
    const RowwiseFp8WithBf16AuxParams __grid_constant__ params) {
  using namespace device;
  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint32_t bid = blockIdx.x;
  const uint32_t K = params.K;

  if (bid >= params.bf16_ctas) {
    const uint32_t n = (bid - params.bf16_ctas) * 8u + warp_id;
    if (n >= params.N_fp8) {
      PDLTriggerSecondary<kUsePDL>();
      return;
    }
    const uint8_t* __restrict__ w_row = params.w_fp8 + static_cast<int64_t>(n) * K;
    const uint32_t k_main = K & ~511u;
    const uint32_t lane_byte_off = lane << 4;

    float2 wf_cur[8];
    if (k_main > 0) {
      const uint4 w_vec0 = sm120_ld_stream_u4(w_row + lane_byte_off);
      unpack_fp8x16(w_vec0, wf_cur);
    }
    const float row_scale = (lane == 0) ? params.s_fp8[n] : 0.0f;

    PDLWaitPrimary<kUsePDL>();

    float acc[kMaxM];
#pragma unroll
    for (int m = 0; m < kMaxM; ++m) acc[m] = 0.0f;

    if (k_main > 0) {
      uint4 w_next{};
      for (uint32_t k = 0; k < k_main; k += 512u) {
        const uint32_t k_next = k + 512u;
        if (k_next < k_main) {
          w_next = sm120_ld_stream_u4(w_row + k_next + lane_byte_off);
        }
#pragma unroll
        for (int m = 0; m < kMaxM; ++m) {
          if (kExactM || static_cast<uint32_t>(m) < params.M) {
            const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + lane_byte_off;
            const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
            const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
            acc[m] += dot16_bf16_f2(x_lo, x_hi, wf_cur);
          }
        }
        if (k_next < k_main) {
          unpack_fp8x16(w_next, wf_cur);
        }
      }
    }

    for (uint32_t k = k_main; k < K; k += 128u) {
      const uint32_t w4 = sm120_ld_stream_u32(w_row + k + (lane << 2));
      float2 wf[2];
      wf[0] = __half22float2(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w4 & 0xFFFFu)));
      wf[1] = __half22float2(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w4 >> 16)));
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (kExactM || static_cast<uint32_t>(m) < params.M) {
          const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + (lane << 2);
          const uint2 x_raw = *reinterpret_cast<const uint2*>(x_ptr);
          acc[m] += dot4_bf16_f2(x_raw, wf);
        }
      }
    }

#pragma unroll
    for (int m = 0; m < kMaxM; ++m) {
      if (kExactM || static_cast<uint32_t>(m) < params.M) {
        acc[m] = warp::reduce_sum(acc[m]);
      }
    }
    if (lane == 0) {
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (kExactM || static_cast<uint32_t>(m) < params.M) {
          params.out_fp8[static_cast<int64_t>(m) * params.N_fp8 + n] =
              __float2bfloat16(acc[m] * row_scale);
        }
      }
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  // BF16 aux rows: 1 warp per row, 8 bf16/lane = 256 elems/iter (K % 256 == 0)
  const uint32_t ba_n = bid * 8u + warp_id;
  if (ba_n >= params.N_bf16) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }
  const __nv_bfloat16* __restrict__ w_row = params.w_bf16 + static_cast<int64_t>(ba_n) * K;
  const uint32_t lane_elem_off = lane << 3;
  uint4 wv_cur = sm120_ld_stream_u4(w_row + lane_elem_off);

  PDLWaitPrimary<kUsePDL>();

  float acc[kMaxM];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) acc[m] = 0.0f;

  uint4 wv_next{};
  for (uint32_t k = 0; k < K; k += 256u) {
    const uint32_t k_next = k + 256u;
    if (k_next < K) {
      wv_next = sm120_ld_stream_u4(w_row + k_next + lane_elem_off);
    }
#pragma unroll
    for (int m = 0; m < kMaxM; ++m) {
      if (kExactM || static_cast<uint32_t>(m) < params.M) {
        const uint4 xv = *reinterpret_cast<const uint4*>(
            params.x + static_cast<int64_t>(m) * K + k + lane_elem_off);
        acc[m] += bf16_dot8_aux(xv, wv_cur);
      }
    }
    if (k_next < K) {
      wv_cur = wv_next;
    }
  }

#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    if (kExactM || static_cast<uint32_t>(m) < params.M) {
      acc[m] = warp::reduce_sum(acc[m]);
    }
  }
  if (lane == 0) {
    const uint32_t half_n = params.N_bf16 >> 1;
    const bool use_split = (params.out_b != nullptr);
#pragma unroll
    for (int m = 0; m < kMaxM; ++m) {
      if (kExactM || static_cast<uint32_t>(m) < params.M) {
        const __nv_bfloat16 val = __float2bfloat16(acc[m]);
        if (use_split) {
          if (ba_n < half_n) {
            params.out_b[static_cast<int64_t>(m) * half_n + ba_n] = val;
          } else {
            params.out_a[static_cast<int64_t>(m) * half_n + (ba_n - half_n)] = val;
          }
        } else {
          params.out_bf16[static_cast<int64_t>(m) * params.N_bf16 + ba_n] = val;
        }
      }
    }
  }
  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct RowwiseFp8W8A16GemvKernel {
  template <int kMaxM, bool kExactM>
  static void dispatch_gemv_m(
      const RowwiseFp8GemvParams& params, int64_t mode, DLDevice dev) {
    using namespace host;
    const uint32_t N = params.N;
    if (mode == 11 && params.K == 320) {
      LaunchKernel(dim3((N + 7u) / 8u), 32, dev).enable_pdl(kUsePDL)(
          rowwise_fp8_gemv_k320_kernel<kMaxM, kExactM, kUsePDL>, params);
    } else if (mode == 10 && params.K == 640) {
      LaunchKernel(dim3((N + 3u) / 4u), 160, dev).enable_pdl(kUsePDL)(
          rowwise_fp8_gemv_k640_4row_kernel<kMaxM, kExactM, kUsePDL>, params);
    } else if (mode == 12 && params.split_k > 1 && params.partials != nullptr &&
               params.counters != nullptr) {
      LaunchKernel(dim3(N, params.split_k), 128, dev).enable_pdl(kUsePDL)(
          rowwise_fp8_gemv_splitk_kernel<kMaxM, kExactM, kUsePDL>, params);
    } else if (mode == 9 && (params.K % 512 == 0)) {
      LaunchKernel(dim3((N + 15u) / 16u), 256, dev).enable_pdl(kUsePDL)(
          rowwise_fp8_gemv_smem_multi_row_kernel<kMaxM, kExactM, 2, kUsePDL>, params);
    } else if (mode == 6 && params.K == 6144) {
      LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(
          rowwise_fp8_gemv_zeroloop_1row_kernel<kMaxM, kExactM, 12, kUsePDL>, params);
    } else if (mode == 7 && params.K == 4096) {
      LaunchKernel(dim3(N), 256, dev).enable_pdl(kUsePDL)(
          rowwise_fp8_gemv_zeroloop_1row_kernel<kMaxM, kExactM, 8, kUsePDL>, params);
    } else if (mode == 5 && params.K == 2560) {
      LaunchKernel(dim3(N), 160, dev).enable_pdl(kUsePDL)(
          rowwise_fp8_gemv_zeroloop_1row_kernel<kMaxM, kExactM, 5, kUsePDL>, params);
    } else if (mode == 1) {
      LaunchKernel(dim3(N), 128, dev).enable_pdl(kUsePDL)(
          rowwise_fp8_gemv_1row_cta_kernel<kMaxM, kExactM, kUsePDL>, params);
    } else if (mode == 2) {
      LaunchKernel(dim3((N + 1u) / 2u), 64, dev).enable_pdl(kUsePDL)(
          rowwise_fp8_gemv_warp_kernel<kMaxM, kExactM, 2, kUsePDL>, params);
    } else if (mode == 4) {
      LaunchKernel(dim3((N + 3u) / 4u), 128, dev).enable_pdl(kUsePDL)(
          rowwise_fp8_gemv_warp_kernel<kMaxM, kExactM, 4, kUsePDL>, params);
    } else {
      LaunchKernel(dim3((N + 7u) / 8u), 256, dev).enable_pdl(kUsePDL)(
          rowwise_fp8_gemv_warp_kernel<kMaxM, kExactM, 8, kUsePDL>, params);
    }
  }

  static void run_rowwise(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView s,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView partials,
      const tvm::ffi::TensorView counters,
      int64_t mode) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto N_ = SymbolicSize{"N"};
    auto K_ = SymbolicSize{"K"};
    auto P_ = SymbolicSize{"P"};
    auto C_ = SymbolicSize{"C"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, K_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({N_, K_}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w);
    TensorMatcher({N_}).with_dtype<fp32_t>().with_device(device).verify(s);
    TensorMatcher({M_, N_}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({P_}).with_dtype<fp32_t>().with_device(device).verify(partials);
    TensorMatcher({C_}).with_dtype<int32_t>().with_device(device).verify(counters);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t N = static_cast<uint32_t>(N_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());
    RuntimeCheck(K > 0 && (K % 16u == 0), "K must be a positive multiple of 16");
    RuntimeCheck(M >= 1 && M <= 16, "M must be in 1..16");

    const uint32_t partial_stride = (M <= 4) ? M : ((M <= 8) ? 8u : 16u);
    uint32_t split_k = 1u;

    auto compute_split_k = [&](uint32_t n_val, uint32_t k_val) -> uint32_t {
      uint32_t target = (1504u + n_val - 1u) / n_val;  // ~8 CTAs/SM on 188 SMs
      if (target < 2u) target = 2u;
      if (target > 8u) target = 8u;
      uint32_t max_by_k = k_val / 1024u;
      if (max_by_k < 2u) return 1u;
      if (target > max_by_k) target = max_by_k;
      // Prefer a split count dividing K/2048 so every split executes pure 16B uint4
      // loads with zero 512B 4-byte tail (e.g. K=10240 -> split_k=5 -> 2048B/split, 0 loop).
      uint32_t chosen = 0u;
      if ((k_val % 2048u) == 0) {
        const uint32_t k2048 = k_val / 2048u;
        for (uint32_t c = target; c >= 2u; --c) {
          if (k2048 >= c && (k2048 % c) == 0) {
            chosen = c;
            break;
          }
        }
      }
      if (chosen == 0u) {
        const uint32_t k512 = k_val / 512u;
        for (uint32_t c = target; c >= 2u; --c) {
          if (k512 >= c && (k512 % c) == 0) {
            chosen = c;
            break;
          }
        }
      }
      if (chosen == 0u) chosen = target;
      if (static_cast<int64_t>(n_val) > C_.unwrap() ||
          static_cast<int64_t>(n_val) * static_cast<int64_t>(chosen) * partial_stride >
              P_.unwrap()) {
        return 1u;
      }
      return chosen;
    };

    if (mode == 0) {
      if (K == 320u) {
        mode = 11;
      } else if (K == 640u) {
        mode = 10;
      } else if (N <= 1024u && K >= 4096u) {
        split_k = compute_split_k(N, K);
        mode = (split_k > 1u) ? 12 : 1;
      } else if (K == 6144u) {
        mode = (M == 1u) ? 6 : 1;
      } else if (K == 4096u) {
        mode = (M <= 4u) ? 7 : 1;
      } else if (K == 2560u) {
        if (N <= 2560u) {
          mode = 5;
        } else if (M == 1u) {
          mode = 8;
        } else if (N >= 4096u && M <= 4u) {
          mode = 4;
        } else {
          mode = (M >= 4u) ? 9 : 8;
        }
      } else if ((K % 512u == 0) && N >= 4096u && M >= 4u) {
        mode = 9;
      } else if (K < 2048u && (N % 8u == 0)) {
        mode = 8;
      } else {
        mode = 1;
      }
    } else if (mode == 12) {
      split_k = compute_split_k(N, K);
      if (split_k <= 1u) mode = 1;
    }

    const RowwiseFp8GemvParams params{
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .w = static_cast<const uint8_t*>(w.data_ptr()),
        .s = static_cast<const float*>(s.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .partials = (split_k > 1u) ? static_cast<float*>(partials.data_ptr()) : nullptr,
        .counters = (split_k > 1u) ? static_cast<int32_t*>(counters.data_ptr()) : nullptr,
        .M = M,
        .N = N,
        .K = K,
        .split_k = split_k,
    };

    const auto dev = device.unwrap();
    switch (M) {
      case 1: dispatch_gemv_m<1, true>(params, mode, dev); break;
      case 2: dispatch_gemv_m<2, true>(params, mode, dev); break;
      case 3: dispatch_gemv_m<3, true>(params, mode, dev); break;
      case 4: dispatch_gemv_m<4, true>(params, mode, dev); break;
      case 8: dispatch_gemv_m<8, true>(params, mode, dev); break;
      case 16: dispatch_gemv_m<16, true>(params, mode, dev); break;
      default:
        if (M < 8u) {
          dispatch_gemv_m<8, false>(params, mode, dev);
        } else {
          dispatch_gemv_m<16, false>(params, mode, dev);
        }
        break;
    }
  }

  template <bool kNormWIsFp32, bool kIsSigmoid>
  static void dispatch_rowwise_gated_norm_m(
      const RowwiseFp8GatedNormGemvParams& params, DLDevice dev) {
    using namespace host;
    const uint32_t N = params.N;
    switch (params.M) {
      case 1:
        LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(
            rowwise_fp8_w8a16_gemv_gated_norm_k6144_kernel<1, true, kNormWIsFp32, kIsSigmoid, kUsePDL>,
            params);
        break;
      case 2:
        LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(
            rowwise_fp8_w8a16_gemv_gated_norm_k6144_kernel<2, true, kNormWIsFp32, kIsSigmoid, kUsePDL>,
            params);
        break;
      case 3:
        LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(
            rowwise_fp8_w8a16_gemv_gated_norm_k6144_kernel<3, true, kNormWIsFp32, kIsSigmoid, kUsePDL>,
            params);
        break;
      case 4:
        LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(
            rowwise_fp8_w8a16_gemv_gated_norm_k6144_kernel<4, true, kNormWIsFp32, kIsSigmoid, kUsePDL>,
            params);
        break;
      case 8:
        LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(
            rowwise_fp8_w8a16_gemv_gated_norm_k6144_kernel<8, true, kNormWIsFp32, kIsSigmoid, kUsePDL>,
            params);
        break;
      default:
        LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(
            rowwise_fp8_w8a16_gemv_gated_norm_k6144_kernel<8, false, kNormWIsFp32, kIsSigmoid, kUsePDL>,
            params);
        break;
    }
  }

  static void run_rowwise_gated_norm_k6144(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView z,
      const tvm::ffi::TensorView norm_w,
      double eps,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView s,
      const tvm::ffi::TensorView out,
      bool is_sigmoid) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto N_ = SymbolicSize{"N"};
    auto nw_dtype = SymbolicDType{};
    nw_dtype.set_options<bf16_t, fp32_t>();
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, 6144}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({128}).with_dtype(nw_dtype).with_device(device).verify(norm_w);
    TensorMatcher({N_, 6144}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w);
    TensorMatcher({N_}).with_dtype<fp32_t>().with_device(device).verify(s);
    TensorMatcher({M_, N_}).with_dtype<bf16_t>().with_device(device).verify(out);

    RuntimeCheck(z.ndim() == 3, "z must be 3D [M, 48, 128]");
    RuntimeCheck(is_type<bf16_t>(z.dtype()), "z must be bf16");
    RuntimeCheck(
        z.device().device_type == kDLCUDA && z.device().device_id == device.unwrap().device_id,
        "z must be on same CUDA device");
    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t N = static_cast<uint32_t>(N_.unwrap());
    RuntimeCheck(M >= 1 && M <= 8, "M must be in 1..8");
    RuntimeCheck(z.size(0) == M && z.size(1) == 48 && z.size(2) == 128, "z shape must be [M, 48, 128]");
    RuntimeCheck(z.stride(2) == 1, "z must be contiguous along head_dim");
    RuntimeCheck((z.stride(0) % 8 == 0) && (z.stride(1) % 8 == 0), "z strides must be 16B aligned");

    const RowwiseFp8GatedNormGemvParams params{
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .z = static_cast<const __nv_bfloat16*>(z.data_ptr()),
        .norm_w = norm_w.data_ptr(),
        .w = static_cast<const uint8_t*>(w.data_ptr()),
        .s = static_cast<const float*>(s.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .z_stride_m = z.stride(0),
        .z_stride_h = z.stride(1),
        .eps = static_cast<float>(eps),
        .M = M,
        .N = N,
    };

    const auto dev = device.unwrap();
    if (is_type<fp32_t>(nw_dtype.unwrap())) {
      if (is_sigmoid) {
        dispatch_rowwise_gated_norm_m<true, true>(params, dev);
      } else {
        dispatch_rowwise_gated_norm_m<true, false>(params, dev);
      }
    } else {
      if (is_sigmoid) {
        dispatch_rowwise_gated_norm_m<false, true>(params, dev);
      } else {
        dispatch_rowwise_gated_norm_m<false, false>(params, dev);
      }
    }
  }

  static void run_rowwise_sigmoid_mul_k6144(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView gate,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView s,
      const tvm::ffi::TensorView out,
      int64_t gate_head_dim,
      int64_t gate_stride_m,
      int64_t gate_stride_h) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto N_ = SymbolicSize{"N"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M_, 6144}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({N_, 6144}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w);
    TensorMatcher({N_}).with_dtype<fp32_t>().with_device(device).verify(s);
    TensorMatcher({M_, N_}).with_dtype<bf16_t>().with_device(device).verify(out);
    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t N = static_cast<uint32_t>(N_.unwrap());
    RuntimeCheck(M >= 1 && M <= 8, "M must be in 1..8");
    RuntimeCheck(
        gate_head_dim > 0 && (6144 % gate_head_dim) == 0 && (gate_head_dim % 16) == 0,
        "gate_head_dim must divide 6144 and be multiple of 16");
    const RowwiseFp8SigmoidMulK6144Params params{
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const __nv_bfloat16*>(gate.data_ptr()),
        static_cast<const uint8_t*>(w.data_ptr()),
        static_cast<const float*>(s.data_ptr()),
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        M,
        N,
        static_cast<uint32_t>(gate_head_dim),
        gate_stride_m,
        gate_stride_h,
    };
    const auto dev = device.unwrap();
    switch (M) {
      case 1:
        LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(
            rowwise_fp8_w8a16_gemv_sigmoid_mul_k6144_kernel<1, true, kUsePDL>, params);
        break;
      case 2:
        LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(
            rowwise_fp8_w8a16_gemv_sigmoid_mul_k6144_kernel<2, true, kUsePDL>, params);
        break;
      case 3:
        LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(
            rowwise_fp8_w8a16_gemv_sigmoid_mul_k6144_kernel<3, true, kUsePDL>, params);
        break;
      case 4:
        LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(
            rowwise_fp8_w8a16_gemv_sigmoid_mul_k6144_kernel<4, true, kUsePDL>, params);
        break;
      case 8:
        LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(
            rowwise_fp8_w8a16_gemv_sigmoid_mul_k6144_kernel<8, true, kUsePDL>, params);
        break;
      default:
        LaunchKernel(dim3(N), 384, dev).enable_pdl(kUsePDL)(
            rowwise_fp8_w8a16_gemv_sigmoid_mul_k6144_kernel<8, false, kUsePDL>, params);
        break;
    }
  }

  static void dispatch_rowwise_aux_m(
      const RowwiseFp8WithBf16AuxParams& params, uint32_t total_ctas, DLDevice dev) {
    using namespace host;
    switch (params.M) {
      case 1:
        LaunchKernel(dim3(total_ctas), 256, dev).enable_pdl(kUsePDL)(
            rowwise_fp8_w8a16_gemv_with_bf16_aux_kernel<1, true, kUsePDL>, params);
        break;
      case 2:
        LaunchKernel(dim3(total_ctas), 256, dev).enable_pdl(kUsePDL)(
            rowwise_fp8_w8a16_gemv_with_bf16_aux_kernel<2, true, kUsePDL>, params);
        break;
      case 3:
        LaunchKernel(dim3(total_ctas), 256, dev).enable_pdl(kUsePDL)(
            rowwise_fp8_w8a16_gemv_with_bf16_aux_kernel<3, true, kUsePDL>, params);
        break;
      case 4:
        LaunchKernel(dim3(total_ctas), 256, dev).enable_pdl(kUsePDL)(
            rowwise_fp8_w8a16_gemv_with_bf16_aux_kernel<4, true, kUsePDL>, params);
        break;
      case 8:
        LaunchKernel(dim3(total_ctas), 256, dev).enable_pdl(kUsePDL)(
            rowwise_fp8_w8a16_gemv_with_bf16_aux_kernel<8, true, kUsePDL>, params);
        break;
      default:
        LaunchKernel(dim3(total_ctas), 256, dev).enable_pdl(kUsePDL)(
            rowwise_fp8_w8a16_gemv_with_bf16_aux_kernel<8, false, kUsePDL>, params);
        break;
    }
  }

  static void run_rowwise_with_bf16_aux(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w_fp8,
      const tvm::ffi::TensorView s_fp8,
      const tvm::ffi::TensorView out_fp8,
      const tvm::ffi::TensorView w_bf16,
      const tvm::ffi::TensorView out_bf16) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto Nf_ = SymbolicSize{"N_fp8"};
    auto Nb_ = SymbolicSize{"N_bf16"};
    auto K_ = SymbolicSize{"K"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, K_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({Nf_, K_}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w_fp8);
    TensorMatcher({Nf_}).with_dtype<fp32_t>().with_device(device).verify(s_fp8);
    TensorMatcher({M_, Nf_}).with_dtype<bf16_t>().with_device(device).verify(out_fp8);
    TensorMatcher({Nb_, K_}).with_dtype<bf16_t>().with_device(device).verify(w_bf16);
    TensorMatcher({M_, Nb_}).with_dtype<bf16_t>().with_device(device).verify(out_bf16);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t N_fp8 = static_cast<uint32_t>(Nf_.unwrap());
    const uint32_t N_bf16 = static_cast<uint32_t>(Nb_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());
    RuntimeCheck(M >= 1 && M <= 8, "M must be in 1..8");
    RuntimeCheck(K % 256 == 0, "K must be multiple of 256");

    const uint32_t fp8_ctas = (N_fp8 + 7u) / 8u;
    const uint32_t bf16_ctas = (N_bf16 + 7u) / 8u;
    const uint32_t total_ctas = fp8_ctas + bf16_ctas;
    const RowwiseFp8WithBf16AuxParams params{
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .w_fp8 = static_cast<const uint8_t*>(w_fp8.data_ptr()),
        .s_fp8 = static_cast<const float*>(s_fp8.data_ptr()),
        .out_fp8 = static_cast<__nv_bfloat16*>(out_fp8.data_ptr()),
        .w_bf16 = static_cast<const __nv_bfloat16*>(w_bf16.data_ptr()),
        .out_bf16 = static_cast<__nv_bfloat16*>(out_bf16.data_ptr()),
        .out_b = nullptr,
        .out_a = nullptr,
        .M = M,
        .N_fp8 = N_fp8,
        .N_bf16 = N_bf16,
        .K = K,
        .bf16_ctas = bf16_ctas,
    };
    dispatch_rowwise_aux_m(params, total_ctas, device.unwrap());
  }

  static void run_rowwise_with_bf16_aux_split(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w_fp8,
      const tvm::ffi::TensorView s_fp8,
      const tvm::ffi::TensorView out_fp8,
      const tvm::ffi::TensorView w_bf16,
      const tvm::ffi::TensorView out_b,
      const tvm::ffi::TensorView out_a) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto Nf_ = SymbolicSize{"N_fp8"};
    auto Nb_ = SymbolicSize{"N_bf16"};
    auto Nbh_ = SymbolicSize{"N_bf16_half"};
    auto K_ = SymbolicSize{"K"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, K_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({Nf_, K_}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w_fp8);
    TensorMatcher({Nf_}).with_dtype<fp32_t>().with_device(device).verify(s_fp8);
    TensorMatcher({M_, Nf_}).with_dtype<bf16_t>().with_device(device).verify(out_fp8);
    TensorMatcher({Nb_, K_}).with_dtype<bf16_t>().with_device(device).verify(w_bf16);
    TensorMatcher({M_, Nbh_}).with_dtype<bf16_t>().with_device(device).verify(out_b);
    TensorMatcher({M_, Nbh_}).with_dtype<bf16_t>().with_device(device).verify(out_a);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t N_fp8 = static_cast<uint32_t>(Nf_.unwrap());
    const uint32_t N_bf16 = static_cast<uint32_t>(Nb_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());
    RuntimeCheck(M >= 1 && M <= 8, "M must be in 1..8");
    RuntimeCheck(K % 256 == 0, "K must be multiple of 256");
    RuntimeCheck(N_bf16 % 2 == 0 && Nbh_.unwrap() == N_bf16 / 2, "out_b/out_a cols must equal N_bf16/2");

    const uint32_t fp8_ctas = (N_fp8 + 7u) / 8u;
    const uint32_t bf16_ctas = (N_bf16 + 7u) / 8u;
    const uint32_t total_ctas = fp8_ctas + bf16_ctas;
    const RowwiseFp8WithBf16AuxParams params{
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .w_fp8 = static_cast<const uint8_t*>(w_fp8.data_ptr()),
        .s_fp8 = static_cast<const float*>(s_fp8.data_ptr()),
        .out_fp8 = static_cast<__nv_bfloat16*>(out_fp8.data_ptr()),
        .w_bf16 = static_cast<const __nv_bfloat16*>(w_bf16.data_ptr()),
        .out_bf16 = nullptr,
        .out_b = static_cast<__nv_bfloat16*>(out_b.data_ptr()),
        .out_a = static_cast<__nv_bfloat16*>(out_a.data_ptr()),
        .M = M,
        .N_fp8 = N_fp8,
        .N_bf16 = N_bf16,
        .K = K,
        .bf16_ctas = bf16_ctas,
    };
    dispatch_rowwise_aux_m(params, total_ctas, device.unwrap());
  }
};

}  // namespace sglang
