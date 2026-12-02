#pragma once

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

struct Mxfp8W8A16GemvSiluParams {
  const __nv_bfloat16* __restrict__ x;  // [M, K] BF16
  const uint8_t* __restrict__ w;        // [2 * N_half, K] float8_e4m3fn (gate = 0..N_half-1, up = N_half..2*N_half-1)
  const uint8_t* __restrict__ s;        // [2 * N_half, K / 32] uint8 UE8M0
  __nv_bfloat16* __restrict__ out;      // [M, N_half] BF16
  uint32_t M;
  uint32_t N_half;
  uint32_t K;
};

namespace mxfp8_gemv_silu {

SGL_DEVICE __half2 cvt_e4m3x2_to_f16x2(uint16_t raw) {
  uint32_t out_bits;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out_bits) : "h"(raw));
  return *reinterpret_cast<__half2*>(&out_bits);
}

SGL_DEVICE float ue8m0_to_fp32(uint8_t e) {
  uint32_t bits = static_cast<uint32_t>(e) << 23;
  return __uint_as_float(bits);
}

SGL_DEVICE void unpack_fp8x16_to_f2(const uint4 w_vec, float2 wf[8]) {
  const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&w_vec);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    wf[i] = __half22float2(cvt_e4m3x2_to_f16x2(w16[i]));
  }
}

SGL_DEVICE void unpack_fp8x4_to_f2(const uint32_t w4, float2 wf[2]) {
  wf[0] = __half22float2(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w4 & 0xFFFFu)));
  wf[1] = __half22float2(cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(w4 >> 16)));
}

// Compute dot of 16 BF16 activations against BOTH gate and up 16-element FP8 chunks,
// loading and converting BF16 -> FP32 activations only once.
SGL_DEVICE void dot16_bf16_dual_f2(
    const uint4 x_lo,
    const uint4 x_hi,
    const float2 wg[8],
    const float2 wu[8],
    float& dot_g,
    float& dot_u) {
  const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&x_lo);
  const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&x_hi);
  float ag = 0.0f;
  float au = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 xf = __bfloat1622float2(x0[i]);
    ag = fmaf(xf.x, wg[i].x, ag);
    ag = fmaf(xf.y, wg[i].y, ag);
    au = fmaf(xf.x, wu[i].x, au);
    au = fmaf(xf.y, wu[i].y, au);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 xf = __bfloat1622float2(x1[i]);
    ag = fmaf(xf.x, wg[i + 4].x, ag);
    ag = fmaf(xf.y, wg[i + 4].y, ag);
    au = fmaf(xf.x, wu[i + 4].x, au);
    au = fmaf(xf.y, wu[i + 4].y, au);
  }
  dot_g = ag;
  dot_u = au;
}

SGL_DEVICE void dot4_bf16_dual_f2(
    const uint2 x_raw,
    const float2 wg[2],
    const float2 wu[2],
    float& dot_g,
    float& dot_u) {
  const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&x_raw);
  const float2 xf0 = __bfloat1622float2(x0[0]);
  const float2 xf1 = __bfloat1622float2(x0[1]);
  float ag = xf0.x * wg[0].x;
  ag = fmaf(xf0.y, wg[0].y, ag);
  ag = fmaf(xf1.x, wg[1].x, ag);
  ag = fmaf(xf1.y, wg[1].y, ag);
  float au = xf0.x * wu[0].x;
  au = fmaf(xf0.y, wu[0].y, au);
  au = fmaf(xf1.x, wu[1].x, au);
  au = fmaf(xf1.y, wu[1].y, au);
  dot_g = ag;
  dot_u = au;
}

SGL_DEVICE float silu_f32(float v) {
  return v / (1.0f + __expf(-v));
}

// Specialized zero-K-loop kernel for K == 2560 (e.g., Qwen3.8 shared_expert):
// 1 CTA per output column n in 0..N_half-1 (640 CTAs @ N_half=640).
// 160 threads (5 warps) * 16 bytes = 2560 bytes -> EXACTLY ONE K-STEP!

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

// Static weights + scales are prefetched and unpacked BEFORE PDLWaitPrimary
// so HBM weight fetch overlaps with the preceding kernel's epilogue.
template <int kM, bool kUsePDL>
__global__ __launch_bounds__(160) void mxfp8_w8a16_gemv_silu_k2560_kernel(
    const Mxfp8W8A16GemvSiluParams __grid_constant__ params) {
  using namespace device;
  const uint32_t n = blockIdx.x;
  if (n >= params.N_half) return;

  const uint32_t tid = threadIdx.x;  // 0..159
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  constexpr uint32_t kK = 2560;
  constexpr uint32_t kKScales = kK >> 5;  // 80
  const uint32_t t_byte_off = tid << 4;   // tid * 16
  const uint32_t t_blk_off = tid >> 1;    // tid / 2 (2 threads share 1 32-elem MXFP8 block)

  const int64_t row_g = static_cast<int64_t>(n);
  const int64_t row_u = static_cast<int64_t>(n + params.N_half);

  // Prefetch static gate + up weights and UE8M0 scales before waiting on primary activations.
  const uint4 wg_vec = sm120_ld_stream_u4(params.w + row_g * kK + t_byte_off);
  const uint8_t sg_u8 = __ldg(params.s + row_g * kKScales + t_blk_off);
  const uint4 wu_vec = sm120_ld_stream_u4(params.w + row_u * kK + t_byte_off);
  const uint8_t su_u8 = __ldg(params.s + row_u * kKScales + t_blk_off);

  const float scale_g = ue8m0_to_fp32(sg_u8);
  const float scale_u = ue8m0_to_fp32(su_u8);

  float2 wg_f[8];
  float2 wu_f[8];
  unpack_fp8x16_to_f2(wg_vec, wg_f);
  unpack_fp8x16_to_f2(wu_vec, wu_f);

  PDLWaitPrimary<kUsePDL>();

  float acc_g[kM];
  float acc_u[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * kK + t_byte_off;
    const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
    const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
    float dg, du;
    dot16_bf16_dual_f2(x_lo, x_hi, wg_f, wu_f, dg, du);
    acc_g[m] = dg * scale_g;
    acc_u[m] = du * scale_u;
  }

  __shared__ float smem_g[5][kM];
  __shared__ float smem_u[5][kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const float vg = warp::reduce_sum(acc_g[m]);
    const float vu = warp::reduce_sum(acc_u[m]);
    if (lane == 0) {
      smem_g[warp_id][m] = vg;
      smem_u[warp_id][m] = vu;
    }
  }
  __syncthreads();

  if (tid < kM) {
    const float g = smem_g[0][tid] + smem_g[1][tid] + smem_g[2][tid] + smem_g[3][tid] + smem_g[4][tid];
    const float u = smem_u[0][tid] + smem_u[1][tid] + smem_u[2][tid] + smem_u[3][tid] + smem_u[4][tid];
    params.out[static_cast<int64_t>(tid) * params.N_half + n] = __float2bfloat16(silu_f32(g) * u);
  }

  PDLTriggerSecondary<kUsePDL>();
}

// General fallback kernel for any K % 128 == 0:
// 1 CTA per output column n in 0..N_half-1, 128 threads (4 warps).
// Main loop: k += 2048 (128 * 16B), mid tail: k += 512 (128 * 4B), small tail: k += 128 (warp 0).
template <int kM, bool kUsePDL>
__global__ __launch_bounds__(128) void mxfp8_w8a16_gemv_silu_general_kernel(
    const Mxfp8W8A16GemvSiluParams __grid_constant__ params) {
  using namespace device;
  const uint32_t n = blockIdx.x;
  if (n >= params.N_half) return;

  const uint32_t tid = threadIdx.x;  // 0..127
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  PDLWaitPrimary<kUsePDL>();

  const uint32_t K = params.K;
  const uint32_t K_scales = K >> 5;
  const int64_t row_g = static_cast<int64_t>(n);
  const int64_t row_u = static_cast<int64_t>(n + params.N_half);

  const uint8_t* __restrict__ wg_row = params.w + row_g * K;
  const uint8_t* __restrict__ sg_row = params.s + row_g * K_scales;
  const uint8_t* __restrict__ wu_row = params.w + row_u * K;
  const uint8_t* __restrict__ su_row = params.s + row_u * K_scales;

  float acc_g[kM];
  float acc_u[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    acc_g[m] = 0.0f;
    acc_u[m] = 0.0f;
  }

  // Main loop: 128 threads * 16 bytes = 2048 elements per iteration (64 MXFP8 blocks)
  constexpr uint32_t kStep = 2048;
  const uint32_t k_main = (K / kStep) * kStep;
  const uint32_t t_byte_off = tid << 4;
  const uint32_t t_blk_off = tid >> 1;

  for (uint32_t k = 0; k < k_main; k += kStep) {
    const uint4 wg_vec = sm120_ld_stream_u4(wg_row + k + t_byte_off);
    const uint8_t sg_u8 = __ldg(sg_row + (k >> 5) + t_blk_off);
    const uint4 wu_vec = sm120_ld_stream_u4(wu_row + k + t_byte_off);
    const uint8_t su_u8 = __ldg(su_row + (k >> 5) + t_blk_off);

    const float scale_g = ue8m0_to_fp32(sg_u8);
    const float scale_u = ue8m0_to_fp32(su_u8);

    float2 wg_f[8];
    float2 wu_f[8];
    unpack_fp8x16_to_f2(wg_vec, wg_f);
    unpack_fp8x16_to_f2(wu_vec, wu_f);

#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + t_byte_off;
      const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
      const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
      float dg, du;
      dot16_bf16_dual_f2(x_lo, x_hi, wg_f, wu_f, dg, du);
      acc_g[m] = fmaf(dg, scale_g, acc_g[m]);
      acc_u[m] = fmaf(du, scale_u, acc_u[m]);
    }
  }

  // Mid tail: 128 threads * 4 bytes = 512 elements per iteration (16 MXFP8 blocks)
  const uint32_t k_rem512 = K & ~511u;
  for (uint32_t k = k_main; k < k_rem512; k += 512) {
    const uint32_t wg4 = __ldg(reinterpret_cast<const uint32_t*>(wg_row + k + (tid << 2)));
    const uint8_t sg_u8 = __ldg(sg_row + (k >> 5) + (tid >> 3));
    const uint32_t wu4 = __ldg(reinterpret_cast<const uint32_t*>(wu_row + k + (tid << 2)));
    const uint8_t su_u8 = __ldg(su_row + (k >> 5) + (tid >> 3));

    const float scale_g = ue8m0_to_fp32(sg_u8);
    const float scale_u = ue8m0_to_fp32(su_u8);

    float2 wg_f[2];
    float2 wu_f[2];
    unpack_fp8x4_to_f2(wg4, wg_f);
    unpack_fp8x4_to_f2(wu4, wu_f);

#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + (tid << 2);
      const uint2 x_raw = *reinterpret_cast<const uint2*>(x_ptr);
      float dg, du;
      dot4_bf16_dual_f2(x_raw, wg_f, wu_f, dg, du);
      acc_g[m] = fmaf(dg, scale_g, acc_g[m]);
      acc_u[m] = fmaf(du, scale_u, acc_u[m]);
    }
  }

  // Small tail (< 512, multiple of 128): warp 0 handles 32 lanes * 4 bytes = 128 elements
  if (warp_id == 0) {
    for (uint32_t k = k_rem512; k < K; k += 128) {
      const uint32_t wg4 = __ldg(reinterpret_cast<const uint32_t*>(wg_row + k + (lane << 2)));
      const uint8_t sg_u8 = __ldg(sg_row + (k >> 5) + (lane >> 3));
      const uint32_t wu4 = __ldg(reinterpret_cast<const uint32_t*>(wu_row + k + (lane << 2)));
      const uint8_t su_u8 = __ldg(su_row + (k >> 5) + (lane >> 3));

      const float scale_g = ue8m0_to_fp32(sg_u8);
      const float scale_u = ue8m0_to_fp32(su_u8);

      float2 wg_f[2];
      float2 wu_f[2];
      unpack_fp8x4_to_f2(wg4, wg_f);
      unpack_fp8x4_to_f2(wu4, wu_f);

#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + (lane << 2);
        const uint2 x_raw = *reinterpret_cast<const uint2*>(x_ptr);
        float dg, du;
        dot4_bf16_dual_f2(x_raw, wg_f, wu_f, dg, du);
        acc_g[m] = fmaf(dg, scale_g, acc_g[m]);
        acc_u[m] = fmaf(du, scale_u, acc_u[m]);
      }
    }
  }

  __shared__ float smem_g[4][kM];
  __shared__ float smem_u[4][kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const float vg = warp::reduce_sum(acc_g[m]);
    const float vu = warp::reduce_sum(acc_u[m]);
    if (lane == 0) {
      smem_g[warp_id][m] = vg;
      smem_u[warp_id][m] = vu;
    }
  }
  __syncthreads();

  if (tid < kM) {
    const float g = smem_g[0][tid] + smem_g[1][tid] + smem_g[2][tid] + smem_g[3][tid];
    const float u = smem_u[0][tid] + smem_u[1][tid] + smem_u[2][tid] + smem_u[3][tid];
    params.out[static_cast<int64_t>(tid) * params.N_half + n] = __float2bfloat16(silu_f32(g) * u);
  }

  PDLTriggerSecondary<kUsePDL>();
}

}  // namespace mxfp8_gemv_silu

template <bool kUsePDL>
struct Mxfp8W8A16GemvSiluKernel {
  template <int kM>
  static void dispatch_m(const Mxfp8W8A16GemvSiluParams& params, DLDevice dev) {
    using namespace host;
    if (params.K == 2560) {
      LaunchKernel(dim3(params.N_half), 160, dev).enable_pdl(kUsePDL)(
          mxfp8_gemv_silu::mxfp8_w8a16_gemv_silu_k2560_kernel<kM, kUsePDL>, params);
    } else {
      LaunchKernel(dim3(params.N_half), 128, dev).enable_pdl(kUsePDL)(
          mxfp8_gemv_silu::mxfp8_w8a16_gemv_silu_general_kernel<kM, kUsePDL>, params);
    }
  }

  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView s,
      const tvm::ffi::TensorView out) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto N_full_ = SymbolicSize{"N_full"};
    auto N_half_ = SymbolicSize{"N_half"};
    auto K_ = SymbolicSize{"K"};
    auto Ks_ = SymbolicSize{"Ks"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, K_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({N_full_, K_}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w);
    TensorMatcher({N_full_, Ks_}).with_dtype<uint8_t>().with_device(device).verify(s);
    TensorMatcher({M_, N_half_}).with_dtype<bf16_t>().with_device(device).verify(out);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t N_full = static_cast<uint32_t>(N_full_.unwrap());
    const uint32_t N_half = static_cast<uint32_t>(N_half_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());

    RuntimeCheck(N_full == 2 * N_half && N_half > 0, "w rows must equal 2 * out cols and be positive");
    RuntimeCheck(K % 128 == 0 && K > 0, "K must be a positive multiple of 128");
    RuntimeCheck(Ks_.unwrap() == K / 32, "scale cols must equal K / 32");
    RuntimeCheck(M >= 1 && M <= 8, "M must be in 1..8");

    const Mxfp8W8A16GemvSiluParams params{
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .w = static_cast<const uint8_t*>(w.data_ptr()),
        .s = static_cast<const uint8_t*>(s.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .M = M,
        .N_half = N_half,
        .K = K,
    };

    const auto dev = device.unwrap();
    switch (M) {
      case 1: dispatch_m<1>(params, dev); break;
      case 2: dispatch_m<2>(params, dev); break;
      case 3: dispatch_m<3>(params, dev); break;
      case 4: dispatch_m<4>(params, dev); break;
      case 5: dispatch_m<5>(params, dev); break;
      case 6: dispatch_m<6>(params, dev); break;
      case 7: dispatch_m<7>(params, dev); break;
      case 8: dispatch_m<8>(params, dev); break;
    }
  }
};

// ============================================================================
// B3: Row-Wise FP8 Fused gate_up + SiLU(gate) * up GEMV (SM120 Blackwell)
// Weight: [2 * N_half, K] float8_e4m3fn contiguous (gate = [0..N_half-1], up = [N_half..2*N_half-1]).
// Scale: [2 * N_half] float32 per-output-row.
// Activation: [M, K] BF16 (M in 1..16), Output: [M, N_half] BF16.
// ============================================================================

struct RowwiseFp8W8A16GemvSiluParams {
  const __nv_bfloat16* __restrict__ x;  // [M, K] BF16
  const uint8_t* __restrict__ w;        // [2 * N_half, K] float8_e4m3fn
  const float* __restrict__ s;          // [2 * N_half] FP32 per-row scale
  __nv_bfloat16* __restrict__ out;      // [M, N_half] BF16
  uint32_t M;
  uint32_t N_half;
  uint32_t K;
};

namespace mxfp8_gemv_silu {

// Specialized zero-K-loop kernel for K == 2560 (Qwen3.8 shared_expert: 1280 x 2560 -> 640):
// 640 CTAs x 160 threads (5 warps * 32 * 16B = 2560B = 1 K-step).
// Immediate per-m warp reduction into smem keeps register pressure minimal through M=16.
template <int kMaxM, bool kExactM, bool kUsePDL>
__global__ __launch_bounds__(160) void rowwise_fp8_w8a16_gemv_silu_k2560_kernel(
    const RowwiseFp8W8A16GemvSiluParams __grid_constant__ params) {
  using namespace device;
  const uint32_t n = blockIdx.x;
  if (n >= params.N_half) return;

  const uint32_t tid = threadIdx.x;  // 0..159
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  constexpr uint32_t kK = 2560u;
  const uint32_t t_byte_off = tid << 4;
  const int64_t row_g = static_cast<int64_t>(n);
  const int64_t row_u = static_cast<int64_t>(n + params.N_half);

  // Prefetch static gate + up weights and per-row FP32 scales BEFORE PDLWaitPrimary.
  const uint4 wg_vec = sm120_ld_stream_u4(params.w + row_g * kK + t_byte_off);
  const uint4 wu_vec = sm120_ld_stream_u4(params.w + row_u * kK + t_byte_off);
  const float scale_g = (tid < kMaxM) ? params.s[row_g] : 0.0f;
  const float scale_u = (tid < kMaxM) ? params.s[row_u] : 0.0f;

  float2 wg_f[8];
  float2 wu_f[8];
  unpack_fp8x16_to_f2(wg_vec, wg_f);
  unpack_fp8x16_to_f2(wu_vec, wu_f);

  PDLWaitPrimary<kUsePDL>();

  __shared__ float smem_g[5][kMaxM];
  __shared__ float smem_u[5][kMaxM];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    if (kExactM || static_cast<uint32_t>(m) < params.M) {
      const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * kK + t_byte_off;
      const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
      const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
      float dg, du;
      dot16_bf16_dual_f2(x_lo, x_hi, wg_f, wu_f, dg, du);
      dg = warp::reduce_sum(dg);
      du = warp::reduce_sum(du);
      if (lane == 0) {
        smem_g[warp_id][m] = dg;
        smem_u[warp_id][m] = du;
      }
    }
  }
  __syncthreads();

  if (tid < kMaxM) {
    if (kExactM || tid < params.M) {
      const float g =
          (smem_g[0][tid] + smem_g[1][tid] + smem_g[2][tid] + smem_g[3][tid] + smem_g[4][tid]) *
          scale_g;
      const float u =
          (smem_u[0][tid] + smem_u[1][tid] + smem_u[2][tid] + smem_u[3][tid] + smem_u[4][tid]) *
          scale_u;
      params.out[static_cast<int64_t>(tid) * params.N_half + n] =
          __float2bfloat16(silu_f32(g) * u);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// General row-wise FP8 gate_up + SiLU kernel for any K > 0, K % 16 == 0, M in 1..16.
template <int kMaxM, bool kExactM, bool kUsePDL>
__global__ __launch_bounds__(128) void rowwise_fp8_w8a16_gemv_silu_general_kernel(
    const RowwiseFp8W8A16GemvSiluParams __grid_constant__ params) {
  using namespace device;
  const uint32_t n = blockIdx.x;
  if (n >= params.N_half) return;

  const uint32_t tid = threadIdx.x;  // 0..127
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  const uint32_t K = params.K;
  const int64_t row_g = static_cast<int64_t>(n);
  const int64_t row_u = static_cast<int64_t>(n + params.N_half);
  const uint8_t* __restrict__ wg_row = params.w + row_g * K;
  const uint8_t* __restrict__ wu_row = params.w + row_u * K;

  constexpr uint32_t kStep = 2048u;
  const uint32_t k_main = (K / kStep) * kStep;
  const uint32_t t_byte_off = tid << 4;

  float2 wg_cur[8];
  float2 wu_cur[8];
  if (k_main > 0) {
    const uint4 wg0 = sm120_ld_stream_u4(wg_row + t_byte_off);
    const uint4 wu0 = sm120_ld_stream_u4(wu_row + t_byte_off);
    unpack_fp8x16_to_f2(wg0, wg_cur);
    unpack_fp8x16_to_f2(wu0, wu_cur);
  }
  const float scale_g = (tid < kMaxM) ? params.s[row_g] : 0.0f;
  const float scale_u = (tid < kMaxM) ? params.s[row_u] : 0.0f;

  PDLWaitPrimary<kUsePDL>();

  float acc_g[kMaxM];
  float acc_u[kMaxM];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    acc_g[m] = 0.0f;
    acc_u[m] = 0.0f;
  }

  if (k_main > 0) {
    uint4 wg_next{}, wu_next{};
    for (uint32_t k = 0; k < k_main; k += kStep) {
      const uint32_t k_next = k + kStep;
      if (k_next < k_main) {
        wg_next = sm120_ld_stream_u4(wg_row + k_next + t_byte_off);
        wu_next = sm120_ld_stream_u4(wu_row + k_next + t_byte_off);
      }
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (kExactM || static_cast<uint32_t>(m) < params.M) {
          const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + t_byte_off;
          const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
          const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
          float dg, du;
          dot16_bf16_dual_f2(x_lo, x_hi, wg_cur, wu_cur, dg, du);
          acc_g[m] += dg;
          acc_u[m] += du;
        }
      }
      if (k_next < k_main) {
        unpack_fp8x16_to_f2(wg_next, wg_cur);
        unpack_fp8x16_to_f2(wu_next, wu_cur);
      }
    }
  }

  const uint32_t k_rem512 = K & ~511u;
  for (uint32_t k = k_main; k < k_rem512; k += 512u) {
    const uint32_t wg4 = sm120_ld_stream_u32(wg_row + k + (tid << 2));
    const uint32_t wu4 = sm120_ld_stream_u32(wu_row + k + (tid << 2));
    float2 wg_f[2], wu_f[2];
    unpack_fp8x4_to_f2(wg4, wg_f);
    unpack_fp8x4_to_f2(wu4, wu_f);
#pragma unroll
    for (int m = 0; m < kMaxM; ++m) {
      if (kExactM || static_cast<uint32_t>(m) < params.M) {
        const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + (tid << 2);
        const uint2 x_raw = *reinterpret_cast<const uint2*>(x_ptr);
        float dg, du;
        dot4_bf16_dual_f2(x_raw, wg_f, wu_f, dg, du);
        acc_g[m] += dg;
        acc_u[m] += du;
      }
    }
  }

  const uint32_t k_rem128 = K & ~127u;
  if (warp_id == 0) {
    for (uint32_t k = k_rem512; k < k_rem128; k += 128u) {
      const uint32_t wg4 = sm120_ld_stream_u32(wg_row + k + (lane << 2));
      const uint32_t wu4 = sm120_ld_stream_u32(wu_row + k + (lane << 2));
      float2 wg_f[2], wu_f[2];
      unpack_fp8x4_to_f2(wg4, wg_f);
      unpack_fp8x4_to_f2(wu4, wu_f);
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (kExactM || static_cast<uint32_t>(m) < params.M) {
          const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + k + (lane << 2);
          const uint2 x_raw = *reinterpret_cast<const uint2*>(x_ptr);
          float dg, du;
          dot4_bf16_dual_f2(x_raw, wg_f, wu_f, dg, du);
          acc_g[m] += dg;
          acc_u[m] += du;
        }
      }
    }
    if (k_rem128 < K) {
      const uint32_t off = k_rem128 + (lane << 4);
      if (off < K) {
        const uint4 wgv = sm120_ld_stream_u4(wg_row + off);
        const uint4 wuv = sm120_ld_stream_u4(wu_row + off);
        float2 wg_f[8], wu_f[8];
        unpack_fp8x16_to_f2(wgv, wg_f);
        unpack_fp8x16_to_f2(wuv, wu_f);
#pragma unroll
        for (int m = 0; m < kMaxM; ++m) {
          if (kExactM || static_cast<uint32_t>(m) < params.M) {
            const __nv_bfloat16* x_ptr = params.x + static_cast<int64_t>(m) * K + off;
            const uint4 x_lo = *reinterpret_cast<const uint4*>(x_ptr);
            const uint4 x_hi = *reinterpret_cast<const uint4*>(x_ptr + 8);
            float dg, du;
            dot16_bf16_dual_f2(x_lo, x_hi, wg_f, wu_f, dg, du);
            acc_g[m] += dg;
            acc_u[m] += du;
          }
        }
      }
    }
  }

  __shared__ float smem_g[4][kMaxM];
  __shared__ float smem_u[4][kMaxM];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    if (kExactM || static_cast<uint32_t>(m) < params.M) {
      const float vg = warp::reduce_sum(acc_g[m]);
      const float vu = warp::reduce_sum(acc_u[m]);
      if (lane == 0) {
        smem_g[warp_id][m] = vg;
        smem_u[warp_id][m] = vu;
      }
    }
  }
  __syncthreads();

  if (tid < kMaxM) {
    if (kExactM || tid < params.M) {
      const float g =
          (smem_g[0][tid] + smem_g[1][tid] + smem_g[2][tid] + smem_g[3][tid]) * scale_g;
      const float u =
          (smem_u[0][tid] + smem_u[1][tid] + smem_u[2][tid] + smem_u[3][tid]) * scale_u;
      params.out[static_cast<int64_t>(tid) * params.N_half + n] =
          __float2bfloat16(silu_f32(g) * u);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

}  // namespace mxfp8_gemv_silu

template <bool kUsePDL>
struct RowwiseFp8W8A16GemvSiluKernel {
  template <int kMaxM, bool kExactM>
  static void dispatch_m(const RowwiseFp8W8A16GemvSiluParams& params, DLDevice dev) {
    using namespace host;
    if (params.K == 2560u) {
      LaunchKernel(dim3(params.N_half), 160, dev).enable_pdl(kUsePDL)(
          mxfp8_gemv_silu::rowwise_fp8_w8a16_gemv_silu_k2560_kernel<kMaxM, kExactM, kUsePDL>,
          params);
    } else {
      LaunchKernel(dim3(params.N_half), 128, dev).enable_pdl(kUsePDL)(
          mxfp8_gemv_silu::rowwise_fp8_w8a16_gemv_silu_general_kernel<kMaxM, kExactM, kUsePDL>,
          params);
    }
  }

  static void run_rowwise(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView s,
      const tvm::ffi::TensorView out) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto N_full_ = SymbolicSize{"N_full"};
    auto N_half_ = SymbolicSize{"N_half"};
    auto K_ = SymbolicSize{"K"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, K_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({N_full_, K_}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w);
    TensorMatcher({N_full_}).with_dtype<fp32_t>().with_device(device).verify(s);
    TensorMatcher({M_, N_half_}).with_dtype<bf16_t>().with_device(device).verify(out);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t N_full = static_cast<uint32_t>(N_full_.unwrap());
    const uint32_t N_half = static_cast<uint32_t>(N_half_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());

    RuntimeCheck(
        N_full == 2 * N_half && N_half > 0, "w rows must equal 2 * out cols and be positive");
    RuntimeCheck(K > 0 && (K % 16u == 0), "K must be a positive multiple of 16");
    RuntimeCheck(M >= 1 && M <= 16, "M must be in 1..16");

    const RowwiseFp8W8A16GemvSiluParams params{
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .w = static_cast<const uint8_t*>(w.data_ptr()),
        .s = static_cast<const float*>(s.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .M = M,
        .N_half = N_half,
        .K = K,
    };

    const auto dev = device.unwrap();
    switch (M) {
      case 1: dispatch_m<1, true>(params, dev); break;
      case 2: dispatch_m<2, true>(params, dev); break;
      case 3: dispatch_m<3, true>(params, dev); break;
      case 4: dispatch_m<4, true>(params, dev); break;
      case 8: dispatch_m<8, true>(params, dev); break;
      case 16: dispatch_m<16, true>(params, dev); break;
      default:
        if (M < 8u) {
          dispatch_m<8, false>(params, dev);
        } else {
          dispatch_m<16, false>(params, dev);
        }
        break;
    }
  }
};

}  // namespace sglang
