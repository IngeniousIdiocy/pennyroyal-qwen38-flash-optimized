#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cstdint>

namespace sglang {

struct Bf16GemvParams {
  const __nv_bfloat16* __restrict__ x;  // [M, K]
  const __nv_bfloat16* __restrict__ w;  // [N, K]
  __nv_bfloat16* __restrict__ out;      // [M, N]
  uint32_t M;
  uint32_t N;
  uint32_t K;
};

SGL_DEVICE float bf16_dot8(const uint4 x_vec, const uint4 w_vec) {
  const __nv_bfloat162* xv = reinterpret_cast<const __nv_bfloat162*>(&x_vec);
  const __nv_bfloat162* wv = reinterpret_cast<const __nv_bfloat162*>(&w_vec);
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 xf = __bfloat1622float2(xv[i]);
    float2 wf = __bfloat1622float2(wv[i]);
    acc = fmaf(xf.x, wf.x, acc);
    acc = fmaf(xf.y, wf.y, acc);
  }
  return acc;
}

// Mode 1: 1 row per CTA, 160 threads (5 warps), specialized for K % 1280 == 0.
// Prefetches k=0 static weight with plain load BEFORE PDLWaitPrimary; plain x loads AFTER!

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

template <int kM, bool kUsePDL>
__global__ __launch_bounds__(160) void bf16_gemv_1row_160_kernel(
    const Bf16GemvParams __grid_constant__ params) {
  using namespace device;
  const uint32_t n = blockIdx.x;
  if (n >= params.N) return;
  const uint32_t tid = threadIdx.x;  // 0..159
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  const uint32_t K = params.K;
  const __nv_bfloat16* __restrict__ w_row = params.w + static_cast<int64_t>(n) * K;
  const uint32_t t_elem_off = tid << 3;  // tid * 8 bf16 = 16 bytes

  // Pre-PDL static weight prefetch (plain load pinned above ACQBULK).
  const uint4 w_vec0 = sm120_ld_stream_u4(w_row + t_elem_off);

  PDLWaitPrimary<kUsePDL>();

  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const uint4 x_vec = *reinterpret_cast<const uint4*>(
        params.x + static_cast<int64_t>(m) * K + t_elem_off);
    acc[m] = bf16_dot8(x_vec, w_vec0);
  }

  for (uint32_t k = 1280; k < K; k += 1280) {
    const uint4 w_vec = sm120_ld_stream_u4(w_row + k + t_elem_off);
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const uint4 x_vec = *reinterpret_cast<const uint4*>(
          params.x + static_cast<int64_t>(m) * K + k + t_elem_off);
      acc[m] += bf16_dot8(x_vec, w_vec);
    }
  }

  __shared__ float smem[5][kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    float v = warp::reduce_sum(acc[m]);
    if (lane == 0) smem[warp_id][m] = v;
  }
  __syncthreads();

  if (tid < kM) {
    float total = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid] + smem[4][tid];
    params.out[static_cast<int64_t>(tid) * params.N + n] = __float2bfloat16(total);
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Mode 2: 1 row per CTA, 128 threads (4 warps), general K % 256 == 0.
// Prefetches k=0 static weight BEFORE PDLWaitPrimary; plain x loads AFTER.
template <int kM, bool kUsePDL>
__global__ __launch_bounds__(128) void bf16_gemv_1row_128_kernel(
    const Bf16GemvParams __grid_constant__ params) {
  using namespace device;
  const uint32_t n = blockIdx.x;
  if (n >= params.N) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  const uint32_t K = params.K;
  const __nv_bfloat16* __restrict__ w_row = params.w + static_cast<int64_t>(n) * K;
  const uint32_t k_main = K & ~1023u;
  const uint32_t t_elem_off = tid << 3;

  uint4 w_vec0{};
  if (k_main > 0) {
    w_vec0 = *reinterpret_cast<const uint4*>(w_row + t_elem_off);
  }

  PDLWaitPrimary<kUsePDL>();

  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = 0.0f;

  if (k_main > 0) {
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const uint4 x_vec = *reinterpret_cast<const uint4*>(
          params.x + static_cast<int64_t>(m) * K + t_elem_off);
      acc[m] += bf16_dot8(x_vec, w_vec0);
    }
    for (uint32_t k = 1024; k < k_main; k += 1024) {
      const uint4 w_vec = sm120_ld_stream_u4(w_row + k + t_elem_off);
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const uint4 x_vec = *reinterpret_cast<const uint4*>(
            params.x + static_cast<int64_t>(m) * K + k + t_elem_off);
        acc[m] += bf16_dot8(x_vec, w_vec);
      }
    }
  }
  for (uint32_t k = k_main; k < K; k += 128) {
    if (tid < 16) {
      const uint4 w_vec = sm120_ld_stream_u4(w_row + k + t_elem_off);
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const uint4 x_vec = *reinterpret_cast<const uint4*>(
            params.x + static_cast<int64_t>(m) * K + k + t_elem_off);
        acc[m] += bf16_dot8(x_vec, w_vec);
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
    params.out[static_cast<int64_t>(tid) * params.N + n] = __float2bfloat16(total);
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Mode 3: K == 2560, small N (< 512), 1 row/CTA, 320 threads (10 warps, ZERO K-loop!).
// Static w prefetched BEFORE PDLWaitPrimary; plain x loads AFTER.
template <int kM, bool kUsePDL>
__global__ __launch_bounds__(320) void bf16_gemv_k2560_1row_320_kernel(
    const Bf16GemvParams __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t K = 2560;
  const uint32_t n = blockIdx.x;
  if (n >= params.N) return;
  const uint32_t tid = threadIdx.x;  // 0..319
  const uint32_t warp_id = tid >> 5; // 0..9
  const uint32_t lane = tid & 31;
  const uint32_t t_elem_off = tid << 3;

  const __nv_bfloat16* __restrict__ w_row = params.w + static_cast<int64_t>(n) * K;
  const uint4 w_vec = sm120_ld_stream_u4(w_row + t_elem_off);

  PDLWaitPrimary<kUsePDL>();

  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const uint4 x_vec = *reinterpret_cast<const uint4*>(
        params.x + static_cast<int64_t>(m) * K + t_elem_off);
    acc[m] = bf16_dot8(x_vec, w_vec);
  }

  __shared__ float smem[10][kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    float v = warp::reduce_sum(acc[m]);
    if (lane == 0) smem[warp_id][m] = v;
  }
  __syncthreads();

  if (tid < kM) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 10; ++w) total += smem[w][tid];
    params.out[static_cast<int64_t>(tid) * params.N + n] = __float2bfloat16(total);
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Mode 4: K == 2560, N % 4 == 0 && N >= 512, 4 rows/CTA, 320 threads (10 warps, ZERO K-loop!).
// Reads x ONCE for 4 rows; all 4 static w rows prefetched BEFORE PDLWaitPrimary; plain x loads AFTER!
template <int kM, bool kUsePDL>
__global__ __launch_bounds__(320) void bf16_gemv_k2560_4row_320_kernel(
    const Bf16GemvParams __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t K = 2560;
  const uint32_t n0 = blockIdx.x * 4;
  const uint32_t tid = threadIdx.x;  // 0..319
  const uint32_t warp_id = tid >> 5; // 0..9
  const uint32_t lane = tid & 31;
  const uint32_t t_elem_off = tid << 3;

  const __nv_bfloat16* __restrict__ w0 = params.w + static_cast<int64_t>(n0) * K + t_elem_off;
  const __nv_bfloat16* __restrict__ w1 = w0 + K;
  const __nv_bfloat16* __restrict__ w2 = w0 + 2 * K;
  const __nv_bfloat16* __restrict__ w3 = w0 + 3 * K;

  const uint4 wv0 = sm120_ld_stream_u4(w0);
  const uint4 wv1 = sm120_ld_stream_u4(w1);
  const uint4 wv2 = sm120_ld_stream_u4(w2);
  const uint4 wv3 = sm120_ld_stream_u4(w3);

  PDLWaitPrimary<kUsePDL>();

  float a0[kM], a1[kM], a2[kM], a3[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const uint4 xv = *reinterpret_cast<const uint4*>(
        params.x + static_cast<int64_t>(m) * K + t_elem_off);
    a0[m] = bf16_dot8(xv, wv0);
    a1[m] = bf16_dot8(xv, wv1);
    a2[m] = bf16_dot8(xv, wv2);
    a3[m] = bf16_dot8(xv, wv3);
  }

  __shared__ float smem[4][10][kM];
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
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 10; ++w) total += smem[r][w][m];
    params.out[static_cast<int64_t>(m) * params.N + n0 + r] = __float2bfloat16(total);
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Mode 5/6: 4 or 8 warps per CTA (1 warp per row), general K % 256 == 0.
// Prefetches k=0 static weight BEFORE PDLWaitPrimary; plain x loads AFTER.
template <int kM, int kWarpsPerCta, bool kUsePDL>
__global__ __launch_bounds__(kWarpsPerCta * 32) void bf16_gemv_warp_kernel(
    const Bf16GemvParams __grid_constant__ params) {
  using namespace device;
  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint32_t n = blockIdx.x * kWarpsPerCta + warp_id;
  if (n >= params.N) return;

  const uint32_t K = params.K;
  const __nv_bfloat16* __restrict__ w_row = params.w + static_cast<int64_t>(n) * K;
  const uint32_t lane_elem_off = lane << 3;

  const uint4 w_vec0 = *reinterpret_cast<const uint4*>(w_row + lane_elem_off);

  PDLWaitPrimary<kUsePDL>();

  float acc[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const uint4 x_vec = *reinterpret_cast<const uint4*>(
        params.x + static_cast<int64_t>(m) * K + lane_elem_off);
    acc[m] = bf16_dot8(x_vec, w_vec0);
  }

  for (uint32_t k = 256; k < K; k += 256) {
    const uint4 w_vec = __ldg(reinterpret_cast<const uint4*>(w_row + k + lane_elem_off));
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const uint4 x_vec = *reinterpret_cast<const uint4*>(
          params.x + static_cast<int64_t>(m) * K + k + lane_elem_off);
      acc[m] += bf16_dot8(x_vec, w_vec);
    }
  }

#pragma unroll
  for (int m = 0; m < kM; ++m) {
    acc[m] = warp::reduce_sum(acc[m]);
  }
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      params.out[static_cast<int64_t>(m) * params.N + n] = __float2bfloat16(acc[m]);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct Bf16GemvSm120Kernel {
  template <int kM>
  static void dispatch_m(const Bf16GemvParams& params, int64_t mode, DLDevice dev) {
    using namespace host;
    const uint32_t N = params.N;
    if (mode == 1) {
      LaunchKernel(dim3(N), 160, dev).enable_pdl(kUsePDL)(
          bf16_gemv_1row_160_kernel<kM, kUsePDL>, params);
    } else if (mode == 2) {
      LaunchKernel(dim3(N), 128, dev).enable_pdl(kUsePDL)(
          bf16_gemv_1row_128_kernel<kM, kUsePDL>, params);
    } else if (mode == 3) {
      RuntimeCheck(params.K == 2560, "mode=3 requires K == 2560");
      LaunchKernel(dim3(N), 320, dev).enable_pdl(kUsePDL)(
          bf16_gemv_k2560_1row_320_kernel<kM, kUsePDL>, params);
    } else if (mode == 4) {
      RuntimeCheck(params.K == 2560 && (N % 4 == 0), "mode=4 requires K == 2560 and N % 4 == 0");
      LaunchKernel(dim3(N / 4), 320, dev).enable_pdl(kUsePDL)(
          bf16_gemv_k2560_4row_320_kernel<kM, kUsePDL>, params);
    } else if (mode == 5) {
      LaunchKernel(dim3((N + 3) / 4), 128, dev).enable_pdl(kUsePDL)(
          bf16_gemv_warp_kernel<kM, 4, kUsePDL>, params);
    } else {
      LaunchKernel(dim3((N + 7) / 8), 256, dev).enable_pdl(kUsePDL)(
          bf16_gemv_warp_kernel<kM, 8, kUsePDL>, params);
    }
  }

  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView out,
      int64_t mode) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto N_ = SymbolicSize{"N"};
    auto K_ = SymbolicSize{"K"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, K_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({N_, K_}).with_dtype<bf16_t>().with_device(device).verify(w);
    TensorMatcher({M_, N_}).with_dtype<bf16_t>().with_device(device).verify(out);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t N = static_cast<uint32_t>(N_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());
    RuntimeCheck(M >= 1 && M <= 16, "M must be in 1..16");
    RuntimeCheck(K % 256 == 0, "K must be multiple of 256");

    if (mode == 0) {
      // V2 auto-dispatch: use 0-K-loop 320t kernels for K == 2560
      if (K == 2560) {
        mode = (N >= 512) ? 3 : 1;  // 1row_320 beat 4row_320 & 1row_160 across all K=2560 shapes (96..10240)!
      } else if (K % 1280 == 0) {
        mode = 1;
      } else if (N <= 1024) {
        mode = 2;
      } else {
        mode = 5;
      }
    } else if (mode < 0) {
      // Legacy V1 auto-dispatch (kill-switch SGLANG_SM120_BF16_GEMV_V2=0)
      if (K % 1280 == 0) {
        mode = 1;
      } else if (N <= 1024) {
        mode = 2;
      } else {
        mode = 5;
      }
    }

    const Bf16GemvParams params{
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .w = static_cast<const __nv_bfloat16*>(w.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .M = M,
        .N = N,
        .K = K,
    };

    const auto dev = device.unwrap();
    switch (M) {
      case 1: dispatch_m<1>(params, mode, dev); break;
      case 2: dispatch_m<2>(params, mode, dev); break;
      case 3: dispatch_m<3>(params, mode, dev); break;
      case 4: dispatch_m<4>(params, mode, dev); break;
      case 5: dispatch_m<5>(params, mode, dev); break;
      case 6: dispatch_m<6>(params, mode, dev); break;
      case 7: dispatch_m<7>(params, mode, dev); break;
      case 8: dispatch_m<8>(params, mode, dev); break;
      case 9: dispatch_m<9>(params, mode, dev); break;
      case 10: dispatch_m<10>(params, mode, dev); break;
      case 11: dispatch_m<11>(params, mode, dev); break;
      case 12: dispatch_m<12>(params, mode, dev); break;
      case 13: dispatch_m<13>(params, mode, dev); break;
      case 14: dispatch_m<14>(params, mode, dev); break;
      case 15: dispatch_m<15>(params, mode, dev); break;
      case 16: dispatch_m<16>(params, mode, dev); break;
    }
  }
};

}  // namespace sglang
