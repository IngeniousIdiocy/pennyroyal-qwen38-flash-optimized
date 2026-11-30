#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cstdint>

namespace sglang {

struct Bf16MoeW13Params {
  const __nv_bfloat16* __restrict__ x;         // [M, K]
  const __nv_bfloat16* __restrict__ w13;       // [E, 2 * N_half, K], layout: [Up, Gate]
  const int32_t* __restrict__ topk_ids;        // [M, topk]
  __nv_bfloat16* __restrict__ inter;           // [M, topk, N_half]
  uint32_t M;
  uint32_t K;
  uint32_t N_half;
  uint32_t E;
  uint32_t topk;
};

struct Bf16MoeW2Params {
  const __nv_bfloat16* __restrict__ inter;     // [M, topk, K_inter]
  const __nv_bfloat16* __restrict__ w2;        // [E, N_out, K_inter]
  const int32_t* __restrict__ topk_ids;        // [M, topk]
  const float* __restrict__ topk_weights;      // [M, topk]
  __nv_bfloat16* __restrict__ out;             // [M, N_out]
  uint32_t M;
  uint32_t K_inter;
  uint32_t N_out;
  uint32_t E;
  uint32_t topk;
};

SGL_DEVICE float bf16_moe_dot8(const uint4 x_vec, const uint4 w_vec) {
  const __nv_bfloat162* xv = reinterpret_cast<const __nv_bfloat162*>(&x_vec);
  const __nv_bfloat162* wv = reinterpret_cast<const __nv_bfloat162*>(&w_vec);
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 xf = __bfloat1622float2(xv[i]);
    const float2 wf = __bfloat1622float2(wv[i]);
    acc = fmaf(xf.x, wf.x, acc);
    acc = fmaf(xf.y, wf.y, acc);
  }
  return acc;
}

SGL_DEVICE float bf16_moe_dot4(const uint2 x_vec, const uint2 w_vec) {
  const __nv_bfloat162* xv = reinterpret_cast<const __nv_bfloat162*>(&x_vec);
  const __nv_bfloat162* wv = reinterpret_cast<const __nv_bfloat162*>(&w_vec);
  const float2 xf0 = __bfloat1622float2(xv[0]);
  const float2 wf0 = __bfloat1622float2(wv[0]);
  const float2 xf1 = __bfloat1622float2(xv[1]);
  const float2 wf1 = __bfloat1622float2(wv[1]);
  float acc = xf0.x * wf0.x;
  acc = fmaf(xf0.y, wf0.y, acc);
  acc = fmaf(xf1.x, wf1.x, acc);
  acc = fmaf(xf1.y, wf1.y, acc);
  return acc;
}

// Kernel 1: W13 GEMV + SwiGLU with [Up, Gate] layout.
//   w13[e, 0 .. N_half-1, :]        = up_proj
//   w13[e, N_half .. 2*N_half-1, :] = gate_proj
//   inter[m, slot, n] = silu(gate) * up
//
// Grid:  dim3(N_half / 2, M * topk)  (e.g. dim3(320, M * 10))
// Block: 160 threads (5 warps), each thread loads 8 BF16 (uint4) per K-step
//        -> 1280 BF16 per K-step (2 steps for K=2560, zero remainder).
// Each CTA computes 2 output elements (2 up rows + 2 gate rows) while reading x ONCE.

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

template <bool kUsePDL>
__global__ __launch_bounds__(160) void bf16_moe_w13_swiglu_up_first_kernel(
    const Bf16MoeW13Params __grid_constant__ params) {
  using namespace device;
  const uint32_t n0 = blockIdx.x * 2;
  const uint32_t ms = blockIdx.y;
  const uint32_t tid = threadIdx.x;  // 0..159
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  const uint32_t N_half = params.N_half;
  const uint32_t K = params.K;
  if (n0 >= N_half || ms >= params.M * params.topk) return;

  PDLWaitPrimary<kUsePDL>();

  const int32_t e = params.topk_ids[ms];
  if (e < 0 || static_cast<uint32_t>(e) >= params.E) {
    if (tid == 0) {
      *reinterpret_cast<__nv_bfloat162*>(
          params.inter + static_cast<int64_t>(ms) * N_half + n0) =
          __floats2bfloat162_rn(0.0f, 0.0f);
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const uint32_t m = ms / params.topk;
  const __nv_bfloat16* __restrict__ x_row = params.x + static_cast<int64_t>(m) * K;
  const int64_t expert_base =
      static_cast<int64_t>(e) * (static_cast<int64_t>(N_half) * 2) * K;
  const __nv_bfloat16* __restrict__ w_up0 =
      params.w13 + expert_base + static_cast<int64_t>(n0) * K;
  const __nv_bfloat16* __restrict__ w_up1 = w_up0 + K;
  const __nv_bfloat16* __restrict__ w_gt0 = w_up0 + static_cast<int64_t>(N_half) * K;
  const __nv_bfloat16* __restrict__ w_gt1 = w_gt0 + K;

  const uint32_t t_elem_off = tid << 3;  // tid * 8 BF16 = 16 bytes

  float acc_up0 = 0.0f;
  float acc_up1 = 0.0f;
  float acc_gt0 = 0.0f;
  float acc_gt1 = 0.0f;

  // 160 threads * 8 elems = 1280 elems/step (for K=2560: exactly 2 steps)
  for (uint32_t k = 0; k < K; k += 1280) {
    const uint32_t off = k + t_elem_off;
    const uint4 x_vec = *reinterpret_cast<const uint4*>(x_row + off);
    const uint4 wu0 = sm120_ld_stream_u4(w_up0 + off);
    const uint4 wu1 = sm120_ld_stream_u4(w_up1 + off);
    const uint4 wg0 = sm120_ld_stream_u4(w_gt0 + off);
    const uint4 wg1 = sm120_ld_stream_u4(w_gt1 + off);

    acc_up0 += bf16_moe_dot8(x_vec, wu0);
    acc_up1 += bf16_moe_dot8(x_vec, wu1);
    acc_gt0 += bf16_moe_dot8(x_vec, wg0);
    acc_gt1 += bf16_moe_dot8(x_vec, wg1);
  }

  acc_up0 = warp::reduce_sum(acc_up0);
  acc_up1 = warp::reduce_sum(acc_up1);
  acc_gt0 = warp::reduce_sum(acc_gt0);
  acc_gt1 = warp::reduce_sum(acc_gt1);

  __shared__ float smem[5][4];
  if (lane == 0) {
    smem[warp_id][0] = acc_up0;
    smem[warp_id][1] = acc_up1;
    smem[warp_id][2] = acc_gt0;
    smem[warp_id][3] = acc_gt1;
  }
  __syncthreads();

  if (tid == 0) {
    const float up0 = smem[0][0] + smem[1][0] + smem[2][0] + smem[3][0] + smem[4][0];
    const float up1 = smem[0][1] + smem[1][1] + smem[2][1] + smem[3][1] + smem[4][1];
    const float gt0 = smem[0][2] + smem[1][2] + smem[2][2] + smem[3][2] + smem[4][2];
    const float gt1 = smem[0][3] + smem[1][3] + smem[2][3] + smem[3][3] + smem[4][3];
    const float y0 = (gt0 / (1.0f + __expf(-gt0))) * up0;
    const float y1 = (gt1 / (1.0f + __expf(-gt1))) * up1;
    *reinterpret_cast<__nv_bfloat162*>(
        params.inter + static_cast<int64_t>(ms) * N_half + n0) =
        __floats2bfloat162_rn(y0, y1);
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Kernel 2: W2 GEMV + topk weighted reduction (zero atomics, zero finalize kernel).
//   out[m, n] = sum_{slot=0..topk-1} topk_weights[m, slot] * dot(inter[m, slot, :], w2[e, n, :])
//
// Grid:  dim3(N_out / 4, M)  (e.g. dim3(640, M) for N_out=2560)
// Block: 160 threads (5 warps), each thread loads 4 BF16 (uint2, 8B) per K-step
//        -> 640 BF16 (1280B = 10x 128B cache lines) per K-step, 100% coalesced,
//        1 single K-step per expert for K_inter=640 with zero remainder.
// kTopK > 0 unrolls the fixed topk loop; kTopK == 0 uses runtime params.topk.
template <int kTopK, bool kUsePDL>
__global__ __launch_bounds__(160) void bf16_moe_w2_reduce_kernel(
    const Bf16MoeW2Params __grid_constant__ params) {
  using namespace device;
  const uint32_t n0 = blockIdx.x * 4;
  const uint32_t m = blockIdx.y;
  const uint32_t tid = threadIdx.x;  // 0..159
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  const uint32_t N_out = params.N_out;
  const uint32_t K_inter = params.K_inter;
  if (n0 >= N_out || m >= params.M) return;

  PDLWaitPrimary<kUsePDL>();

  const uint32_t topk = (kTopK > 0) ? static_cast<uint32_t>(kTopK) : params.topk;
  const int32_t* __restrict__ ids_m = params.topk_ids + static_cast<int64_t>(m) * topk;
  const float* __restrict__ wts_m = params.topk_weights + static_cast<int64_t>(m) * topk;
  const __nv_bfloat16* __restrict__ inter_m =
      params.inter + static_cast<int64_t>(m) * topk * K_inter;

  const uint32_t t_elem_off = tid << 2;  // tid * 4 BF16 = 8 bytes

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;

  auto accumulate_slot = [&](uint32_t slot) {
    const int32_t e = ids_m[slot];
    const float tw = wts_m[slot];
    if (e < 0 || static_cast<uint32_t>(e) >= params.E) return;

    const __nv_bfloat16* __restrict__ inter_s = inter_m + static_cast<int64_t>(slot) * K_inter;
    const int64_t w2_base =
        (static_cast<int64_t>(e) * N_out + static_cast<int64_t>(n0)) * K_inter;
    const __nv_bfloat16* __restrict__ w0 = params.w2 + w2_base;
    const __nv_bfloat16* __restrict__ w1 = w0 + K_inter;
    const __nv_bfloat16* __restrict__ w2 = w1 + K_inter;
    const __nv_bfloat16* __restrict__ w3 = w2 + K_inter;

    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    for (uint32_t k = 0; k < K_inter; k += 640) {
      const uint32_t off = k + t_elem_off;
      const uint2 x_vec = *reinterpret_cast<const uint2*>(inter_s + off);
      const uint2 w0_vec = sm120_ld_stream_u2(w0 + off);
      const uint2 w1_vec = sm120_ld_stream_u2(w1 + off);
      const uint2 w2_vec = sm120_ld_stream_u2(w2 + off);
      const uint2 w3_vec = sm120_ld_stream_u2(w3 + off);
      s0 += bf16_moe_dot4(x_vec, w0_vec);
      s1 += bf16_moe_dot4(x_vec, w1_vec);
      s2 += bf16_moe_dot4(x_vec, w2_vec);
      s3 += bf16_moe_dot4(x_vec, w3_vec);
    }

    acc0 = fmaf(tw, s0, acc0);
    acc1 = fmaf(tw, s1, acc1);
    acc2 = fmaf(tw, s2, acc2);
    acc3 = fmaf(tw, s3, acc3);
  };

  if constexpr (kTopK > 0) {
#pragma unroll
    for (int slot = 0; slot < kTopK; ++slot) {
      accumulate_slot(static_cast<uint32_t>(slot));
    }
  } else {
    for (uint32_t slot = 0; slot < topk; ++slot) {
      accumulate_slot(slot);
    }
  }

  acc0 = warp::reduce_sum(acc0);
  acc1 = warp::reduce_sum(acc1);
  acc2 = warp::reduce_sum(acc2);
  acc3 = warp::reduce_sum(acc3);

  __shared__ float smem[5][4];
  if (lane == 0) {
    smem[warp_id][0] = acc0;
    smem[warp_id][1] = acc1;
    smem[warp_id][2] = acc2;
    smem[warp_id][3] = acc3;
  }
  __syncthreads();

  if (tid == 0) {
    const float t0 = smem[0][0] + smem[1][0] + smem[2][0] + smem[3][0] + smem[4][0];
    const float t1 = smem[0][1] + smem[1][1] + smem[2][1] + smem[3][1] + smem[4][1];
    const float t2 = smem[0][2] + smem[1][2] + smem[2][2] + smem[3][2] + smem[4][2];
    const float t3 = smem[0][3] + smem[1][3] + smem[2][3] + smem[3][3] + smem[4][3];
    const __nv_bfloat162 out01 = __floats2bfloat162_rn(t0, t1);
    const __nv_bfloat162 out23 = __floats2bfloat162_rn(t2, t3);
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&out01);
    packed.y = *reinterpret_cast<const uint32_t*>(&out23);
    *reinterpret_cast<uint2*>(params.out + static_cast<int64_t>(m) * N_out + n0) = packed;
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct Bf16MoeGemvSm120Kernel {
  static void launch_w2(const Bf16MoeW2Params& params, DLDevice dev) {
    using namespace host;
    const dim3 grid(params.N_out / 4, params.M);
    switch (params.topk) {
      case 10:
        LaunchKernel(grid, 160, dev).enable_pdl(kUsePDL)(
            bf16_moe_w2_reduce_kernel<10, kUsePDL>, params);
        break;
      case 8:
        LaunchKernel(grid, 160, dev).enable_pdl(kUsePDL)(
            bf16_moe_w2_reduce_kernel<8, kUsePDL>, params);
        break;
      case 6:
        LaunchKernel(grid, 160, dev).enable_pdl(kUsePDL)(
            bf16_moe_w2_reduce_kernel<6, kUsePDL>, params);
        break;
      case 4:
        LaunchKernel(grid, 160, dev).enable_pdl(kUsePDL)(
            bf16_moe_w2_reduce_kernel<4, kUsePDL>, params);
        break;
      default:
        LaunchKernel(grid, 160, dev).enable_pdl(kUsePDL)(
            bf16_moe_w2_reduce_kernel<0, kUsePDL>, params);
        break;
    }
  }

  static void run_w13_swiglu(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView inter) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto K_ = SymbolicSize{"K"};
    auto E_ = SymbolicSize{"E"};
    auto N2_ = SymbolicSize{"N2"};
    auto TopK_ = SymbolicSize{"TopK"};
    auto N_half_ = SymbolicSize{"N_half"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, K_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({E_, N2_, K_}).with_dtype<bf16_t>().with_device(device).verify(w13);
    TensorMatcher({M_, TopK_}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({M_, TopK_, N_half_}).with_dtype<bf16_t>().with_device(device).verify(inter);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());
    const uint32_t E = static_cast<uint32_t>(E_.unwrap());
    const uint32_t N2 = static_cast<uint32_t>(N2_.unwrap());
    const uint32_t N_half = static_cast<uint32_t>(N_half_.unwrap());
    const uint32_t topk = static_cast<uint32_t>(TopK_.unwrap());

    RuntimeCheck(M >= 1, "M must be >= 1");
    RuntimeCheck(topk >= 1, "topk must be >= 1");
    RuntimeCheck(N2 == N_half * 2, "w13 dim 1 must be 2 * N_half");
    RuntimeCheck(N_half > 0 && N_half % 2 == 0, "N_half must be a positive even integer");
    RuntimeCheck(K > 0 && K % 1280 == 0, "K must be a positive multiple of 1280");

    const Bf16MoeW13Params params{
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .w13 = static_cast<const __nv_bfloat16*>(w13.data_ptr()),
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .inter = static_cast<__nv_bfloat16*>(inter.data_ptr()),
        .M = M,
        .K = K,
        .N_half = N_half,
        .E = E,
        .topk = topk,
    };

    const dim3 grid(N_half / 2, M * topk);
    LaunchKernel(grid, 160, device.unwrap()).enable_pdl(kUsePDL)(
        bf16_moe_w13_swiglu_up_first_kernel<kUsePDL>, params);
  }

  static void run_w2_reduce(
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView out) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto TopK_ = SymbolicSize{"TopK"};
    auto K_inter_ = SymbolicSize{"K_inter"};
    auto E_ = SymbolicSize{"E"};
    auto N_out_ = SymbolicSize{"N_out"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, TopK_, K_inter_}).with_dtype<bf16_t>().with_device(device).verify(inter);
    TensorMatcher({E_, N_out_, K_inter_}).with_dtype<bf16_t>().with_device(device).verify(w2);
    TensorMatcher({M_, TopK_}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({M_, TopK_}).with_dtype<fp32_t>().with_device(device).verify(topk_weights);
    TensorMatcher({M_, N_out_}).with_dtype<bf16_t>().with_device(device).verify(out);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t K_inter = static_cast<uint32_t>(K_inter_.unwrap());
    const uint32_t N_out = static_cast<uint32_t>(N_out_.unwrap());
    const uint32_t E = static_cast<uint32_t>(E_.unwrap());
    const uint32_t topk = static_cast<uint32_t>(TopK_.unwrap());

    RuntimeCheck(M >= 1, "M must be >= 1");
    RuntimeCheck(topk >= 1, "topk must be >= 1");
    RuntimeCheck(K_inter > 0 && K_inter % 640 == 0, "K_inter must be a positive multiple of 640");
    RuntimeCheck(N_out > 0 && N_out % 4 == 0, "N_out must be a positive multiple of 4");

    const Bf16MoeW2Params params{
        .inter = static_cast<const __nv_bfloat16*>(inter.data_ptr()),
        .w2 = static_cast<const __nv_bfloat16*>(w2.data_ptr()),
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .topk_weights = static_cast<const float*>(topk_weights.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .M = M,
        .K_inter = K_inter,
        .N_out = N_out,
        .E = E,
        .topk = topk,
    };

    launch_w2(params, device.unwrap());
  }

  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView out) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto K_ = SymbolicSize{"K"};
    auto E_ = SymbolicSize{"E"};
    auto N2_ = SymbolicSize{"N2"};
    auto N_out_ = SymbolicSize{"N_out"};
    auto N_half_ = SymbolicSize{"N_half"};
    auto TopK_ = SymbolicSize{"TopK"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, K_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({E_, N2_, K_}).with_dtype<bf16_t>().with_device(device).verify(w13);
    TensorMatcher({E_, N_out_, N_half_}).with_dtype<bf16_t>().with_device(device).verify(w2);
    TensorMatcher({M_, TopK_}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({M_, TopK_}).with_dtype<fp32_t>().with_device(device).verify(topk_weights);
    TensorMatcher({M_, TopK_, N_half_}).with_dtype<bf16_t>().with_device(device).verify(inter);
    TensorMatcher({M_, N_out_}).with_dtype<bf16_t>().with_device(device).verify(out);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());
    const uint32_t E = static_cast<uint32_t>(E_.unwrap());
    const uint32_t N2 = static_cast<uint32_t>(N2_.unwrap());
    const uint32_t N_half = static_cast<uint32_t>(N_half_.unwrap());
    const uint32_t N_out = static_cast<uint32_t>(N_out_.unwrap());
    const uint32_t topk = static_cast<uint32_t>(TopK_.unwrap());

    RuntimeCheck(M >= 1, "M must be >= 1");
    RuntimeCheck(topk >= 1, "topk must be >= 1");
    RuntimeCheck(N2 == N_half * 2, "w13 dim 1 must be 2 * N_half");
    RuntimeCheck(K > 0 && K % 1280 == 0, "K must be a positive multiple of 1280");
    RuntimeCheck(N_half > 0 && N_half % 640 == 0, "N_half must be a positive multiple of 640");
    RuntimeCheck(N_out > 0 && N_out % 4 == 0, "N_out must be a positive multiple of 4");

    const auto dev = device.unwrap();

    const Bf16MoeW13Params w13_params{
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .w13 = static_cast<const __nv_bfloat16*>(w13.data_ptr()),
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .inter = static_cast<__nv_bfloat16*>(inter.data_ptr()),
        .M = M,
        .K = K,
        .N_half = N_half,
        .E = E,
        .topk = topk,
    };
    LaunchKernel(dim3(N_half / 2, M * topk), 160, dev).enable_pdl(kUsePDL)(
        bf16_moe_w13_swiglu_up_first_kernel<kUsePDL>, w13_params);

    const Bf16MoeW2Params w2_params{
        .inter = static_cast<const __nv_bfloat16*>(inter.data_ptr()),
        .w2 = static_cast<const __nv_bfloat16*>(w2.data_ptr()),
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .topk_weights = static_cast<const float*>(topk_weights.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .M = M,
        .K_inter = N_half,
        .N_out = N_out,
        .E = E,
        .topk = topk,
    };
    launch_w2(w2_params, dev);
  }
};

}  // namespace sglang
