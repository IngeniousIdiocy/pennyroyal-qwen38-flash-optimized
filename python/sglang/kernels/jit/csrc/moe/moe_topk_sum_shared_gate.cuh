#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cstdint>

namespace sglang {

struct MoeSumSharedGateParams {
  const __nv_bfloat16* __restrict__ routed;       // [M, topk, H]
  const __nv_bfloat16* __restrict__ shared;       // [M, H]
  const __nv_bfloat16* __restrict__ hidden;       // [M, H]
  const __nv_bfloat16* __restrict__ gate_weight;  // [H]
  __nv_bfloat16* __restrict__ out;                // [M, H]
  uint32_t M;
  uint32_t topk;
  uint32_t H;
};

// Grid: dim3(M), Block: 160 threads (5 warps) for H=2560 (16 elems/thread = 2 uint4).
// Phase 1: gate = sigmoid(dot(hidden[m], gate_weight)) via 5-warp SMEM reduce.
// Phase 2: out[m, j] = sum_{k=0..topk-1} routed[m, k, j] + gate * shared[m, j].
template <int kTopk, int kH, bool kUsePDL>
__global__ __launch_bounds__(160) void moe_sum_shared_gate_kernel(
    const MoeSumSharedGateParams __grid_constant__ params) {
  using namespace device;
  static_assert(kH == 2560);
  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;  // 0..159
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;
  const int64_t off = static_cast<int64_t>(tid) * 16;

  PDLWaitPrimary<kUsePDL>();

  const __nv_bfloat16* h_ptr = params.hidden + static_cast<int64_t>(m) * kH + off;
  const __nv_bfloat16* w_ptr = params.gate_weight + off;

  const uint4 h0 = *reinterpret_cast<const uint4*>(h_ptr);
  const uint4 h1 = *reinterpret_cast<const uint4*>(h_ptr + 8);
  const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(w_ptr));
  const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(w_ptr + 8));

  const __nv_bfloat162* h0_2 = reinterpret_cast<const __nv_bfloat162*>(&h0);
  const __nv_bfloat162* h1_2 = reinterpret_cast<const __nv_bfloat162*>(&h1);
  const __nv_bfloat162* w0_2 = reinterpret_cast<const __nv_bfloat162*>(&w0);
  const __nv_bfloat162* w1_2 = reinterpret_cast<const __nv_bfloat162*>(&w1);

  float gdot = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 hf = __bfloat1622float2(h0_2[i]);
    float2 wf = __bfloat1622float2(w0_2[i]);
    gdot = fmaf(hf.x, wf.x, gdot);
    gdot = fmaf(hf.y, wf.y, gdot);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 hf = __bfloat1622float2(h1_2[i]);
    float2 wf = __bfloat1622float2(w1_2[i]);
    gdot = fmaf(hf.x, wf.x, gdot);
    gdot = fmaf(hf.y, wf.y, gdot);
  }
  gdot = warp::reduce_sum(gdot);
  __shared__ float smem[5];
  if (lane == 0) smem[warp_id] = gdot;
  __syncthreads();
  const float g_val = 1.0f / (1.0f + __expf(-(smem[0] + smem[1] + smem[2] + smem[3] + smem[4])));

  // Load shared_output * g_val into acc[16]
  const __nv_bfloat16* s_ptr = params.shared + static_cast<int64_t>(m) * kH + off;
  const uint4 s0 = *reinterpret_cast<const uint4*>(s_ptr);
  const uint4 s1 = *reinterpret_cast<const uint4*>(s_ptr + 8);
  const __nv_bfloat162* s0_2 = reinterpret_cast<const __nv_bfloat162*>(&s0);
  const __nv_bfloat162* s1_2 = reinterpret_cast<const __nv_bfloat162*>(&s1);

  float acc[16];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 sf = __bfloat1622float2(s0_2[i]);
    acc[2 * i] = g_val * sf.x;
    acc[2 * i + 1] = g_val * sf.y;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 sf = __bfloat1622float2(s1_2[i]);
    acc[8 + 2 * i] = g_val * sf.x;
    acc[8 + 2 * i + 1] = g_val * sf.y;
  }

  // Sum topk routed outputs
  const __nv_bfloat16* r_base = params.routed + static_cast<int64_t>(m) * kTopk * kH + off;
#pragma unroll
  for (int k = 0; k < kTopk; ++k) {
    const __nv_bfloat16* rk = r_base + static_cast<int64_t>(k) * kH;
    const uint4 r0 = *reinterpret_cast<const uint4*>(rk);
    const uint4 r1 = *reinterpret_cast<const uint4*>(rk + 8);
    const __nv_bfloat162* r0_2 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* r1_2 = reinterpret_cast<const __nv_bfloat162*>(&r1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 rf = __bfloat1622float2(r0_2[i]);
      acc[2 * i] += rf.x;
      acc[2 * i + 1] += rf.y;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 rf = __bfloat1622float2(r1_2[i]);
      acc[8 + 2 * i] += rf.x;
      acc[8 + 2 * i + 1] += rf.y;
    }
  }

  uint4 o0, o1;
  __nv_bfloat162* o0_2 = reinterpret_cast<__nv_bfloat162*>(&o0);
  __nv_bfloat162* o1_2 = reinterpret_cast<__nv_bfloat162*>(&o1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    o0_2[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    o1_2[i] = __floats2bfloat162_rn(acc[8 + 2 * i], acc[8 + 2 * i + 1]);
  }
  __nv_bfloat16* out_ptr = params.out + static_cast<int64_t>(m) * kH + off;
  *reinterpret_cast<uint4*>(out_ptr) = o0;
  *reinterpret_cast<uint4*>(out_ptr + 8) = o1;

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct MoeSumSharedGateKernel {
  static void run(
      const tvm::ffi::TensorView routed,
      const tvm::ffi::TensorView shared,
      const tvm::ffi::TensorView hidden,
      const tvm::ffi::TensorView gate_weight,
      const tvm::ffi::TensorView out) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto K_ = SymbolicSize{"topk"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M_, K_, 2560}).with_dtype<bf16_t>().with_device(device).verify(routed);
    TensorMatcher({M_, 2560}).with_dtype<bf16_t>().with_device(device)
        .verify(shared).verify(hidden).verify(out);
    TensorMatcher({2560}).with_dtype<bf16_t>().with_device(device).verify(gate_weight);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t topk = static_cast<uint32_t>(K_.unwrap());
    RuntimeCheck(topk == 10, "Specialized for topk == 10");

    const MoeSumSharedGateParams params{
        .routed = static_cast<const __nv_bfloat16*>(routed.data_ptr()),
        .shared = static_cast<const __nv_bfloat16*>(shared.data_ptr()),
        .hidden = static_cast<const __nv_bfloat16*>(hidden.data_ptr()),
        .gate_weight = static_cast<const __nv_bfloat16*>(gate_weight.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .M = M,
        .topk = topk,
        .H = 2560,
    };
    LaunchKernel(dim3(M), 160, device.unwrap()).enable_pdl(kUsePDL)(
        moe_sum_shared_gate_kernel<10, 2560, kUsePDL>, params);
  }
};

}  // namespace sglang
