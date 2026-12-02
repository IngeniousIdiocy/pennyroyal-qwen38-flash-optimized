#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cstdint>

namespace sglang {

struct RouterGemvTopkParams {
  const __nv_bfloat16* __restrict__ x;  // [M, 2560]
  const __nv_bfloat16* __restrict__ w;  // [512, 2560]
  float* __restrict__ logits_buf;       // [M, 512] scratch
  float* __restrict__ out_weights;      // [M, 10]
  int32_t* __restrict__ out_ids;        // [M, 10]
  uint32_t* done_counter;               // [1] persistent zero-init atomic arrival counter
  uint32_t M;
  int32_t renormalize;
};

SGL_DEVICE uint4 ld_global_cg_u4(const uint4* ptr) {
  uint4 val;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
               : "l"(ptr)
               : "memory");
  return val;
}

SGL_DEVICE float router_bf16_dot8(const uint4 x_vec, const uint4 w_vec) {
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

// Baseline Stage 1 (mode=1): 256 CTAs x 160 threads (2 rows/CTA -> 512 rows, 2 steps of 1280).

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
__global__ __launch_bounds__(160) void router_gemv_256_pdl_kernel(
    const RouterGemvTopkParams __grid_constant__ params) {
  using namespace device;
  const uint32_t n0 = blockIdx.x * 2;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  constexpr uint32_t K = 2560;
  constexpr uint32_t N = 512;
  const uint32_t t_off = tid << 3;
  const __nv_bfloat16* __restrict__ w0 = params.w + static_cast<int64_t>(n0) * K + t_off;
  const __nv_bfloat16* __restrict__ w1 = w0 + K;

  const uint4 wv0_0 = *reinterpret_cast<const uint4*>(w0);
  const uint4 wv1_0 = *reinterpret_cast<const uint4*>(w1);
  uint4 wv0_1, wv1_1;
  if constexpr (kM <= 4) {
    wv0_1 = *reinterpret_cast<const uint4*>(w0 + 1280);
    wv1_1 = *reinterpret_cast<const uint4*>(w1 + 1280);
  }

  PDLWaitPrimary<kUsePDL>();

  float a0[kM], a1[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) { a0[m] = 0.f; a1[m] = 0.f; }

#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const uint4 xv = *reinterpret_cast<const uint4*>(
        params.x + static_cast<int64_t>(m) * K + t_off);
    a0[m] += router_bf16_dot8(xv, wv0_0);
    a1[m] += router_bf16_dot8(xv, wv1_0);
  }

  if constexpr (kM > 4) {
    wv0_1 = __ldg(reinterpret_cast<const uint4*>(w0 + 1280));
    wv1_1 = __ldg(reinterpret_cast<const uint4*>(w1 + 1280));
  }
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const uint4 xv = *reinterpret_cast<const uint4*>(
        params.x + static_cast<int64_t>(m) * K + 1280 + t_off);
    a0[m] += router_bf16_dot8(xv, wv0_1);
    a1[m] += router_bf16_dot8(xv, wv1_1);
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
    const uint32_t r = tid & 1;
    const uint32_t m = tid >> 1;
    float tot = smem[r][0][m] + smem[r][1][m] + smem[r][2][m] + smem[r][3][m] + smem[r][4][m];
    params.logits_buf[m * N + n0 + r] = __bfloat162float(__float2bfloat16(tot));
  }

  PDLTriggerSecondary<kUsePDL>();
}

// V2 Stage 1 (mode=0): 128 CTAs (1 single wave on 188 SMs!) x 320 threads (10 warps, ZERO K-loop!).
// 4 rows/CTA -> 128 * 4 = 512 experts, reading x ONCE for 4 rows.
// Static weight rows w0..w3 prefetched with plain loads BEFORE PDLWaitPrimary (pinned above ACQBULK!).
template <int kM, bool kUsePDL>
__global__ __launch_bounds__(320) void router_gemv_128_320t_pdl_kernel(
    const RouterGemvTopkParams __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t K = 2560;
  constexpr uint32_t N = 512;
  const uint32_t n0 = blockIdx.x * 4;
  const uint32_t tid = threadIdx.x;  // 0..319
  const uint32_t warp_id = tid >> 5; // 0..9
  const uint32_t lane = tid & 31;
  const uint32_t t_off = tid << 3;   // tid * 8 bf16 (320 * 8 = 2560)

  const __nv_bfloat16* __restrict__ w0 = params.w + static_cast<int64_t>(n0) * K + t_off;
  const __nv_bfloat16* __restrict__ w1 = w0 + K;
  const __nv_bfloat16* __restrict__ w2 = w0 + 2 * K;
  const __nv_bfloat16* __restrict__ w3 = w0 + 3 * K;

  // Pre-PDL static weight prefetch (plain loads pinned above ACQBULK).
  const uint4 wv0 = sm120_ld_stream_u4(w0);
  const uint4 wv1 = sm120_ld_stream_u4(w1);
  const uint4 wv2 = sm120_ld_stream_u4(w2);
  const uint4 wv3 = sm120_ld_stream_u4(w3);

  PDLWaitPrimary<kUsePDL>();

  float a0[kM], a1[kM], a2[kM], a3[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const uint4 xv = *reinterpret_cast<const uint4*>(
        params.x + static_cast<int64_t>(m) * K + t_off);
    a0[m] = router_bf16_dot8(xv, wv0);
    a1[m] = router_bf16_dot8(xv, wv1);
    a2[m] = router_bf16_dot8(xv, wv2);
    a3[m] = router_bf16_dot8(xv, wv3);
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
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 10; ++w) tot += smem[r][w][m];
    params.logits_buf[m * N + n0 + r] = __bfloat162float(__float2bfloat16(tot));
  }

  PDLTriggerSecondary<kUsePDL>();
}

// V2 Stage 1 variant (mode=3): 128 CTAs (1 wave) x 160 threads (5 warps, 4 rows/CTA, 2 K-iters).
// Prefetches k=0 static weights (all 4 rows) BEFORE PDLWaitPrimary.
template <int kM, bool kUsePDL>
__global__ __launch_bounds__(160) void router_gemv_128_160t_pdl_kernel(
    const RouterGemvTopkParams __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t K = 2560;
  constexpr uint32_t N = 512;
  const uint32_t n0 = blockIdx.x * 4;
  const uint32_t tid = threadIdx.x;  // 0..159
  const uint32_t warp_id = tid >> 5; // 0..4
  const uint32_t lane = tid & 31;
  const uint32_t t_off = tid << 3;

  const __nv_bfloat16* __restrict__ w0 = params.w + static_cast<int64_t>(n0) * K + t_off;
  const __nv_bfloat16* __restrict__ w1 = w0 + K;
  const __nv_bfloat16* __restrict__ w2 = w0 + 2 * K;
  const __nv_bfloat16* __restrict__ w3 = w0 + 3 * K;

  // Pre-PDL static weight prefetch for k = 0 chunk (all 4 rows).
  const uint4 wv0_0 = *reinterpret_cast<const uint4*>(w0);
  const uint4 wv1_0 = *reinterpret_cast<const uint4*>(w1);
  const uint4 wv2_0 = *reinterpret_cast<const uint4*>(w2);
  const uint4 wv3_0 = *reinterpret_cast<const uint4*>(w3);

  PDLWaitPrimary<kUsePDL>();

  float a0[kM], a1[kM], a2[kM], a3[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const uint4 xv = *reinterpret_cast<const uint4*>(
        params.x + static_cast<int64_t>(m) * K + t_off);
    a0[m] = router_bf16_dot8(xv, wv0_0);
    a1[m] = router_bf16_dot8(xv, wv1_0);
    a2[m] = router_bf16_dot8(xv, wv2_0);
    a3[m] = router_bf16_dot8(xv, wv3_0);
  }

  const uint4 wv0_1 = *reinterpret_cast<const uint4*>(w0 + 1280);
  const uint4 wv1_1 = *reinterpret_cast<const uint4*>(w1 + 1280);
  const uint4 wv2_1 = *reinterpret_cast<const uint4*>(w2 + 1280);
  const uint4 wv3_1 = *reinterpret_cast<const uint4*>(w3 + 1280);
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const uint4 xv = *reinterpret_cast<const uint4*>(
        params.x + static_cast<int64_t>(m) * K + 1280 + t_off);
    a0[m] += router_bf16_dot8(xv, wv0_1);
    a1[m] += router_bf16_dot8(xv, wv1_1);
    a2[m] += router_bf16_dot8(xv, wv2_1);
    a3[m] += router_bf16_dot8(xv, wv3_1);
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
    params.logits_buf[m * N + n0 + r] = __bfloat162float(__float2bfloat16(tot));
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Baseline Stage 2 (mode=1): M CTAs x 128 threads (4 warps per token).
template <bool kUsePDL>
__global__ __launch_bounds__(128) void router_topk10_4warp_pdl_kernel(
    const RouterGemvTopkParams __grid_constant__ params) {
  using namespace device;
  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  PDLWaitPrimary<kUsePDL>();

  const uint4* lrow_u4 = reinterpret_cast<const uint4*>(params.logits_buf + m * 512);
  const uint4 lv = lrow_u4[tid];
  const float* fp = reinterpret_cast<const float*>(&lv);

  float v[4];
  int32_t idx[4];
  float lmax = -1e38f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float x = fp[j];
    x = (x == x) ? x : -1e30f;
    v[j] = x;
    idx[j] = static_cast<int32_t>(tid * 4 + j);
    lmax = fmaxf(lmax, x);
  }

#pragma unroll
  for (int off_s = 16; off_s > 0; off_s >>= 1) {
    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off_s));
  }

  __shared__ float smem_max[4];
  __shared__ float smem_sum[4];
  if (lane == 0) smem_max[warp_id] = lmax;
  __syncthreads();
  const float row_max = fmaxf(fmaxf(smem_max[0], smem_max[1]),
                              fmaxf(smem_max[2], smem_max[3]));

  float inv_sum_all = 1.0f;
  if (!params.renormalize) {
    float es = __expf(v[0] - row_max) + __expf(v[1] - row_max) +
               __expf(v[2] - row_max) + __expf(v[3] - row_max);
    es = warp::reduce_sum(es);
    if (lane == 0) smem_sum[warp_id] = es;
    __syncthreads();
    inv_sum_all = 1.0f / (smem_sum[0] + smem_sum[1] + smem_sum[2] + smem_sum[3]);
  }

  __shared__ float sv[2][4];
  __shared__ int32_t si[2][4];

  float my_top_v = 0.0f;
  int32_t my_top_i = 0;
  float top_sum = 0.0f;

#pragma unroll
  for (int k = 0; k < 10; ++k) {
    float bv = v[0];
    int32_t bi = idx[0];
#pragma unroll
    for (int j = 1; j < 4; ++j) {
      if (v[j] > bv) { bv = v[j]; bi = idx[j]; }
    }
#pragma unroll
    for (int off_s = 16; off_s > 0; off_s >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, off_s);
      int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off_s);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }

    const int buf = k & 1;
    if (lane == 0) {
      sv[buf][warp_id] = bv;
      si[buf][warp_id] = bi;
    }
    __syncthreads();

    float gbv = sv[buf][0];
    int32_t gbi = si[buf][0];
#pragma unroll
    for (int w = 1; w < 4; ++w) {
      const float ov = sv[buf][w];
      const int32_t oi = si[buf][w];
      if (ov > gbv || (ov == gbv && oi < gbi)) { gbv = ov; gbi = oi; }
    }

    const float ev = __expf(gbv - row_max);
    top_sum += ev;
    if (tid == static_cast<uint32_t>(k)) {
      my_top_v = ev;
      my_top_i = gbi;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (idx[j] == gbi) v[j] = -1e38f;
    }
  }

  if (tid < 10) {
    const float w_out = params.renormalize ? (my_top_v / top_sum) : (my_top_v * inv_sum_all);
    params.out_weights[m * 10 + tid] = w_out;
    params.out_ids[m * 10 + tid] = my_top_i;
  }

  PDLTriggerSecondary<kUsePDL>();
}

// V2 Stage 2 (mode=0, 2, 3): M CTAs x 32 threads (1 single warp! ZERO __syncthreads(), ZERO SMEM!).
// Each lane loads 4x coalesced uint4 = 16 floats (32 * 16 = 512 experts).
// Bit-exact NaN handling, deterministic lower-index tie-break, and softmax/renormalize math.
template <bool kUsePDL>
__global__ __launch_bounds__(32) void router_topk10_1warp_pdl_kernel(
    const RouterGemvTopkParams __grid_constant__ params) {
  using namespace device;
  const uint32_t m = blockIdx.x;
  const uint32_t lane = threadIdx.x;  // 0..31

  PDLWaitPrimary<kUsePDL>();

  const uint4* lrow_u4 = reinterpret_cast<const uint4*>(params.logits_buf + m * 512);
  float v[16];
  float lmax = -1e38f;

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint4 lv = lrow_u4[j * 32 + lane];
    const float* fp = reinterpret_cast<const float*>(&lv);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      float x = fp[e];
      x = (x == x) ? x : -1e30f;
      v[j * 4 + e] = x;
      lmax = fmaxf(lmax, x);
    }
  }

#pragma unroll
  for (int off_s = 16; off_s > 0; off_s >>= 1) {
    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off_s));
  }
  const float row_max = lmax;

  float inv_sum_all = 1.0f;
  if (!params.renormalize) {
    float es = 0.0f;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      es += __expf(v[c] - row_max);
    }
    es = warp::reduce_sum(es);
    inv_sum_all = 1.0f / es;
  }

  const int32_t base_idx = static_cast<int32_t>(lane * 4);
  float my_top_v = 0.0f;
  int32_t my_top_i = 0;
  float top_sum = 0.0f;

#pragma unroll
  for (int k = 0; k < 10; ++k) {
    float bv = v[0];
    int32_t bi = base_idx;
#pragma unroll
    for (int c = 1; c < 16; ++c) {
      // Slot indices (base_idx + (c>>2)*128 + (c&3)) are strictly increasing, so '>' keeps lower index!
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
    if (lane == static_cast<uint32_t>(k)) {
      my_top_v = ev;
      my_top_i = bi;
    }

    // Only the owning lane masks its winning slot to -1e38f.
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      if (base_idx + ((c >> 2) * 128) + (c & 3) == bi) {
        v[c] = -1e38f;
      }
    }
  }

  if (lane < 10) {
    const float w_out = params.renormalize ? (my_top_v / top_sum) : (my_top_v * inv_sum_all);
    params.out_weights[m * 10 + lane] = w_out;
    params.out_ids[m * 10 + lane] = my_top_i;
  }

  PDLTriggerSecondary<kUsePDL>();
}


// V4 Single-launch fused router GEMV + topk10 (mode=4):
// 128 CTAs x 320 threads (1 full wave on 188 SMs, 0 K-loop, 4 rows/CTA).
// Last arriving CTA (atomicAdd == 127 after __threadfence) resets counter to 0
// and runs parallel 1-warp-per-token topk10 directly from L2 (ld.global.cg)
// before triggering PDLTriggerSecondary for downstream w13.
template <int kM, bool kUsePDL>
__global__ __launch_bounds__(320) void router_gemv_topk10_fused_128_320t_pdl_kernel(
    const RouterGemvTopkParams __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t K = 2560;
  constexpr uint32_t N = 512;
  const uint32_t n0 = blockIdx.x * 4;
  const uint32_t tid = threadIdx.x;   // 0..319
  const uint32_t warp_id = tid >> 5;  // 0..9
  const uint32_t lane = tid & 31;
  const uint32_t t_off = tid << 3;    // tid * 8 bf16 (320 * 8 = 2560)

  const __nv_bfloat16* __restrict__ w0 = params.w + static_cast<int64_t>(n0) * K + t_off;
  const __nv_bfloat16* __restrict__ w1 = w0 + K;
  const __nv_bfloat16* __restrict__ w2 = w0 + 2 * K;
  const __nv_bfloat16* __restrict__ w3 = w0 + 3 * K;

  // Pre-PDL static weight prefetch (plain loads pinned above ACQBULK).
  const uint4 wv0 = sm120_ld_stream_u4(w0);
  const uint4 wv1 = sm120_ld_stream_u4(w1);
  const uint4 wv2 = sm120_ld_stream_u4(w2);
  const uint4 wv3 = sm120_ld_stream_u4(w3);

  PDLWaitPrimary<kUsePDL>();

  float a0[kM], a1[kM], a2[kM], a3[kM];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
    const uint4 xv = *reinterpret_cast<const uint4*>(
        params.x + static_cast<int64_t>(m) * K + t_off);
    a0[m] = router_bf16_dot8(xv, wv0);
    a1[m] = router_bf16_dot8(xv, wv1);
    a2[m] = router_bf16_dot8(xv, wv2);
    a3[m] = router_bf16_dot8(xv, wv3);
  }

  __shared__ float smem[4][10][kM];
  __shared__ uint32_t s_is_last;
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
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 10; ++w) tot += smem[r][w][m];
    params.logits_buf[m * N + n0 + r] = __bfloat162float(__float2bfloat16(tot));
  }
  __threadfence();
  __syncthreads();

  if (tid == 0) {
    uint32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev) : "l"(params.done_counter) : "memory");
    s_is_last = (prev == 127u) ? 1u : 0u;
    if (prev == 127u) {
      *params.done_counter = 0u;
    }
  }
  __syncthreads();

  if (!s_is_last) {
    return;
  }

  // Last arriving CTA runs 1 warp per token (10 warps; loops for kM > 10) in parallel.
  for (uint32_t m = warp_id; m < static_cast<uint32_t>(kM); m += 10u) {
    const uint4* lrow_u4 = reinterpret_cast<const uint4*>(params.logits_buf + m * 512);
    float v[16];
    float lmax = -1e38f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4 lv = ld_global_cg_u4(lrow_u4 + j * 32 + lane);
      const float* fp = reinterpret_cast<const float*>(&lv);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float x = fp[e];
        x = (x == x) ? x : -1e30f;
        v[j * 4 + e] = x;
        lmax = fmaxf(lmax, x);
      }
    }
#pragma unroll
    for (int off_s = 16; off_s > 0; off_s >>= 1) {
      lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off_s));
    }
    const float row_max = lmax;

    float inv_sum_all = 1.0f;
    if (!params.renormalize) {
      float es = 0.0f;
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        es += __expf(v[c] - row_max);
      }
      es = warp::reduce_sum(es);
      inv_sum_all = 1.0f / es;
    }

    const int32_t base_idx = static_cast<int32_t>(lane * 4);
    float my_top_v = 0.0f;
    int32_t my_top_i = 0;
    float top_sum = 0.0f;

#pragma unroll
    for (int k = 0; k < 10; ++k) {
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
      if (lane == static_cast<uint32_t>(k)) {
        my_top_v = ev;
        my_top_i = bi;
      }

#pragma unroll
      for (int c = 0; c < 16; ++c) {
        if (base_idx + ((c >> 2) * 128) + (c & 3) == bi) {
          v[c] = -1e38f;
        }
      }
    }

    if (lane < 10) {
      const float w_out = params.renormalize ? (my_top_v / top_sum) : (my_top_v * inv_sum_all);
      params.out_weights[m * 10 + lane] = w_out;
      params.out_ids[m * 10 + lane] = my_top_i;
    }
  }
  __threadfence();
  __syncthreads();
  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct RouterGemvTopk10Kernel {
  template <int kM>
  static void dispatch_stage1(const RouterGemvTopkParams& params, int64_t mode, DLDevice dev) {
    using namespace host;
    if (mode == 1 || mode == 2) {
      LaunchKernel(dim3(256), 160, dev).enable_pdl(kUsePDL)(
          router_gemv_256_pdl_kernel<kM, kUsePDL>, params);
    } else if (mode == 3) {
      LaunchKernel(dim3(128), 160, dev).enable_pdl(kUsePDL)(
          router_gemv_128_160t_pdl_kernel<kM, kUsePDL>, params);
    } else {
      // mode == 0 (v2 default): 1-wave 128 CTAs x 320 threads (4 rows/CTA, 0 K-loop)
      LaunchKernel(dim3(128), 320, dev).enable_pdl(kUsePDL)(
          router_gemv_128_320t_pdl_kernel<kM, kUsePDL>, params);
    }
  }

  template <int kM>
  static void dispatch_fused(const RouterGemvTopkParams& params, DLDevice dev) {
    using namespace host;
    LaunchKernel(dim3(128), 320, dev).enable_pdl(kUsePDL)(
        router_gemv_topk10_fused_128_320t_pdl_kernel<kM, kUsePDL>, params);
  }

  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView logits_buf,
      const tvm::ffi::TensorView out_weights,
      const tvm::ffi::TensorView out_ids,
      const tvm::ffi::TensorView done_counter,
      int64_t renormalize,
      int64_t mode) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M_, 2560}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({512, 2560}).with_dtype<bf16_t>().with_device(device).verify(w);
    TensorMatcher({M_, 512}).with_dtype<fp32_t>().with_device(device).verify(logits_buf);
    TensorMatcher({M_, 10}).with_dtype<fp32_t>().with_device(device).verify(out_weights);
    TensorMatcher({M_, 10}).with_dtype<int32_t>().with_device(device).verify(out_ids);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(done_counter);
    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    RuntimeCheck(M >= 1 && M <= 16, "M must be in 1..16");
    const RouterGemvTopkParams params{
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const __nv_bfloat16*>(w.data_ptr()),
        static_cast<float*>(logits_buf.data_ptr()),
        static_cast<float*>(out_weights.data_ptr()),
        static_cast<int32_t*>(out_ids.data_ptr()),
        static_cast<uint32_t*>(done_counter.data_ptr()),
        M, static_cast<int32_t>(renormalize)};
    auto dev = device.unwrap();
    if (mode == 4) {
      switch (M) {
        case 1: dispatch_fused<1>(params, dev); break;
        case 2: dispatch_fused<2>(params, dev); break;
        case 3: dispatch_fused<3>(params, dev); break;
        case 4: dispatch_fused<4>(params, dev); break;
        case 5: dispatch_fused<5>(params, dev); break;
        case 6: dispatch_fused<6>(params, dev); break;
        case 7: dispatch_fused<7>(params, dev); break;
        case 8: dispatch_fused<8>(params, dev); break;
        case 9: dispatch_fused<9>(params, dev); break;
        case 10: dispatch_fused<10>(params, dev); break;
        case 11: dispatch_fused<11>(params, dev); break;
        case 12: dispatch_fused<12>(params, dev); break;
        case 13: dispatch_fused<13>(params, dev); break;
        case 14: dispatch_fused<14>(params, dev); break;
        case 15: dispatch_fused<15>(params, dev); break;
        case 16: dispatch_fused<16>(params, dev); break;
      }
      return;
    }
    switch (M) {
      case 1: dispatch_stage1<1>(params, mode, dev); break;
      case 2: dispatch_stage1<2>(params, mode, dev); break;
      case 3: dispatch_stage1<3>(params, mode, dev); break;
      case 4: dispatch_stage1<4>(params, mode, dev); break;
      case 5: dispatch_stage1<5>(params, mode, dev); break;
      case 6: dispatch_stage1<6>(params, mode, dev); break;
      case 7: dispatch_stage1<7>(params, mode, dev); break;
      case 8: dispatch_stage1<8>(params, mode, dev); break;
      case 9: dispatch_stage1<9>(params, mode, dev); break;
      case 10: dispatch_stage1<10>(params, mode, dev); break;
      case 11: dispatch_stage1<11>(params, mode, dev); break;
      case 12: dispatch_stage1<12>(params, mode, dev); break;
      case 13: dispatch_stage1<13>(params, mode, dev); break;
      case 14: dispatch_stage1<14>(params, mode, dev); break;
      case 15: dispatch_stage1<15>(params, mode, dev); break;
      case 16: dispatch_stage1<16>(params, mode, dev); break;
    }
    if (mode == 1) {
      LaunchKernel(dim3(M), 128, dev).enable_pdl(kUsePDL)(
          router_topk10_4warp_pdl_kernel<kUsePDL>, params);
    } else {
      LaunchKernel(dim3(M), 32, dev).enable_pdl(kUsePDL)(
          router_topk10_1warp_pdl_kernel<kUsePDL>, params);
    }
  }

  static void run_gemv_only(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView logits_buf) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M_, 2560}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({512, 2560}).with_dtype<bf16_t>().with_device(device).verify(w);
    TensorMatcher({M_, 512}).with_dtype<fp32_t>().with_device(device).verify(logits_buf);
    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    RuntimeCheck(M >= 1 && M <= 16, "M must be in 1..16");
    const RouterGemvTopkParams params{
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const __nv_bfloat16*>(w.data_ptr()),
        static_cast<float*>(logits_buf.data_ptr()),
        nullptr,
        nullptr,
        nullptr,
        M,
        1};
    auto dev = device.unwrap();
    switch (M) {
      case 1: LaunchKernel(dim3(128), 320, dev).enable_pdl(kUsePDL)(router_gemv_128_320t_pdl_kernel<1, kUsePDL>, params); break;
      case 2: LaunchKernel(dim3(128), 320, dev).enable_pdl(kUsePDL)(router_gemv_128_320t_pdl_kernel<2, kUsePDL>, params); break;
      case 3: LaunchKernel(dim3(128), 320, dev).enable_pdl(kUsePDL)(router_gemv_128_320t_pdl_kernel<3, kUsePDL>, params); break;
      case 4: LaunchKernel(dim3(128), 320, dev).enable_pdl(kUsePDL)(router_gemv_128_320t_pdl_kernel<4, kUsePDL>, params); break;
      case 5: LaunchKernel(dim3(128), 320, dev).enable_pdl(kUsePDL)(router_gemv_128_320t_pdl_kernel<5, kUsePDL>, params); break;
      case 6: LaunchKernel(dim3(128), 320, dev).enable_pdl(kUsePDL)(router_gemv_128_320t_pdl_kernel<6, kUsePDL>, params); break;
      case 7: LaunchKernel(dim3(128), 320, dev).enable_pdl(kUsePDL)(router_gemv_128_320t_pdl_kernel<7, kUsePDL>, params); break;
      case 8: LaunchKernel(dim3(128), 320, dev).enable_pdl(kUsePDL)(router_gemv_128_320t_pdl_kernel<8, kUsePDL>, params); break;
      case 9: LaunchKernel(dim3(128), 320, dev).enable_pdl(kUsePDL)(router_gemv_128_320t_pdl_kernel<9, kUsePDL>, params); break;
      case 10: LaunchKernel(dim3(128), 320, dev).enable_pdl(kUsePDL)(router_gemv_128_320t_pdl_kernel<10, kUsePDL>, params); break;
      case 11: LaunchKernel(dim3(128), 320, dev).enable_pdl(kUsePDL)(router_gemv_128_320t_pdl_kernel<11, kUsePDL>, params); break;
      case 12: LaunchKernel(dim3(128), 320, dev).enable_pdl(kUsePDL)(router_gemv_128_320t_pdl_kernel<12, kUsePDL>, params); break;
      case 13: LaunchKernel(dim3(128), 320, dev).enable_pdl(kUsePDL)(router_gemv_128_320t_pdl_kernel<13, kUsePDL>, params); break;
      case 14: LaunchKernel(dim3(128), 320, dev).enable_pdl(kUsePDL)(router_gemv_128_320t_pdl_kernel<14, kUsePDL>, params); break;
      case 15: LaunchKernel(dim3(128), 320, dev).enable_pdl(kUsePDL)(router_gemv_128_320t_pdl_kernel<15, kUsePDL>, params); break;
      case 16: LaunchKernel(dim3(128), 320, dev).enable_pdl(kUsePDL)(router_gemv_128_320t_pdl_kernel<16, kUsePDL>, params); break;
    }
  }
};
}  // namespace sglang
