#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cstdint>

namespace sglang {

struct Qwen4PlePostSm120Params {
  const __nv_bfloat16* __restrict__ key;           // [B, 10240]
  const __nv_bfloat16* __restrict__ query;         // [B, 10240]
  const __nv_bfloat16* __restrict__ value;         // [B, 2560]
  const __nv_bfloat16* __restrict__ norm_key_w;    // [10240]
  const __nv_bfloat16* __restrict__ norm_query_w;  // [10240]
  const __nv_bfloat16* __restrict__ norm_conv_w;   // [10240]
  const __nv_bfloat16* __restrict__ conv_w;        // [10240, 4]
  __nv_bfloat16* __restrict__ conv_state;          // [num_slots, 10240, 9]
  const int64_t* __restrict__ state_indices;       // [B]
  const void* __restrict__ track_indices;          // [B] int64 or int32 (optional)
  const bool* __restrict__ track_mask;             // [B] bool (optional)
  __nv_bfloat16* __restrict__ gv_buf;              // [B, 10240] scratch
  __nv_bfloat16* __restrict__ gvn_buf;             // [B, 10240] scratch
  __nv_bfloat16* __restrict__ out;                 // [B, 10240]
  float eps;
  uint32_t B;
  uint32_t track_is_i32;
};

SGL_DEVICE __nv_bfloat16 rne_bf16(float v) {
  return __float2bfloat16(v);
}

SGL_DEVICE float round_bf16_f32(float v) {
  return __bfloat162float(__float2bfloat16(v));
}

// Stage 1 (4*B CTAs x 320t): norm_key + norm_query + dot/sqrt(2560) + signed_sqrt + sigmoid +
//                            gate*value + norm_conv. Writes gv_buf & gvn_buf for Stage 2 via PDL!
template <bool kUsePDL>
__global__ __launch_bounds__(320) void qwen4_ple_stage1_norm_gate_sm120_kernel(
    const Qwen4PlePostSm120Params __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t kHidden = 2560;
  constexpr uint32_t kChannels = 10240;
  constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);
  constexpr float kInvSqrtHidden = 0.01976423537605237f;

  const uint32_t bid = blockIdx.x;
  const uint32_t b = bid >> 2;
  const uint32_t g = bid & 3;
  if (b >= params.B) return;

  const uint32_t tid = threadIdx.x;  // 0..319
  const uint32_t wid = tid >> 5;     // 0..9
  const uint32_t lane = tid & 31;    // 0..31
  const uint32_t col_base = tid << 3;
  const uint32_t ch_base = g * kHidden + col_base;

  // Pre-PDL static weight prefetches
  const uint4 nkw_u4 = *reinterpret_cast<const uint4*>(params.norm_key_w + ch_base);
  const uint4 nqw_u4 = *reinterpret_cast<const uint4*>(params.norm_query_w + ch_base);
  const uint4 ncw_u4 = *reinterpret_cast<const uint4*>(params.norm_conv_w + ch_base);

  PDLWaitPrimary<kUsePDL>();

  const int64_t bg_off = static_cast<int64_t>(b) * kChannels + ch_base;
  const uint4 k_u4 = *reinterpret_cast<const uint4*>(params.key + bg_off);
  const uint4 q_u4 = *reinterpret_cast<const uint4*>(params.query + bg_off);
  const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&k_u4);
  const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&q_u4);

  float kf[8], qf[8];
  float sq_k = 0.0f, sq_q = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 fk = __bfloat1622float2(k2[i]);
    float2 fq = __bfloat1622float2(q2[i]);
    kf[2 * i] = fk.x;
    kf[2 * i + 1] = fk.y;
    qf[2 * i] = fq.x;
    qf[2 * i + 1] = fq.y;
    sq_k = fmaf(fk.x, fk.x, fmaf(fk.y, fk.y, sq_k));
    sq_q = fmaf(fq.x, fq.x, fmaf(fq.y, fq.y, sq_q));
  }

  __shared__ float smem[2][10];
  sq_k = warp::reduce_sum(sq_k);
  sq_q = warp::reduce_sum(sq_q);
  if (lane == 0) {
    smem[0][wid] = sq_k;
    smem[1][wid] = sq_q;
  }
  __syncthreads();

  float tot_k = 0.0f, tot_q = 0.0f;
#pragma unroll
  for (int w = 0; w < 10; ++w) {
    tot_k += smem[0][w];
    tot_q += smem[1][w];
  }
  const float inv_rms_k = rsqrtf(tot_k * kInvHidden + params.eps);
  const float inv_rms_q = rsqrtf(tot_q * kInvHidden + params.eps);

  const __nv_bfloat162* nkw2 = reinterpret_cast<const __nv_bfloat162*>(&nkw_u4);
  const __nv_bfloat162* nqw2 = reinterpret_cast<const __nv_bfloat162*>(&nqw_u4);
  float dot_p = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 wk = __bfloat1622float2(nkw2[i]);
    float2 wq = __bfloat1622float2(nqw2[i]);
    float kn0 = round_bf16_f32(kf[2 * i] * inv_rms_k * (wk.x + 1.0f));
    float kn1 = round_bf16_f32(kf[2 * i + 1] * inv_rms_k * (wk.y + 1.0f));
    float qn0 = round_bf16_f32(qf[2 * i] * inv_rms_q * (wq.x + 1.0f));
    float qn1 = round_bf16_f32(qf[2 * i + 1] * inv_rms_q * (wq.y + 1.0f));
    dot_p += round_bf16_f32(kn0 * qn0) + round_bf16_f32(kn1 * qn1);
  }
  dot_p = warp::reduce_sum(dot_p);
  if (lane == 0) smem[0][wid] = dot_p;
  __syncthreads();

  float dot_tot = 0.0f;
#pragma unroll
  for (int w = 0; w < 10; ++w) dot_tot += smem[0][w];

  const float gate_in = round_bf16_f32(round_bf16_f32(dot_tot) * kInvSqrtHidden);
  const float mag = fmaxf(fabsf(gate_in), 1.0e-6f);
  const float root = round_bf16_f32(sqrtf(mag));
  const float sign = (gate_in > 0.0f) ? 1.0f : ((gate_in < 0.0f) ? -1.0f : 0.0f);
  const float trans = round_bf16_f32(root * sign);
  const float act = round_bf16_f32(1.0f / (1.0f + __expf(-trans)));

  const uint4 v_u4 = *reinterpret_cast<const uint4*>(
      params.value + static_cast<int64_t>(b) * kHidden + col_base);
  const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v_u4);

  uint4 gv_u4;
  __nv_bfloat16* gv_bf = reinterpret_cast<__nv_bfloat16*>(&gv_u4);
  float gvf[8];
  float sq_gv = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 fv = __bfloat1622float2(v2[i]);
    __nv_bfloat16 b0 = rne_bf16(act * fv.x);
    __nv_bfloat16 b1 = rne_bf16(act * fv.y);
    gv_bf[2 * i] = b0;
    gv_bf[2 * i + 1] = b1;
    float g0 = __bfloat162float(b0);
    float g1 = __bfloat162float(b1);
    gvf[2 * i] = g0;
    gvf[2 * i + 1] = g1;
    sq_gv = fmaf(g0, g0, fmaf(g1, g1, sq_gv));
  }
  sq_gv = warp::reduce_sum(sq_gv);
  if (lane == 0) smem[0][wid] = sq_gv;
  __syncthreads();

  float tot_gv = 0.0f;
#pragma unroll
  for (int w = 0; w < 10; ++w) tot_gv += smem[0][w];
  const float inv_rms_c = rsqrtf(tot_gv * kInvHidden + params.eps);

  const __nv_bfloat162* ncw2 = reinterpret_cast<const __nv_bfloat162*>(&ncw_u4);
  uint4 gvn_u4;
  __nv_bfloat16* gvn_bf = reinterpret_cast<__nv_bfloat16*>(&gvn_u4);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 wc = __bfloat1622float2(ncw2[i]);
    gvn_bf[2 * i] = rne_bf16(gvf[2 * i] * inv_rms_c * (wc.x + 1.0f));
    gvn_bf[2 * i + 1] = rne_bf16(gvf[2 * i + 1] * inv_rms_c * (wc.y + 1.0f));
  }

  *reinterpret_cast<uint4*>(params.gv_buf + bg_off) = gv_u4;
  *reinterpret_cast<uint4*>(params.gvn_buf + bg_off) = gvn_u4;
  PDLTriggerSecondary<kUsePDL>();
}

// Stage 2 (80*B CTAs x 128t = 128 channels/CTA, 100% coalesced uint4 SMEM staging!):
// Prefetches conv_w AND conv_state BEFORE PDLWaitPrimary (conv_state is ready from prior step!!)!
// Then waits on Stage 1 (gv_buf, gvn_buf), runs dilated conv1d(k=4,d=3), updates conv_state +
// optional track snapshot with 100% coalesced uint4 stores, and writes gv + silu(conv)!
template <bool kHasTrack, bool kUsePDL>
__global__ __launch_bounds__(128) void qwen4_ple_stage2_conv_sm120_kernel(
    const Qwen4PlePostSm120Params __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t kChannels = 10240;
  constexpr uint32_t kCtaCh = 128;
  constexpr uint32_t kCtasPerB = kChannels / kCtaCh;  // 80
  constexpr uint32_t kStateLen = 9;
  constexpr uint32_t kStateU4 = (kCtaCh * kStateLen) / 8;  // 144 uint4s = 2304 B

  const uint32_t b = blockIdx.y;
  const uint32_t ch_blk = blockIdx.x;  // 0..79
  const uint32_t tid = threadIdx.x;    // 0..127
  const uint32_t ch = ch_blk * kCtaCh + tid;

  // PRE-PDL static conv_w + prior-step conv_state coalesced uint4 load into SMEM!!
  const uint2 cw_u2 = *reinterpret_cast<const uint2*>(
      params.conv_w + static_cast<int64_t>(ch) * 4);
  const int64_t s_idx = params.state_indices[b];
  int64_t t_idx = -1;
  if constexpr (kHasTrack) {
    if (params.track_mask[b]) {
      t_idx = params.track_is_i32
                  ? static_cast<int64_t>(static_cast<const int32_t*>(params.track_indices)[b])
                  : static_cast<const int64_t*>(params.track_indices)[b];
    }
  }

  __shared__ alignas(16) __nv_bfloat16 s_st[kCtaCh * kStateLen];  // 2304 B
  const int64_t blk_state_off = static_cast<int64_t>(ch_blk * kCtaCh) * kStateLen;
  __nv_bfloat16* s_base = params.conv_state + s_idx * static_cast<int64_t>(kChannels) * kStateLen + blk_state_off;
  uint4* s_u4_src = reinterpret_cast<uint4*>(s_base);
  uint4* smem_u4 = reinterpret_cast<uint4*>(s_st);
  // 128 threads load 144 coalesced uint4s (2 transactions!) BEFORE PDLWaitPrimary!
  smem_u4[tid] = s_u4_src[tid];
  if (tid < kStateU4 - 128) {
    smem_u4[128 + tid] = s_u4_src[128 + tid];
  }
  __syncthreads();

  PDLWaitPrimary<kUsePDL>();

  const int64_t elem_off = static_cast<int64_t>(b) * kChannels + ch;
  const __nv_bfloat16 gvn_bf = params.gvn_buf[elem_off];
  const float gvn_f = __bfloat162float(gvn_bf);
  const float gv_f = __bfloat162float(params.gv_buf[elem_off]);

  const __nv_bfloat16* cw_bf = reinterpret_cast<const __nv_bfloat16*>(&cw_u2);
  __nv_bfloat16* my_st = s_st + tid * kStateLen;

  __nv_bfloat16 st[kStateLen];
#pragma unroll
  for (int t = 0; t < kStateLen; ++t) st[t] = my_st[t];

  float cv = __bfloat162float(st[0]) * __bfloat162float(cw_bf[0]) +
             __bfloat162float(st[3]) * __bfloat162float(cw_bf[1]) +
             __bfloat162float(st[6]) * __bfloat162float(cw_bf[2]) +
             gvn_f * __bfloat162float(cw_bf[3]);
  cv = round_bf16_f32(cv);
  const float silu_cv = round_bf16_f32(cv / (1.0f + __expf(-cv)));
  params.out[elem_off] = rne_bf16(gv_f + silu_cv);

  // Shift state in SMEM and write back with 100% coalesced uint4 stores!
#pragma unroll
  for (int t = 0; t < kStateLen - 1; ++t) my_st[t] = st[t + 1];
  my_st[kStateLen - 1] = gvn_bf;
  __syncthreads();

  if (s_idx != 0) {
    s_u4_src[tid] = smem_u4[tid];
    if (tid < kStateU4 - 128) {
      s_u4_src[128 + tid] = smem_u4[128 + tid];
    }
  }
  if constexpr (kHasTrack) {
    if (t_idx > 0 && t_idx != s_idx) {
      __nv_bfloat16* t_base =
          params.conv_state + t_idx * static_cast<int64_t>(kChannels) * kStateLen + blk_state_off;
      uint4* t_u4_dst = reinterpret_cast<uint4*>(t_base);
      t_u4_dst[tid] = smem_u4[tid];
      if (tid < kStateU4 - 128) {
        t_u4_dst[128 + tid] = smem_u4[128 + tid];
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct Qwen4PlePostSm120Kernel {
  static void run(
      const tvm::ffi::TensorView key,
      const tvm::ffi::TensorView query,
      const tvm::ffi::TensorView value,
      const tvm::ffi::TensorView norm_key_w,
      const tvm::ffi::TensorView norm_query_w,
      const tvm::ffi::TensorView norm_conv_w,
      const tvm::ffi::TensorView conv_w,
      const tvm::ffi::TensorView conv_state,
      const tvm::ffi::TensorView state_indices,
      const tvm::ffi::TensorView gv_buf,
      const tvm::ffi::TensorView gvn_buf,
      const tvm::ffi::TensorView out,
      double eps) {
    using namespace host;
    const auto dev = key.device();
    const uint32_t B = static_cast<uint32_t>(key.size(0));
    if (B == 0) return;
    const Qwen4PlePostSm120Params p{
        .key = static_cast<const __nv_bfloat16*>(key.data_ptr()),
        .query = static_cast<const __nv_bfloat16*>(query.data_ptr()),
        .value = static_cast<const __nv_bfloat16*>(value.data_ptr()),
        .norm_key_w = static_cast<const __nv_bfloat16*>(norm_key_w.data_ptr()),
        .norm_query_w = static_cast<const __nv_bfloat16*>(norm_query_w.data_ptr()),
        .norm_conv_w = static_cast<const __nv_bfloat16*>(norm_conv_w.data_ptr()),
        .conv_w = static_cast<const __nv_bfloat16*>(conv_w.data_ptr()),
        .conv_state = static_cast<__nv_bfloat16*>(conv_state.data_ptr()),
        .state_indices = static_cast<const int64_t*>(state_indices.data_ptr()),
        .track_indices = nullptr,
        .track_mask = nullptr,
        .gv_buf = static_cast<__nv_bfloat16*>(gv_buf.data_ptr()),
        .gvn_buf = static_cast<__nv_bfloat16*>(gvn_buf.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .eps = static_cast<float>(eps),
        .B = B,
        .track_is_i32 = 0,
    };
    LaunchKernel(dim3(4 * B), 320, dev).enable_pdl(kUsePDL)(
        qwen4_ple_stage1_norm_gate_sm120_kernel<kUsePDL>, p);
    LaunchKernel(dim3(80, B), 128, dev).enable_pdl(kUsePDL)(
        qwen4_ple_stage2_conv_sm120_kernel<false, kUsePDL>, p);
  }

  static void run_with_track(
      const tvm::ffi::TensorView key,
      const tvm::ffi::TensorView query,
      const tvm::ffi::TensorView value,
      const tvm::ffi::TensorView norm_key_w,
      const tvm::ffi::TensorView norm_query_w,
      const tvm::ffi::TensorView norm_conv_w,
      const tvm::ffi::TensorView conv_w,
      const tvm::ffi::TensorView conv_state,
      const tvm::ffi::TensorView state_indices,
      const tvm::ffi::TensorView track_indices,
      const tvm::ffi::TensorView track_mask,
      const tvm::ffi::TensorView gv_buf,
      const tvm::ffi::TensorView gvn_buf,
      const tvm::ffi::TensorView out,
      double eps,
      int64_t track_is_i32) {
    using namespace host;
    const auto dev = key.device();
    const uint32_t B = static_cast<uint32_t>(key.size(0));
    if (B == 0) return;
    const Qwen4PlePostSm120Params p{
        .key = static_cast<const __nv_bfloat16*>(key.data_ptr()),
        .query = static_cast<const __nv_bfloat16*>(query.data_ptr()),
        .value = static_cast<const __nv_bfloat16*>(value.data_ptr()),
        .norm_key_w = static_cast<const __nv_bfloat16*>(norm_key_w.data_ptr()),
        .norm_query_w = static_cast<const __nv_bfloat16*>(norm_query_w.data_ptr()),
        .norm_conv_w = static_cast<const __nv_bfloat16*>(norm_conv_w.data_ptr()),
        .conv_w = static_cast<const __nv_bfloat16*>(conv_w.data_ptr()),
        .conv_state = static_cast<__nv_bfloat16*>(conv_state.data_ptr()),
        .state_indices = static_cast<const int64_t*>(state_indices.data_ptr()),
        .track_indices = track_indices.data_ptr(),
        .track_mask = static_cast<const bool*>(track_mask.data_ptr()),
        .gv_buf = static_cast<__nv_bfloat16*>(gv_buf.data_ptr()),
        .gvn_buf = static_cast<__nv_bfloat16*>(gvn_buf.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .eps = static_cast<float>(eps),
        .B = B,
        .track_is_i32 = static_cast<uint32_t>(track_is_i32),
    };
    LaunchKernel(dim3(4 * B), 320, dev).enable_pdl(kUsePDL)(
        qwen4_ple_stage1_norm_gate_sm120_kernel<kUsePDL>, p);
    LaunchKernel(dim3(80, B), 128, dev).enable_pdl(kUsePDL)(
        qwen4_ple_stage2_conv_sm120_kernel<true, kUsePDL>, p);
  }
};

}  // namespace sglang
