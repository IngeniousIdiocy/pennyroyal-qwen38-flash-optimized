#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cstdint>

namespace sglang {

struct FusedConv1dGdnDecodeParams {
  const __nv_bfloat16* __restrict__ mixed_qkv;
  __nv_bfloat16* __restrict__ conv_state;
  const __nv_bfloat16* __restrict__ conv_w;
  const __nv_bfloat16* __restrict__ conv_b;
  const __nv_bfloat16* __restrict__ a;
  const __nv_bfloat16* __restrict__ b;
  const float* __restrict__ A_log;
  const void* __restrict__ dt_bias;
  __nv_bfloat16* __restrict__ ssm_state;
  const int32_t* __restrict__ cache_indices;
  const __nv_bfloat16* __restrict__ z;
  const void* __restrict__ norm_w;
  __nv_bfloat16* __restrict__ out;
  float* __restrict__ y_scratch;
  float* __restrict__ sq_scratch;
  uint32_t* __restrict__ done_v;
  uint32_t* __restrict__ done_qk;
  int64_t conv_s_b, conv_s_c, conv_s_l;
  int64_t conv_w_c, conv_w_l;
  int64_t ssm_s_b, ssm_s_h, ssm_s_v;
  int64_t z_stride_h;
  float eps;
  float scale;
  int32_t pad_slot_id;
};

__device__ __forceinline__ void unpack_bf16x8(uint4 u, float out8[8]) {
  const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __bfloat1622float2(p2[i]);
    out8[2 * i + 0] = f.x;
    out8[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float in8[8]) {
  uint4 u;
  __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    p2[i] = __floats2bfloat162_rn(in8[2 * i + 0], in8[2 * i + 1]);
  }
  return u;
}

__device__ __forceinline__ float half_warp_reduce_sum(float v, uint32_t mask = 0xffffffffu) {
  v += __shfl_xor_sync(mask, v, 8);
  v += __shfl_xor_sync(mask, v, 4);
  v += __shfl_xor_sync(mask, v, 2);
  v += __shfl_xor_sync(mask, v, 1);
  return v;
}

// V3: Full 128-bit LDG.128 / STG.128 (uint4 = 8 BF16 per lane, 16 lanes = 128 K-dims)!
// 128 threads = 8 half-warps per CTA!
// - kNumVTiles == 4: 192 CTAs, kTileV=32 -> 4 V-rows per half-warp (100% prefetched before ACQBULK!)
// - kNumVTiles == 8: 384 CTAs, kTileV=16 -> 2 V-rows per half-warp (100% prefetched before ACQBULK!)
template <int kNumVTiles, bool kFuseGatedNorm, bool kDtBiasIsFp32, bool kNormWIsFp32, bool kIsSigmoid, bool kUsePDL>
__global__ __launch_bounds__(128) void fused_conv1d_gdn_decode_sm120_v3_kernel(
    const FusedConv1dGdnDecodeParams __grid_constant__ params) {
  using namespace device;
  static_assert(kNumVTiles == 4 || kNumVTiles == 8);
  constexpr int kTileV = 128 / kNumVTiles;           // 32 or 16
  constexpr int kRowsPerHW = kTileV / 8;             // 4 or 2
  constexpr uint32_t kCtasPerKHead = 3 * kNumVTiles; // 12 or 24

  const uint32_t i_hv = blockIdx.x;   // 0..47
  const uint32_t i_v = blockIdx.y;    // 0..kNumVTiles-1
  const uint32_t i_h = i_hv / 3u;     // 0..15
  const uint32_t tid = threadIdx.x;   // 0..127
  const uint32_t hw_id = tid >> 4;    // 0..7 (half-warp ID)
  const uint32_t hlane = tid & 15;    // 0..15 (16 lanes x 8 elems = 128 K-dims!)
  const uint32_t k_off = hlane * 8;

  // --- STATIC PRE-PDL PREFETCHES ---
  const int32_t slot = params.cache_indices[0];
  if (slot == params.pad_slot_id || slot < 0) {
    PDLWaitPrimary<kUsePDL>();
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  __nv_bfloat16* __restrict__ cs_slot =
      params.conv_state + static_cast<int64_t>(slot) * params.conv_s_b;
  const int32_t q_ch = static_cast<int32_t>(i_h) * 128 + static_cast<int32_t>(tid);
  const int32_t k_ch = 2048 + q_ch;
  const int32_t v_base = 4096 + static_cast<int32_t>(i_hv) * 128 + static_cast<int32_t>(i_v) * kTileV;

  const __nv_bfloat16* csq_p = cs_slot + static_cast<int64_t>(q_ch) * params.conv_s_c;
  const __nv_bfloat16* cwq_p = params.conv_w + static_cast<int64_t>(q_ch) * params.conv_w_c;
  const __nv_bfloat16 q_s1 = csq_p[params.conv_s_l];
  const __nv_bfloat16 q_s2 = csq_p[2 * params.conv_s_l];
  const float qw3 = __bfloat162float(cwq_p[3 * params.conv_w_l]);
  const float q_pre = fmaf(__bfloat162float(csq_p[0]), __bfloat162float(cwq_p[0]),
                      fmaf(__bfloat162float(q_s1), __bfloat162float(cwq_p[params.conv_w_l]),
                           __bfloat162float(q_s2) * __bfloat162float(cwq_p[2 * params.conv_w_l])));

  const __nv_bfloat16* csk_p = cs_slot + static_cast<int64_t>(k_ch) * params.conv_s_c;
  const __nv_bfloat16* cwk_p = params.conv_w + static_cast<int64_t>(k_ch) * params.conv_w_c;
  const __nv_bfloat16 k_s1 = csk_p[params.conv_s_l];
  const __nv_bfloat16 k_s2 = csk_p[2 * params.conv_s_l];
  const float kw3 = __bfloat162float(cwk_p[3 * params.conv_w_l]);
  const float k_pre = fmaf(__bfloat162float(csk_p[0]), __bfloat162float(cwk_p[0]),
                      fmaf(__bfloat162float(k_s1), __bfloat162float(cwk_p[params.conv_w_l]),
                           __bfloat162float(k_s2) * __bfloat162float(cwk_p[2 * params.conv_w_l])));

  __nv_bfloat16 v_s1{}, v_s2{};
  float vw3 = 0.0f, v_pre = 0.0f;
  if (tid < kTileV) {
    const int32_t v_ch = v_base + static_cast<int32_t>(tid);
    const __nv_bfloat16* csv_p = cs_slot + static_cast<int64_t>(v_ch) * params.conv_s_c;
    const __nv_bfloat16* cwv_p = params.conv_w + static_cast<int64_t>(v_ch) * params.conv_w_c;
    v_s1 = csv_p[params.conv_s_l];
    v_s2 = csv_p[2 * params.conv_s_l];
    vw3 = __bfloat162float(cwv_p[3 * params.conv_w_l]);
    v_pre = fmaf(__bfloat162float(csv_p[0]), __bfloat162float(cwv_p[0]),
            fmaf(__bfloat162float(v_s1), __bfloat162float(cwv_p[params.conv_w_l]),
                 __bfloat162float(v_s2) * __bfloat162float(cwv_p[2 * params.conv_w_l])));
  }

  const float neg_exp_A_log = -__expf(params.A_log[i_hv]);
  const float r_dt_bias = kDtBiasIsFp32
      ? static_cast<const float*>(params.dt_bias)[i_hv]
      : __bfloat162float(static_cast<const __nv_bfloat16*>(params.dt_bias)[i_hv]);

  // Prefetch 100% of this CTA's ssm_state via 128-bit LDG.128 BEFORE PDLWaitPrimary!
  __nv_bfloat16* __restrict__ h_head =
      params.ssm_state + static_cast<int64_t>(slot) * params.ssm_s_b +
      static_cast<int64_t>(i_hv) * params.ssm_s_h;
  const uint32_t v_local_base = hw_id * kRowsPerHW;
  const uint32_t v_glob_base = i_v * kTileV + v_local_base;
  __nv_bfloat16* hp[kRowsPerHW];
  uint4 hb[kRowsPerHW];
#pragma unroll
  for (int r = 0; r < kRowsPerHW; ++r) {
    hp[r] = h_head + static_cast<int64_t>(v_glob_base + r) * params.ssm_s_v + k_off;
    hb[r] = *reinterpret_cast<const uint4*>(hp[r]);
  }

  // --- WAIT FOR PRIMARY ---
  PDLWaitPrimary<kUsePDL>();

  __shared__ float s_q[128];
  __shared__ float s_k[128];
  __shared__ float s_v[kTileV];

  const __nv_bfloat16 q_xn = params.mixed_qkv[q_ch];
  const __nv_bfloat16 k_xn = params.mixed_qkv[k_ch];
  const float q_acc = fmaf(__bfloat162float(q_xn), qw3, q_pre);
  const float k_acc = fmaf(__bfloat162float(k_xn), kw3, k_pre);
  s_q[tid] = __bfloat162float(__float2bfloat16(q_acc / (1.0f + __expf(-q_acc))));
  s_k[tid] = __bfloat162float(__float2bfloat16(k_acc / (1.0f + __expf(-k_acc))));

  if (tid < kTileV) {
    const int32_t v_ch = v_base + static_cast<int32_t>(tid);
    const __nv_bfloat16 v_xn = params.mixed_qkv[v_ch];
    const float v_acc = fmaf(__bfloat162float(v_xn), vw3, v_pre);
    s_v[tid] = __bfloat162float(__float2bfloat16(v_acc / (1.0f + __expf(-v_acc))));
    __nv_bfloat16* cs_v = cs_slot + static_cast<int64_t>(v_ch) * params.conv_s_c;
    cs_v[0] = v_s1;
    cs_v[params.conv_s_l] = v_s2;
    cs_v[2 * params.conv_s_l] = v_xn;
  }
  __syncthreads();

  float r_q[8], r_k[8];
  const float4 qv0 = *reinterpret_cast<const float4*>(s_q + k_off);
  const float4 qv1 = *reinterpret_cast<const float4*>(s_q + k_off + 4);
  const float4 kv0 = *reinterpret_cast<const float4*>(s_k + k_off);
  const float4 kv1 = *reinterpret_cast<const float4*>(s_k + k_off + 4);
  r_q[0]=qv0.x; r_q[1]=qv0.y; r_q[2]=qv0.z; r_q[3]=qv0.w;
  r_q[4]=qv1.x; r_q[5]=qv1.y; r_q[6]=qv1.z; r_q[7]=qv1.w;
  r_k[0]=kv0.x; r_k[1]=kv0.y; r_k[2]=kv0.z; r_k[3]=kv0.w;
  r_k[4]=kv1.x; r_k[5]=kv1.y; r_k[6]=kv1.z; r_k[7]=kv1.w;

  float sum_q = 0.0f, sum_k = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    sum_q = fmaf(r_q[i], r_q[i], sum_q);
    sum_k = fmaf(r_k[i], r_k[i], sum_k);
  }
  sum_q = half_warp_reduce_sum(sum_q);
  sum_k = half_warp_reduce_sum(sum_k);
  const float inv_norm_q_scaled = rsqrtf(sum_q + 1e-6f) * params.scale;
  const float inv_norm_k = rsqrtf(sum_k + 1e-6f);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    r_q[i] *= inv_norm_q_scaled;
    r_k[i] *= inv_norm_k;
  }

  const float r_a = __bfloat162float(params.a[i_hv]);
  const float r_b = __bfloat162float(params.b[i_hv]);
  const float x_val = r_a + r_dt_bias;
  const float softplus_x = (x_val <= 20.0f) ? __logf(1.0f + __expf(x_val)) : x_val;
  const float r_g = __expf(neg_exp_A_log * softplus_x);
  const float r_beta = 1.0f / (1.0f + __expf(-r_b));

  __shared__ float s_o[kTileV];

  float h_reg[kRowsPerHW][8];
  float s_dot[kRowsPerHW];
#pragma unroll
  for (int r = 0; r < kRowsPerHW; ++r) {
    unpack_bf16x8(hb[r], h_reg[r]);
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      h_reg[r][i] *= r_g;
      h_reg[r][i + 1] *= r_g;
      s0 = fmaf(h_reg[r][i], r_k[i], s0);
      s1 = fmaf(h_reg[r][i + 1], r_k[i + 1], s1);
    }
    s_dot[r] = half_warp_reduce_sum(s0 + s1);
  }

#pragma unroll
  for (int r = 0; r < kRowsPerHW; ++r) {
    const float vn = (s_v[v_local_base + r] - s_dot[r]) * r_beta;
    float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      h_reg[r][i]     = fmaf(r_k[i], vn, h_reg[r][i]);
      h_reg[r][i + 1] = fmaf(r_k[i + 1], vn, h_reg[r][i + 1]);
      o0 = fmaf(h_reg[r][i], r_q[i], o0);
      o1 = fmaf(h_reg[r][i + 1], r_q[i + 1], o1);
    }
    *reinterpret_cast<uint4*>(hp[r]) = pack_bf16x8(h_reg[r]);
    const float ov = half_warp_reduce_sum(o0 + o1);
    if (hlane == 0) {
      if constexpr (kFuseGatedNorm) {
        s_o[v_local_base + r] = ov;
      } else {
        params.out[static_cast<int64_t>(i_hv) * 128 + v_glob_base + r] = __float2bfloat16(ov);
      }
    }
  }

  if constexpr (kFuseGatedNorm) {
    __syncthreads();
    if (tid < kTileV) {
      const float yv = __bfloat162float(__float2bfloat16(s_o[tid]));
      params.y_scratch[static_cast<int64_t>(i_hv) * 128 + i_v * kTileV + tid] = yv;
      float sq = yv * yv;
      if constexpr (kTileV == 32) {
        sq = warp::reduce_sum(sq);
      } else {
        sq = half_warp_reduce_sum(sq, 0x0000ffffu);
      }
      if (tid == 0) {
        atomicAdd(&params.sq_scratch[i_hv], sq);
      }
    }
    __syncthreads();
    __shared__ bool is_last_v;
    if (tid == 0) {
      __threadfence();
      const uint32_t arrived = atomicAdd(&params.done_v[i_hv], 1u) + 1u;
      is_last_v = (arrived == static_cast<uint32_t>(kNumVTiles));
    }
    __syncthreads();
    if (is_last_v) {
      const float tot_sq = params.sq_scratch[i_hv];
      const float rstd = rsqrtf(tot_sq * (1.0f / 128.0f) + params.eps);
      const float yv = params.y_scratch[static_cast<int64_t>(i_hv) * 128 + tid];
      const float zv = __bfloat162float(params.z[static_cast<int64_t>(i_hv) * params.z_stride_h + tid]);
      const float nw = kNormWIsFp32
          ? static_cast<const float*>(params.norm_w)[tid]
          : __bfloat162float(static_cast<const __nv_bfloat16*>(params.norm_w)[tid]);
      const float gate = kIsSigmoid ? (1.0f / (1.0f + __expf(-zv))) : (zv / (1.0f + __expf(-zv)));
      params.out[static_cast<int64_t>(i_hv) * 128 + tid] = __float2bfloat16((yv * rstd * nw) * gate);
      __syncthreads();
      if (tid == 0) {
        params.sq_scratch[i_hv] = 0.0f;
        params.done_v[i_hv] = 0u;
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();

  __shared__ bool is_last_qk;
  if (tid == 0) {
    __threadfence();
    const uint32_t arrived = atomicAdd(&params.done_qk[i_h], 1u) + 1u;
    is_last_qk = (arrived == kCtasPerKHead);
  }
  __syncthreads();
  if (is_last_qk) {
    __nv_bfloat16* cs_q = cs_slot + static_cast<int64_t>(q_ch) * params.conv_s_c;
    cs_q[0] = q_s1;
    cs_q[params.conv_s_l] = q_s2;
    cs_q[2 * params.conv_s_l] = q_xn;
    __nv_bfloat16* cs_k = cs_slot + static_cast<int64_t>(k_ch) * params.conv_s_c;
    cs_k[0] = k_s1;
    cs_k[params.conv_s_l] = k_s2;
    cs_k[2 * params.conv_s_l] = k_xn;
    __syncthreads();
    if (tid == 0) {
      params.done_qk[i_h] = 0u;
    }
  }
}

template <bool kUsePDL>
struct FusedConv1dGdnDecodeKernel {
  static void run(
      const tvm::ffi::TensorView mixed_qkv,
      const tvm::ffi::TensorView conv_state,
      const tvm::ffi::TensorView conv_w,
      const tvm::ffi::TensorView a,
      const tvm::ffi::TensorView b,
      const tvm::ffi::TensorView A_log,
      const tvm::ffi::TensorView dt_bias,
      const tvm::ffi::TensorView ssm_state,
      const tvm::ffi::TensorView cache_indices,
      const tvm::ffi::TensorView z,
      const tvm::ffi::TensorView norm_w,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView y_scratch,
      const tvm::ffi::TensorView sq_scratch,
      const tvm::ffi::TensorView done_v,
      const tvm::ffi::TensorView done_qk,
      double eps,
      double scale,
      int64_t pad_slot_id,
      int64_t fuse_gated_norm,
      int64_t is_sigmoid,
      int64_t num_v_tiles) {
    using namespace host;
    auto dev = mixed_qkv.device();
    const bool dt_fp32 = is_type<fp32_t>(dt_bias.dtype());
    const bool nw_fp32 = is_type<fp32_t>(norm_w.dtype());

    const FusedConv1dGdnDecodeParams params{
        .mixed_qkv = static_cast<const __nv_bfloat16*>(mixed_qkv.data_ptr()),
        .conv_state = static_cast<__nv_bfloat16*>(conv_state.data_ptr()),
        .conv_w = static_cast<const __nv_bfloat16*>(conv_w.data_ptr()),
        .conv_b = nullptr,
        .a = static_cast<const __nv_bfloat16*>(a.data_ptr()),
        .b = static_cast<const __nv_bfloat16*>(b.data_ptr()),
        .A_log = static_cast<const float*>(A_log.data_ptr()),
        .dt_bias = dt_bias.data_ptr(),
        .ssm_state = static_cast<__nv_bfloat16*>(ssm_state.data_ptr()),
        .cache_indices = static_cast<const int32_t*>(cache_indices.data_ptr()),
        .z = static_cast<const __nv_bfloat16*>(z.data_ptr()),
        .norm_w = norm_w.data_ptr(),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .y_scratch = static_cast<float*>(y_scratch.data_ptr()),
        .sq_scratch = static_cast<float*>(sq_scratch.data_ptr()),
        .done_v = static_cast<uint32_t*>(done_v.data_ptr()),
        .done_qk = static_cast<uint32_t*>(done_qk.data_ptr()),
        .conv_s_b = conv_state.stride(0),
        .conv_s_c = conv_state.stride(1),
        .conv_s_l = conv_state.stride(2),
        .conv_w_c = conv_w.stride(0),
        .conv_w_l = conv_w.stride(1),
        .ssm_s_b = ssm_state.stride(0),
        .ssm_s_h = ssm_state.stride(1),
        .ssm_s_v = ssm_state.stride(2),
        .z_stride_h = z.stride(1),
        .eps = static_cast<float>(eps),
        .scale = static_cast<float>(scale),
        .pad_slot_id = static_cast<int32_t>(pad_slot_id),
    };

    auto launch = [&](auto nvt_c, auto fn_c, auto dt_c, auto nw_c, auto sig_c) {
      constexpr int kNVT = decltype(nvt_c)::value;
      constexpr bool kFN = decltype(fn_c)::value;
      constexpr bool kDT = decltype(dt_c)::value;
      constexpr bool kNW = decltype(nw_c)::value;
      constexpr bool kSG = decltype(sig_c)::value;
      LaunchKernel(dim3(48, kNVT), 128, dev).enable_pdl(kUsePDL)(
          fused_conv1d_gdn_decode_sm120_v3_kernel<kNVT, kFN, kDT, kNW, kSG, kUsePDL>, params);
    };

    auto dispatch_dt_nw = [&](auto nvt_c, auto fn_c, auto sig_c) {
      if (dt_fp32) {
        if (nw_fp32) launch(nvt_c, fn_c, std::true_type{}, std::true_type{}, sig_c);
        else         launch(nvt_c, fn_c, std::true_type{}, std::false_type{}, sig_c);
      } else {
        if (nw_fp32) launch(nvt_c, fn_c, std::false_type{}, std::true_type{}, sig_c);
        else         launch(nvt_c, fn_c, std::false_type{}, std::false_type{}, sig_c);
      }
    };

    if (num_v_tiles == 8) {
      if (fuse_gated_norm) {
        if (is_sigmoid) dispatch_dt_nw(std::integral_constant<int, 8>{}, std::true_type{}, std::true_type{});
        else            dispatch_dt_nw(std::integral_constant<int, 8>{}, std::true_type{}, std::false_type{});
      } else {
        dispatch_dt_nw(std::integral_constant<int, 8>{}, std::false_type{}, std::false_type{});
      }
    } else {
      if (fuse_gated_norm) {
        if (is_sigmoid) dispatch_dt_nw(std::integral_constant<int, 4>{}, std::true_type{}, std::true_type{});
        else            dispatch_dt_nw(std::integral_constant<int, 4>{}, std::true_type{}, std::false_type{});
      } else {
        dispatch_dt_nw(std::integral_constant<int, 4>{}, std::false_type{}, std::false_type{});
      }
    }
  }
};

}  // namespace sglang
