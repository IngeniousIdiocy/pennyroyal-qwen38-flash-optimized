#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace sglang {

template <uint32_t... Is, typename Fn>
SGL_DEVICE void unroll_steps_impl(std::integer_sequence<uint32_t, Is...>, Fn&& fn) {
  (fn(std::integral_constant<uint32_t, Is>{}), ...);
}

template <uint32_t N, typename Fn>
SGL_DEVICE void unroll_steps(Fn&& fn) {
  unroll_steps_impl(std::make_integer_sequence<uint32_t, N>{}, fn);
}

SGL_DEVICE __half2 cvt_e2m1x2_to_f16x2(uint32_t byte_val) {
  __half2_raw raw = __nv_cvt_fp4x2_to_halfraw2(
      static_cast<__nv_fp4x2_storage_t>(byte_val), __NV_E2M1);
  return *reinterpret_cast<__half2*>(&raw);
}

SGL_DEVICE float decode_marlin_scale_f32(uint32_t b) {
  uint16_t hbits = static_cast<uint16_t>(b << 7);
  return __half2float(*reinterpret_cast<const __half*>(&hbits));
}

SGL_DEVICE float decode_marlin_gscale(const __nv_bfloat16* ptr, int32_t e) {
  constexpr float kInv2_63 = 1.0842021724855044e-19f;  // 2^-63
  return __bfloat162float(__ldg(ptr + e)) * kInv2_63 * kInv2_63;
}

SGL_DEVICE void marlin_fp4_word_mac_f16(
    uint32_t q,
    float s_n0,
    float s_n1,
    __half2 x_08,
    __half2 x_19,
    float& acc_n0,
    float& acc_n1) {
  __half2 w0_08 = cvt_e2m1x2_to_f16x2(q & 0xFFu);
  __half2 w0_19 = cvt_e2m1x2_to_f16x2((q >> 16) & 0xFFu);
  __half2 d0 = __hfma2(w0_19, x_19, __hmul2(w0_08, x_08));
  float2 f0 = __half22float2(d0);
  acc_n0 = fmaf(f0.x + f0.y, s_n0, acc_n0);

  __half2 w1_08 = cvt_e2m1x2_to_f16x2((q >> 8) & 0xFFu);
  __half2 w1_19 = cvt_e2m1x2_to_f16x2(q >> 24);
  __half2 d1 = __hfma2(w1_19, x_19, __hmul2(w1_08, x_08));
  float2 f1 = __half22float2(d1);
  acc_n1 = fmaf(f1.x + f1.y, s_n1, acc_n1);
}

// Multi-token (1..4) version: unpacks FP4 weights ONCE and multiplies against `cnt` tokens!
SGL_DEVICE void marlin_fp4_word_mac_f16_multi(
    uint32_t q,
    float s_n0,
    float s_n1,
    const __half2 x_08[4],
    const __half2 x_19[4],
    uint32_t cnt,
    float acc_n0[4],
    float acc_n1[4]) {
  const __half2 w0_08 = cvt_e2m1x2_to_f16x2(q & 0xFFu);
  const __half2 w0_19 = cvt_e2m1x2_to_f16x2((q >> 16) & 0xFFu);
  const __half2 w1_08 = cvt_e2m1x2_to_f16x2((q >> 8) & 0xFFu);
  const __half2 w1_19 = cvt_e2m1x2_to_f16x2(q >> 24);

#pragma unroll
  for (uint32_t t = 0; t < 4; ++t) {
    if (t < cnt) {
      __half2 d0 = __hfma2(w0_19, x_19[t], __hmul2(w0_08, x_08[t]));
      float2 f0 = __half22float2(d0);
      acc_n0[t] = fmaf(f0.x + f0.y, s_n0, acc_n0[t]);

      __half2 d1 = __hfma2(w1_19, x_19[t], __hmul2(w1_08, x_08[t]));
      float2 f1 = __half22float2(d1);
      acc_n1[t] = fmaf(f1.x + f1.y, s_n1, acc_n1[t]);
    }
  }
}

// Tiny 1-warp (32-thread) expert deduplicator for M <= 4, topk = 10 (total pairs <= 40).
// Outputs:
//   unique_eids[u]: expert id for unique expert u (0..num_unique-1), -1 for u >= num_unique
//   unique_pairs[u * 4 + t]: packed (m << 8 | slot) for t = 0..cnt-1
//   unique_counts[u]: number of tokens (1..4) routing to unique expert u
struct MoeGroupMeta {
  int32_t unique_eids[80];
  uint16_t unique_pairs[80 * 8];
  uint8_t unique_counts[80];
  int32_t num_unique;
};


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


template <bool kStream>
__device__ __forceinline__ uint4 sm120_ld_moe_u4(const void* p) {
  if constexpr (kStream) return sm120_ld_stream_u4(p);
  else return __ldg(reinterpret_cast<const uint4*>(p));
}
template <bool kStream>
__device__ __forceinline__ uint2 sm120_ld_moe_u2(const void* p) {
  if constexpr (kStream) return sm120_ld_stream_u2(p);
  else return __ldg(reinterpret_cast<const uint2*>(p));
}

template <bool kUsePDL, bool kEnableVT = false>
__global__ __launch_bounds__(32) void moe_dedup_small_m_kernel(
    const int32_t* __restrict__ topk_ids,
    MoeGroupMeta* __restrict__ meta,
    uint32_t M,
    uint32_t topk) {
  using namespace device;
  PDLWaitPrimary<kUsePDL>();
  // Single thread does <= 40 items in L1/registers in ~0.4 us (zero sync overhead!)
  if (threadIdx.x == 0) {
    const uint32_t total = M * topk;
    int32_t u_cnt = 0;
    int32_t eids[80];
    uint8_t cnts[80];
    uint16_t pairs[80 * 8];

    for (uint32_t p = 0; p < total; ++p) {
      int32_t e = topk_ids[p];
      if constexpr (kEnableVT) {
        if (e < 0) continue;
      }
      uint32_t m = p / topk;
      uint32_t s = p - m * topk;
      int found = -1;
      for (int u = 0; u < u_cnt; ++u) {
        if (eids[u] == e) {
          found = u;
          break;
        }
      }
      if (found < 0) {
        found = u_cnt++;
        eids[found] = e;
        cnts[found] = 0;
      }
      uint8_t c = cnts[found];
      if (c < 8) {
        pairs[found * 8 + c] = static_cast<uint16_t>((m << 8) | s);
        cnts[found] = c + 1;
      }
    }
    meta->num_unique = u_cnt;
    for (int u = 0; u < u_cnt; ++u) {
      meta->unique_eids[u] = eids[u];
      meta->unique_counts[u] = cnts[u];
      for (int t = 0; t < cnts[u]; ++t) {
        meta->unique_pairs[u * 8 + t] = pairs[u * 8 + t];
      }
    }
    for (int u = u_cnt; u < static_cast<int>(total); ++u) {
      meta->unique_eids[u] = -1;
      meta->unique_counts[u] = 0;
    }
  }
  PDLTriggerSecondary<kUsePDL>();
}

struct MoeW4A16W13Params {
  const __nv_bfloat16* __restrict__ x;          // [M, K]
  const int32_t* __restrict__ w13;              // [E, K/16, N13*2]
  const uint8_t* __restrict__ w13_scale;        // [E, K/16, N13]
  const __nv_bfloat16* __restrict__ w13_gscale; // [E]
  const int32_t* __restrict__ topk_ids;         // [M, topk]
  const MoeGroupMeta* __restrict__ meta;        // optional for M > 1 grouped
  __nv_bfloat16* __restrict__ inter_out;        // [M, topk, N_half]
  uint32_t M;
  uint32_t K;
  uint32_t N_half;
  uint32_t topk;
};

// W13+SiLU kernel with software-pipelined weight+scale prefetch (kPipeDepth = 1 or 2).
// Supports kTileDiv in {4, 8} and kThreads in {160, 256, 320}.
template <int kK, int kTileDiv, int kThreads, bool kUsePDL, int kPipeDepth = 1, bool kEnableVT = false>
__global__ __launch_bounds__(kThreads) void moe_w4a16_w13_silu_v3_kernel(
    const MoeW4A16W13Params __grid_constant__ params) {
  using namespace device;
  static_assert(kTileDiv == 4 || kTileDiv == 8);
  static_assert(kPipeDepth == 1 || kPipeDepth == 2);
  constexpr uint32_t kLocalThCount = (kTileDiv == 8) ? 4 : 8;
  constexpr uint32_t kNumKW = kThreads / kLocalThCount;
  constexpr uint32_t kOutCols = (kTileDiv == 8) ? 8 : 16;
  constexpr uint32_t kKTiles = kK >> 4;  // 160
  static_assert(kKTiles % kNumKW == 0);
  constexpr uint32_t kKIters = kKTiles / kNumKW;  // 8, 5, or 4
  static_assert(kKIters >= static_cast<uint32_t>(kPipeDepth));

  const uint32_t subtile_global = blockIdx.x;
  const uint32_t pair_idx = blockIdx.y;
  const uint32_t m = pair_idx / params.topk;

  const uint32_t n_tile = subtile_global / kTileDiv;
  const uint32_t sub_idx = subtile_global - n_tile * kTileDiv;

  const uint32_t tid = threadIdx.x;
  const uint32_t k_worker = tid / kLocalThCount;
  const uint32_t local_th = tid - k_worker * kLocalThCount;
  const uint32_t th_id = sub_idx * kLocalThCount + local_th;
  const uint32_t tc_col = th_id >> 2;
  const uint32_t local_col = local_th >> 2;
  const uint32_t row_pair_idx = (th_id & 3) * 2;

  PDLWaitPrimary<kUsePDL>();

  const int32_t e = params.topk_ids[pair_idx];
  if constexpr (kEnableVT) {
    if (e < 0) {
      if (tid < kOutCols) {
        const uint32_t lc = tid >> 3;
        const uint32_t sub = tid & 7;
        const uint32_t w_idx = sub >> 1;
        const uint32_t half_off = (sub & 1) << 3;
        const uint32_t tc_c = (kTileDiv == 8) ? sub_idx : (sub_idx * 2 + lc);
        const uint32_t col = n_tile * 64 + w_idx * 16 + half_off + tc_c;
        params.inter_out[static_cast<int64_t>(pair_idx) * params.N_half + col] = __float2bfloat16(0.0f);
      }
      PDLTriggerSecondary<kUsePDL>();
      return;
    }
  }
  const float gscale = decode_marlin_gscale(params.w13_gscale, e);

  const uint32_t n_tiles_half = params.N_half >> 6;
  const uint32_t n_tiles_full = n_tiles_half << 1;
  const uint32_t N13 = params.N_half << 1;
  const uint32_t k_tile_u4_stride = n_tiles_full * 32;

  const uint4* __restrict__ w_exp =
      reinterpret_cast<const uint4*>(params.w13) +
      static_cast<int64_t>(e) * kKTiles * k_tile_u4_stride;
  const uint8_t* __restrict__ s_exp =
      params.w13_scale + static_cast<int64_t>(e) * kKTiles * N13;

  const uint32_t gate_tile_u4 = n_tile * 32 + th_id;
  const uint32_t up_tile_u4 = (n_tile + n_tiles_half) * 32 + th_id;
  const uint32_t gate_s_off = n_tile * 64 + tc_col * 8;
  const uint32_t up_s_off = (n_tile + n_tiles_half) * 64 + tc_col * 8;

  const int64_t w_step = static_cast<int64_t>(kNumKW) * k_tile_u4_stride;
  const int64_t s_step = static_cast<int64_t>(kNumKW) * N13;

  const uint4* wg_ptr = w_exp + static_cast<int64_t>(k_worker) * k_tile_u4_stride + gate_tile_u4;
  const uint4* wu_ptr = w_exp + static_cast<int64_t>(k_worker) * k_tile_u4_stride + up_tile_u4;
  const uint8_t* sg_ptr = s_exp + static_cast<int64_t>(k_worker) * N13 + gate_s_off;
  const uint8_t* su_ptr = s_exp + static_cast<int64_t>(k_worker) * N13 + up_s_off;

  // Issue initial kt's weight+scale DRAM fetches BEFORE converting x into SMEM!
  uint4 wg = __ldg(wg_ptr);
  uint2 sg = __ldg(reinterpret_cast<const uint2*>(sg_ptr));
  uint4 wu = __ldg(wu_ptr);
  uint2 su = __ldg(reinterpret_cast<const uint2*>(su_ptr));

  uint4 wg1, wu1;
  uint2 sg1, su1;
  if constexpr (kPipeDepth == 2) {
    wg_ptr += w_step;
    wu_ptr += w_step;
    sg_ptr += s_step;
    su_ptr += s_step;
    wg1 = __ldg(wg_ptr);
    sg1 = __ldg(reinterpret_cast<const uint2*>(sg_ptr));
    wu1 = __ldg(wu_ptr);
    su1 = __ldg(reinterpret_cast<const uint2*>(su_ptr));
  }

  __shared__ __half2 smem_x2[kK / 2];  // 5 KB
  for (uint32_t kt = tid; kt < kKTiles; kt += kThreads) {
    const __nv_bfloat16* x_kt = params.x + static_cast<int64_t>(m) * kK + kt * 16;
    const uint4 xv0 = *reinterpret_cast<const uint4*>(x_kt);
    const uint4 xv1 = *reinterpret_cast<const uint4*>(x_kt + 8);
    const __nv_bfloat162* lo2 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* hi2 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    __half2* dst = smem_x2 + kt * 8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 fl = __bfloat1622float2(lo2[i]);
      float2 fh = __bfloat1622float2(hi2[i]);
      dst[i * 2 + 0] = __floats2half2_rn(fl.x, fh.x);
      dst[i * 2 + 1] = __floats2half2_rn(fl.y, fh.y);
    }
  }
  __syncthreads();

  float ag[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float au[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  unroll_steps<kKIters>([&](auto it_c) {
    constexpr uint32_t it = decltype(it_c)::value;
    const uint32_t kt = k_worker + it * kNumKW;
    const __half2 x_08 = smem_x2[kt * 8 + row_pair_idx];
    const __half2 x_19 = smem_x2[kt * 8 + row_pair_idx + 1];

    // Software-pipeline: prefetch kt+kPipeDepth weight+scale BEFORE running current kt's 8 MACs!
    uint4 wg_next, wu_next;
    uint2 sg_next, su_next;
    if constexpr (it + kPipeDepth < kKIters) {
      wg_ptr += w_step;
      wu_ptr += w_step;
      sg_ptr += s_step;
      su_ptr += s_step;
      wg_next = __ldg(wg_ptr);
      sg_next = __ldg(reinterpret_cast<const uint2*>(sg_ptr));
      wu_next = __ldg(wu_ptr);
      su_next = __ldg(reinterpret_cast<const uint2*>(su_ptr));
    }

    marlin_fp4_word_mac_f16(wg.x, decode_marlin_scale_f32(sg.x & 0xFFu), decode_marlin_scale_f32((sg.x >> 16) & 0xFFu), x_08, x_19, ag[0], ag[1]);
    marlin_fp4_word_mac_f16(wg.y, decode_marlin_scale_f32((sg.x >> 8) & 0xFFu), decode_marlin_scale_f32(sg.x >> 24), x_08, x_19, ag[2], ag[3]);
    marlin_fp4_word_mac_f16(wg.z, decode_marlin_scale_f32(sg.y & 0xFFu), decode_marlin_scale_f32((sg.y >> 16) & 0xFFu), x_08, x_19, ag[4], ag[5]);
    marlin_fp4_word_mac_f16(wg.w, decode_marlin_scale_f32((sg.y >> 8) & 0xFFu), decode_marlin_scale_f32(sg.y >> 24), x_08, x_19, ag[6], ag[7]);

    marlin_fp4_word_mac_f16(wu.x, decode_marlin_scale_f32(su.x & 0xFFu), decode_marlin_scale_f32((su.x >> 16) & 0xFFu), x_08, x_19, au[0], au[1]);
    marlin_fp4_word_mac_f16(wu.y, decode_marlin_scale_f32((su.x >> 8) & 0xFFu), decode_marlin_scale_f32(su.x >> 24), x_08, x_19, au[2], au[3]);
    marlin_fp4_word_mac_f16(wu.z, decode_marlin_scale_f32(su.y & 0xFFu), decode_marlin_scale_f32((su.y >> 16) & 0xFFu), x_08, x_19, au[4], au[5]);
    marlin_fp4_word_mac_f16(wu.w, decode_marlin_scale_f32((su.y >> 8) & 0xFFu), decode_marlin_scale_f32(su.y >> 24), x_08, x_19, au[6], au[7]);

    if constexpr (kPipeDepth == 1) {
      if constexpr (it + 1 < kKIters) {
        wg = wg_next;
        sg = sg_next;
        wu = wu_next;
        su = su_next;
      }
    } else {
      if constexpr (it + 1 < kKIters) {
        wg = wg1;
        sg = sg1;
        wu = wu1;
        su = su1;
      }
      if constexpr (it + 2 < kKIters) {
        wg1 = wg_next;
        sg1 = sg_next;
        wu1 = wu_next;
        su1 = su_next;
      }
    }
  });

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    ag[i] += __shfl_xor_sync(0xffffffffu, ag[i], 1);
    ag[i] += __shfl_xor_sync(0xffffffffu, ag[i], 2);
    au[i] += __shfl_xor_sync(0xffffffffu, au[i], 1);
    au[i] += __shfl_xor_sync(0xffffffffu, au[i], 2);
  }

  __shared__ float smem_g[kNumKW][kOutCols];
  __shared__ float smem_u[kNumKW][kOutCols];
  if ((local_th & 3) == 0) {
    const uint32_t col_base = local_col * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      smem_g[k_worker][col_base + i] = ag[i];
      smem_u[k_worker][col_base + i] = au[i];
    }
  }
  __syncthreads();

  if (tid < kOutCols) {
    float g_sum = 0.0f;
    float u_sum = 0.0f;
#pragma unroll
    for (uint32_t kw = 0; kw < kNumKW; ++kw) {
      g_sum += smem_g[kw][tid];
      u_sum += smem_u[kw][tid];
    }
    g_sum *= gscale;
    u_sum *= gscale;
    const float out_val = (g_sum / (1.0f + __expf(-g_sum))) * u_sum;

    const uint32_t lc = tid >> 3;
    const uint32_t sub = tid & 7;
    const uint32_t w_idx = sub >> 1;
    const uint32_t half_off = (sub & 1) << 3;
    const uint32_t tc_c = (kTileDiv == 8) ? sub_idx : (sub_idx * 2 + lc);
    const uint32_t col = n_tile * 64 + w_idx * 16 + half_off + tc_c;

    params.inter_out[static_cast<int64_t>(pair_idx) * params.N_half + col] =
        __float2bfloat16(out_val);
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Grouped unique-expert W13+SiLU kernel for M=2..4: loads each unique expert's weight ONCE!
// Grid: dim3((N_half/64)*4, M*topk), Block: 160 threads (20 k_workers x 8 local_th = 16 cols)
template <int kK, bool kUsePDL>
__global__ __launch_bounds__(160) void moe_w4a16_w13_silu_grouped_kernel(
    const MoeW4A16W13Params __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t kNumKW = 20;
  constexpr uint32_t kOutCols = 16;

  const uint32_t u = blockIdx.y;
  const MoeGroupMeta* meta = params.meta;

  PDLWaitPrimary<kUsePDL>();

  const int32_t e = meta->unique_eids[u];
  if (e < 0) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }
  const uint32_t cnt = meta->unique_counts[u];  // 1..4
  uint16_t pairs[4];
#pragma unroll
  for (uint32_t t = 0; t < 4; ++t) {
    pairs[t] = (t < cnt) ? meta->unique_pairs[u * 8 + t] : 0;
  }

  const uint32_t subtile_global = blockIdx.x;
  const uint32_t n_tile = subtile_global >> 2;
  const uint32_t sub_idx = subtile_global & 3;
  const uint32_t tid = threadIdx.x;
  const uint32_t k_worker = tid >> 3;
  const uint32_t local_th = tid & 7;
  const uint32_t th_id = (sub_idx << 3) | local_th;
  const uint32_t tc_col = th_id >> 2;
  const uint32_t local_col = local_th >> 2;
  const uint32_t row_pair_idx = (th_id & 3) * 2;

  const float gscale = decode_marlin_gscale(params.w13_gscale, e);

  constexpr uint32_t kKTiles = kK >> 4;  // 160
  // Load ONLY the `cnt` tokens' x into SMEM (max 4 * 5 KB = 20 KB)
  __shared__ __half2 smem_x2[4][kK / 2];
  for (uint32_t t = 0; t < cnt; ++t) {
    const uint32_t m = pairs[t] >> 8;
    const __nv_bfloat16* x_kt = params.x + static_cast<int64_t>(m) * kK + tid * 16;
    const uint4 xv0 = *reinterpret_cast<const uint4*>(x_kt);
    const uint4 xv1 = *reinterpret_cast<const uint4*>(x_kt + 8);
    const __nv_bfloat162* lo2 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* hi2 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    __half2* dst = smem_x2[t] + tid * 8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 fl = __bfloat1622float2(lo2[i]);
      float2 fh = __bfloat1622float2(hi2[i]);
      dst[i * 2 + 0] = __floats2half2_rn(fl.x, fh.x);
      dst[i * 2 + 1] = __floats2half2_rn(fl.y, fh.y);
    }
  }
  __syncthreads();

  const uint32_t n_tiles_half = params.N_half >> 6;
  const uint32_t n_tiles_full = n_tiles_half << 1;
  const uint32_t N13 = params.N_half << 1;
  const uint32_t k_tile_u4_stride = n_tiles_full * 32;

  const uint4* __restrict__ w_exp =
      reinterpret_cast<const uint4*>(params.w13) +
      static_cast<int64_t>(e) * kKTiles * k_tile_u4_stride;
  const uint8_t* __restrict__ s_exp =
      params.w13_scale + static_cast<int64_t>(e) * kKTiles * N13;

  const uint32_t gate_tile_u4 = n_tile * 32 + th_id;
  const uint32_t up_tile_u4 = (n_tile + n_tiles_half) * 32 + th_id;
  const uint32_t gate_s_off = n_tile * 64 + tc_col * 8;
  const uint32_t up_s_off = (n_tile + n_tiles_half) * 64 + tc_col * 8;

  // Fast path if cnt == 1 (common!) to avoid register pressure of 4x arrays
  __shared__ float smem_g[kNumKW][kOutCols];
  __shared__ float smem_u[kNumKW][kOutCols];

  if (cnt == 1) {
    float ag[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float au[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (uint32_t kt = k_worker; kt < kKTiles; kt += kNumKW) {
      const __half2 x_08 = smem_x2[0][kt * 8 + row_pair_idx];
      const __half2 x_19 = smem_x2[0][kt * 8 + row_pair_idx + 1];
      const uint4 wg = sm120_ld_stream_u4(w_exp + static_cast<int64_t>(kt) * k_tile_u4_stride + gate_tile_u4);
      const uint2 sg = sm120_ld_stream_u2(s_exp + static_cast<int64_t>(kt) * N13 + gate_s_off);
      const uint4 wu = sm120_ld_stream_u4(w_exp + static_cast<int64_t>(kt) * k_tile_u4_stride + up_tile_u4);
      const uint2 su = sm120_ld_stream_u2(s_exp + static_cast<int64_t>(kt) * N13 + up_s_off);

      marlin_fp4_word_mac_f16(wg.x, decode_marlin_scale_f32(sg.x & 0xFFu), decode_marlin_scale_f32((sg.x >> 16) & 0xFFu), x_08, x_19, ag[0], ag[1]);
      marlin_fp4_word_mac_f16(wg.y, decode_marlin_scale_f32((sg.x >> 8) & 0xFFu), decode_marlin_scale_f32(sg.x >> 24), x_08, x_19, ag[2], ag[3]);
      marlin_fp4_word_mac_f16(wg.z, decode_marlin_scale_f32(sg.y & 0xFFu), decode_marlin_scale_f32((sg.y >> 16) & 0xFFu), x_08, x_19, ag[4], ag[5]);
      marlin_fp4_word_mac_f16(wg.w, decode_marlin_scale_f32((sg.y >> 8) & 0xFFu), decode_marlin_scale_f32(sg.y >> 24), x_08, x_19, ag[6], ag[7]);
      marlin_fp4_word_mac_f16(wu.x, decode_marlin_scale_f32(su.x & 0xFFu), decode_marlin_scale_f32((su.x >> 16) & 0xFFu), x_08, x_19, au[0], au[1]);
      marlin_fp4_word_mac_f16(wu.y, decode_marlin_scale_f32((su.x >> 8) & 0xFFu), decode_marlin_scale_f32(su.x >> 24), x_08, x_19, au[2], au[3]);
      marlin_fp4_word_mac_f16(wu.z, decode_marlin_scale_f32(su.y & 0xFFu), decode_marlin_scale_f32((su.y >> 16) & 0xFFu), x_08, x_19, au[4], au[5]);
      marlin_fp4_word_mac_f16(wu.w, decode_marlin_scale_f32((su.y >> 8) & 0xFFu), decode_marlin_scale_f32(su.y >> 24), x_08, x_19, au[6], au[7]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ag[i] += __shfl_xor_sync(0xffffffffu, ag[i], 1);
      ag[i] += __shfl_xor_sync(0xffffffffu, ag[i], 2);
      au[i] += __shfl_xor_sync(0xffffffffu, au[i], 1);
      au[i] += __shfl_xor_sync(0xffffffffu, au[i], 2);
    }
    if ((local_th & 3) == 0) {
      const uint32_t col_base = local_col * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        smem_g[k_worker][col_base + i] = ag[i];
        smem_u[k_worker][col_base + i] = au[i];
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
      g_sum *= gscale;
      u_sum *= gscale;
      const float out_val = (g_sum / (1.0f + __expf(-g_sum))) * u_sum;
      const uint32_t lc = tid >> 3, sub = tid & 7, w_idx = sub >> 1, half_off = (sub & 1) << 3;
      const uint32_t col = n_tile * 64 + w_idx * 16 + half_off + (sub_idx * 2 + lc);
      const uint32_t p_m = pairs[0] >> 8;
      const uint32_t p_s = pairs[0] & 0xFFu;
      params.inter_out[static_cast<int64_t>(p_m * params.topk + p_s) * params.N_half + col] =
          __float2bfloat16(out_val);
    }
  } else {
    // cnt == 2, 3, or 4: reuse each loaded weight across all `cnt` tokens!
    float ag[8][4];
    float au[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
      for (int t = 0; t < 4; ++t) { ag[i][t] = 0.f; au[i][t] = 0.f; }
    }
    for (uint32_t kt = k_worker; kt < kKTiles; kt += kNumKW) {
      __half2 x_08[4], x_19[4];
#pragma unroll
      for (uint32_t t = 0; t < 4; ++t) {
        if (t < cnt) {
          x_08[t] = smem_x2[t][kt * 8 + row_pair_idx];
          x_19[t] = smem_x2[t][kt * 8 + row_pair_idx + 1];
        }
      }
      const uint4 wg = sm120_ld_stream_u4(w_exp + static_cast<int64_t>(kt) * k_tile_u4_stride + gate_tile_u4);
      const uint2 sg = sm120_ld_stream_u2(s_exp + static_cast<int64_t>(kt) * N13 + gate_s_off);
      const uint4 wu = sm120_ld_stream_u4(w_exp + static_cast<int64_t>(kt) * k_tile_u4_stride + up_tile_u4);
      const uint2 su = sm120_ld_stream_u2(s_exp + static_cast<int64_t>(kt) * N13 + up_s_off);

      marlin_fp4_word_mac_f16_multi(wg.x, decode_marlin_scale_f32(sg.x & 0xFFu), decode_marlin_scale_f32((sg.x >> 16) & 0xFFu), x_08, x_19, cnt, ag[0], ag[1]);
      marlin_fp4_word_mac_f16_multi(wg.y, decode_marlin_scale_f32((sg.x >> 8) & 0xFFu), decode_marlin_scale_f32(sg.x >> 24), x_08, x_19, cnt, ag[2], ag[3]);
      marlin_fp4_word_mac_f16_multi(wg.z, decode_marlin_scale_f32(sg.y & 0xFFu), decode_marlin_scale_f32((sg.y >> 16) & 0xFFu), x_08, x_19, cnt, ag[4], ag[5]);
      marlin_fp4_word_mac_f16_multi(wg.w, decode_marlin_scale_f32((sg.y >> 8) & 0xFFu), decode_marlin_scale_f32(sg.y >> 24), x_08, x_19, cnt, ag[6], ag[7]);
      marlin_fp4_word_mac_f16_multi(wu.x, decode_marlin_scale_f32(su.x & 0xFFu), decode_marlin_scale_f32((su.x >> 16) & 0xFFu), x_08, x_19, cnt, au[0], au[1]);
      marlin_fp4_word_mac_f16_multi(wu.y, decode_marlin_scale_f32((su.x >> 8) & 0xFFu), decode_marlin_scale_f32(su.x >> 24), x_08, x_19, cnt, au[2], au[3]);
      marlin_fp4_word_mac_f16_multi(wu.z, decode_marlin_scale_f32(su.y & 0xFFu), decode_marlin_scale_f32((su.y >> 16) & 0xFFu), x_08, x_19, cnt, au[4], au[5]);
      marlin_fp4_word_mac_f16_multi(wu.w, decode_marlin_scale_f32((su.y >> 8) & 0xFFu), decode_marlin_scale_f32(su.y >> 24), x_08, x_19, cnt, au[6], au[7]);
    }
    for (uint32_t t = 0; t < cnt; ++t) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        ag[i][t] += __shfl_xor_sync(0xffffffffu, ag[i][t], 1);
        ag[i][t] += __shfl_xor_sync(0xffffffffu, ag[i][t], 2);
        au[i][t] += __shfl_xor_sync(0xffffffffu, au[i][t], 1);
        au[i][t] += __shfl_xor_sync(0xffffffffu, au[i][t], 2);
      }
      if ((local_th & 3) == 0) {
        const uint32_t col_base = local_col * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          smem_g[k_worker][col_base + i] = ag[i][t];
          smem_u[k_worker][col_base + i] = au[i][t];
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
        g_sum *= gscale;
        u_sum *= gscale;
        const float out_val = (g_sum / (1.0f + __expf(-g_sum))) * u_sum;
        const uint32_t lc = tid >> 3, sub = tid & 7, w_idx = sub >> 1, half_off = (sub & 1) << 3;
        const uint32_t col = n_tile * 64 + w_idx * 16 + half_off + (sub_idx * 2 + lc);
        const uint32_t p_m = pairs[t] >> 8;
        const uint32_t p_s = pairs[t] & 0xFFu;
        params.inter_out[static_cast<int64_t>(p_m * params.topk + p_s) * params.N_half + col] =
            __float2bfloat16(out_val);
      }
      __syncthreads();
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

struct MoeW4A16W2Params {
  const __nv_bfloat16* __restrict__ inter;
  const int32_t* __restrict__ w2;
  const uint8_t* __restrict__ w2_scale;
  const __nv_bfloat16* __restrict__ w2_gscale;
  const int32_t* __restrict__ topk_ids;
  const float* __restrict__ topk_weights;
  const __nv_bfloat16* __restrict__ shared_out;
  const __nv_bfloat16* __restrict__ x;
  const __nv_bfloat16* __restrict__ shared_gate_w;
  __nv_bfloat16* __restrict__ out;
  const MoeGroupMeta* __restrict__ meta;
  uint32_t M;
  uint32_t K;
  uint32_t N;
  uint32_t topk;
};

struct MoeW4A16W2SplitKParams {
  const __nv_bfloat16* __restrict__ inter;
  const int32_t* __restrict__ w2;
  const uint8_t* __restrict__ w2_scale;
  const __nv_bfloat16* __restrict__ w2_gscale;
  const int32_t* __restrict__ topk_ids;
  const float* __restrict__ topk_weights;
  const __nv_bfloat16* __restrict__ shared_out;
  const __nv_bfloat16* __restrict__ x;
  const __nv_bfloat16* __restrict__ shared_gate_w;
  float* __restrict__ partials;
  int32_t* __restrict__ done;
  __nv_bfloat16* __restrict__ out;
  uint32_t M;
  uint32_t K;
  uint32_t N;
  uint32_t topk;
};

// W2 reduction kernel (ZERO atomics, FULL PDL).
// kPipeDepth == 0: baseline serial expert loop (modes 0, 1, 2).
// kPipeDepth == 1: 1-deep expert prefetch (s=0 before BAR.SYNC, s+1 before s MACs; modes 6, 8).
// kPipeDepth == 2: 2-deep expert prefetch (s=0,1 before BAR.SYNC, s+2 before s MACs; modes 7, 9).
template <
    int kK,
    int kTopK,
    int kTileDiv,
    int kThreads,
    bool kFuseSharedGate,
    bool kUsePDL,
    int kPipeDepth = 0,
    bool kEnableVT = false>
__global__ __launch_bounds__(kThreads) void moe_w4a16_w2_reduce_v3_kernel(
    const MoeW4A16W2Params __grid_constant__ params) {
  using namespace device;
  static_assert(kK == 640 && kTopK == 10 && (kTileDiv == 4 || kTileDiv == 8));
  static_assert(kPipeDepth >= 0 && kPipeDepth <= 2);
  constexpr uint32_t kKTiles = kK >> 4;  // 40
  constexpr uint32_t kLocalThCount = (kTileDiv == 8) ? 4 : 8;
  constexpr uint32_t kNumKW = kThreads / kLocalThCount;
  constexpr uint32_t kOutCols = (kTileDiv == 8) ? 8 : 16;
  constexpr uint32_t kWarps = kThreads / 32;

  const uint32_t subtile_global = blockIdx.x;
  const uint32_t m = blockIdx.y;
  const uint32_t n_tile = subtile_global / kTileDiv;
  const uint32_t sub_idx = subtile_global - n_tile * kTileDiv;

  const uint32_t tid = threadIdx.x;
  const uint32_t k_worker = tid / kLocalThCount;
  const uint32_t local_th = tid - k_worker * kLocalThCount;
  const uint32_t th_id = sub_idx * kLocalThCount + local_th;
  const uint32_t tc_col = th_id >> 2;
  const uint32_t local_col = local_th >> 2;
  const uint32_t row_pair_idx = (th_id & 3) * 2;

  static_assert(kKTiles % kNumKW == 0);
  constexpr uint32_t kKIters = kKTiles / kNumKW;  // 1 (320 thr or div=8) or 2 (div=4, 160 thr)

  __shared__ int32_t smem_eids[kTopK];
  __shared__ float smem_scale[kTopK];
  __shared__ __half2 smem_h2[kTopK * (kK / 2)];  // 12.8 KB

  const uint32_t n_tiles = params.N >> 6;
  const uint32_t tile_u4_off = n_tile * 32 + th_id;
  const uint32_t s_col_off = n_tile * 64 + tc_col * 8;
  const uint32_t k_tile_u4_stride = n_tiles * 32;
  const int64_t exp_u4_stride = static_cast<int64_t>(kKTiles) * k_tile_u4_stride;
  const int64_t exp_s_stride = static_cast<int64_t>(kKTiles) * params.N;

  const uint4* __restrict__ w2_u4 = reinterpret_cast<const uint4*>(params.w2);
  const uint8_t* __restrict__ s2_u8 = params.w2_scale;

  float sg_dot = 0.0f;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  if constexpr (kPipeDepth == 0) {
    // Exact baseline path (modes 0, 1, 2) with PDLWaitPrimary strictly above topk_ids/topk_weights/inter.
    PDLWaitPrimary<kUsePDL>();

    if (tid < kTopK) {
      const int32_t eid = params.topk_ids[static_cast<int64_t>(m) * kTopK + tid];
      const float tw = params.topk_weights[static_cast<int64_t>(m) * kTopK + tid];
      if constexpr (kEnableVT) {
        if (eid >= 0 && tw != 0.0f) {
          smem_eids[tid] = eid;
          smem_scale[tid] = tw * decode_marlin_gscale(params.w2_gscale, eid);
        } else {
          smem_eids[tid] = -1;
          smem_scale[tid] = 0.0f;
        }
      } else {
        smem_eids[tid] = eid;
        smem_scale[tid] = tw * decode_marlin_gscale(params.w2_gscale, eid);
      }
    }
    __syncthreads();

    const int32_t e0 = smem_eids[0];
    uint4 wv0;
    uint2 sv0;
    if constexpr (kEnableVT) {
      wv0 = {};
      sv0 = {};
      if (e0 >= 0) {
        wv0 = *(w2_u4 + e0 * exp_u4_stride + tile_u4_off +
                static_cast<int64_t>(k_worker) * k_tile_u4_stride);
        sv0 = *reinterpret_cast<const uint2*>(
            s2_u8 + e0 * exp_s_stride + s_col_off + static_cast<int64_t>(k_worker) * params.N);
      }
    } else {
      wv0 = *(w2_u4 + e0 * exp_u4_stride + tile_u4_off +
              static_cast<int64_t>(k_worker) * k_tile_u4_stride);
      sv0 = *reinterpret_cast<const uint2*>(
          s2_u8 + e0 * exp_s_stride + s_col_off + static_cast<int64_t>(k_worker) * params.N);
    }

    const __nv_bfloat16* inter_m = params.inter + static_cast<int64_t>(m) * kTopK * kK;
    for (uint32_t kt_global = tid; kt_global < kTopK * kKTiles; kt_global += kThreads) {
      const __nv_bfloat16* h_ptr = inter_m + kt_global * 16;
      const uint4 hv0 = *reinterpret_cast<const uint4*>(h_ptr);
      const uint4 hv1 = *reinterpret_cast<const uint4*>(h_ptr + 8);
      const __nv_bfloat162* lo2 = reinterpret_cast<const __nv_bfloat162*>(&hv0);
      const __nv_bfloat162* hi2 = reinterpret_cast<const __nv_bfloat162*>(&hv1);
      __half2* dst = smem_h2 + kt_global * 8;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 fl = __bfloat1622float2(lo2[i]);
        float2 fh = __bfloat1622float2(hi2[i]);
        dst[i * 2 + 0] = __floats2half2_rn(fl.x, fh.x);
        dst[i * 2 + 1] = __floats2half2_rn(fl.y, fh.y);
      }
    }

    if constexpr (kFuseSharedGate) {
      const __nv_bfloat16* xm = params.x + static_cast<int64_t>(m) * params.N;
      for (uint32_t off = tid * 8; off < params.N; off += kThreads * 8) {
        const uint4 xv = *reinterpret_cast<const uint4*>(xm + off);
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(params.shared_gate_w + off));
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float2 xf = __bfloat1622float2(x2[i]);
          float2 wf = __bfloat1622float2(w2[i]);
          sg_dot = fmaf(xf.x, wf.x, sg_dot);
          sg_dot = fmaf(xf.y, wf.y, sg_dot);
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (uint32_t slot = 0; slot < kTopK; ++slot) {
      const int32_t e = (slot == 0) ? e0 : smem_eids[slot];
      if constexpr (kEnableVT) {
        if (e < 0) continue;
      }
      const float sc = smem_scale[slot];
      const uint4* w_e = w2_u4 + e * exp_u4_stride + tile_u4_off;
      const uint8_t* s_e = s2_u8 + e * exp_s_stride + s_col_off;

      float acc_slot[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll
      for (uint32_t it = 0; it < kKIters; ++it) {
        const uint32_t kt = k_worker + it * kNumKW;
        const uint32_t h_off = (slot * kKTiles + kt) * 8 + row_pair_idx;
        const __half2 x_08 = smem_h2[h_off];
        const __half2 x_19 = smem_h2[h_off + 1];

        const uint4 wv = (slot == 0 && it == 0)
            ? wv0
            : __ldg(w_e + static_cast<int64_t>(kt) * k_tile_u4_stride);
        const uint2 sv = (slot == 0 && it == 0)
            ? sv0
            : __ldg(reinterpret_cast<const uint2*>(s_e + static_cast<int64_t>(kt) * params.N));

        marlin_fp4_word_mac_f16(wv.x, decode_marlin_scale_f32(sv.x & 0xFFu), decode_marlin_scale_f32((sv.x >> 16) & 0xFFu), x_08, x_19, acc_slot[0], acc_slot[1]);
        marlin_fp4_word_mac_f16(wv.y, decode_marlin_scale_f32((sv.x >> 8) & 0xFFu), decode_marlin_scale_f32(sv.x >> 24), x_08, x_19, acc_slot[2], acc_slot[3]);
        marlin_fp4_word_mac_f16(wv.z, decode_marlin_scale_f32(sv.y & 0xFFu), decode_marlin_scale_f32((sv.y >> 16) & 0xFFu), x_08, x_19, acc_slot[4], acc_slot[5]);
        marlin_fp4_word_mac_f16(wv.w, decode_marlin_scale_f32((sv.y >> 8) & 0xFFu), decode_marlin_scale_f32(sv.y >> 24), x_08, x_19, acc_slot[6], acc_slot[7]);
      }

#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[i] = fmaf(acc_slot[i], sc, acc[i]);
      }
    }
  } else {
    // Software-pipelined expert prefetch path (kPipeDepth = 1 or 2, kKIters == 1).
    // PDL SAFETY: PDLWaitPrimary MUST precede reading topk_ids/topk_weights/inter (plain loads, no __ldg!).
    static_assert(kKIters == 1);
    PDLWaitPrimary<kUsePDL>();

    const uint4* w2_kw =
        w2_u4 + tile_u4_off + static_cast<int64_t>(k_worker) * k_tile_u4_stride;
    const uint8_t* s2_kw =
        s2_u8 + s_col_off + static_cast<int64_t>(k_worker) * params.N;

    const int32_t* topk_ids_m = params.topk_ids + static_cast<int64_t>(m) * kTopK;
    uint4 wv0;
    uint2 sv0;
    uint4 wv1;
    uint2 sv1;
    if constexpr (kEnableVT) {
      const float* topk_w_m = params.topk_weights + static_cast<int64_t>(m) * kTopK;
      const int32_t e0 = (topk_w_m[0] != 0.0f) ? topk_ids_m[0] : -1;
      wv0 = {};
      sv0 = {};
      if (e0 >= 0) {
        wv0 = __ldg(w2_kw + e0 * exp_u4_stride);
        sv0 = __ldg(reinterpret_cast<const uint2*>(s2_kw + e0 * exp_s_stride));
      }
      wv1 = {};
      sv1 = {};
      if constexpr (kPipeDepth == 2) {
        const int32_t e1 = (topk_w_m[1] != 0.0f) ? topk_ids_m[1] : -1;
        if (e1 >= 0) {
          wv1 = __ldg(w2_kw + e1 * exp_u4_stride);
          sv1 = __ldg(reinterpret_cast<const uint2*>(s2_kw + e1 * exp_s_stride));
        }
      }
    } else {
      const int32_t e0 = topk_ids_m[0];
      wv0 = __ldg(w2_kw + e0 * exp_u4_stride);
      sv0 = __ldg(reinterpret_cast<const uint2*>(s2_kw + e0 * exp_s_stride));
      if constexpr (kPipeDepth == 2) {
        const int32_t e1 = topk_ids_m[1];
        wv1 = __ldg(w2_kw + e1 * exp_u4_stride);
        sv1 = __ldg(reinterpret_cast<const uint2*>(s2_kw + e1 * exp_s_stride));
      }
    }

    // Overlap initial expert DRAM fetches with smem_eids/scale, smem_h2 conversion, sg_dot, and 1 BAR.SYNC!
    if (tid < kTopK) {
      const int32_t eid = topk_ids_m[tid];
      const float tw = params.topk_weights[static_cast<int64_t>(m) * kTopK + tid];
      if constexpr (kEnableVT) {
        if (eid >= 0 && tw != 0.0f) {
          smem_eids[tid] = eid;
          smem_scale[tid] = tw * decode_marlin_gscale(params.w2_gscale, eid);
        } else {
          smem_eids[tid] = -1;
          smem_scale[tid] = 0.0f;
        }
      } else {
        smem_eids[tid] = eid;
        smem_scale[tid] = tw * decode_marlin_gscale(params.w2_gscale, eid);
      }
    }

    const __nv_bfloat16* inter_m = params.inter + static_cast<int64_t>(m) * kTopK * kK;
    for (uint32_t kt_global = tid; kt_global < kTopK * kKTiles; kt_global += kThreads) {
      const __nv_bfloat16* h_ptr = inter_m + kt_global * 16;
      const uint4 hv0 = *reinterpret_cast<const uint4*>(h_ptr);
      const uint4 hv1 = *reinterpret_cast<const uint4*>(h_ptr + 8);
      const __nv_bfloat162* lo2 = reinterpret_cast<const __nv_bfloat162*>(&hv0);
      const __nv_bfloat162* hi2 = reinterpret_cast<const __nv_bfloat162*>(&hv1);
      __half2* dst = smem_h2 + kt_global * 8;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 fl = __bfloat1622float2(lo2[i]);
        float2 fh = __bfloat1622float2(hi2[i]);
        dst[i * 2 + 0] = __floats2half2_rn(fl.x, fh.x);
        dst[i * 2 + 1] = __floats2half2_rn(fl.y, fh.y);
      }
    }

    if constexpr (kFuseSharedGate) {
      const __nv_bfloat16* xm = params.x + static_cast<int64_t>(m) * params.N;
      for (uint32_t off = tid * 8; off < params.N; off += kThreads * 8) {
        const uint4 xv = *reinterpret_cast<const uint4*>(xm + off);
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(params.shared_gate_w + off));
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float2 xf = __bfloat1622float2(x2[i]);
          float2 wf = __bfloat1622float2(w2[i]);
          sg_dot = fmaf(xf.x, wf.x, sg_dot);
          sg_dot = fmaf(xf.y, wf.y, sg_dot);
        }
      }
    }
    __syncthreads();

    unroll_steps<kTopK>([&](auto slot_c) {
      constexpr uint32_t slot = decltype(slot_c)::value;

      uint4 wv_next;
      uint2 sv_next;
      if constexpr (kEnableVT) {
        wv_next = {};
        sv_next = {};
        if constexpr (slot + kPipeDepth < kTopK) {
          const int32_t e_next = smem_eids[slot + kPipeDepth];
          if (e_next >= 0) {
            wv_next = __ldg(w2_kw + e_next * exp_u4_stride);
            sv_next = __ldg(reinterpret_cast<const uint2*>(s2_kw + e_next * exp_s_stride));
          }
        }

        if (smem_eids[slot] >= 0) {
          const uint32_t h_off = (slot * kKTiles + k_worker) * 8 + row_pair_idx;
          const __half2 x_08 = smem_h2[h_off];
          const __half2 x_19 = smem_h2[h_off + 1];

          float acc_slot[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          marlin_fp4_word_mac_f16(wv0.x, decode_marlin_scale_f32(sv0.x & 0xFFu), decode_marlin_scale_f32((sv0.x >> 16) & 0xFFu), x_08, x_19, acc_slot[0], acc_slot[1]);
          marlin_fp4_word_mac_f16(wv0.y, decode_marlin_scale_f32((sv0.x >> 8) & 0xFFu), decode_marlin_scale_f32(sv0.x >> 24), x_08, x_19, acc_slot[2], acc_slot[3]);
          marlin_fp4_word_mac_f16(wv0.z, decode_marlin_scale_f32(sv0.y & 0xFFu), decode_marlin_scale_f32((sv0.y >> 16) & 0xFFu), x_08, x_19, acc_slot[4], acc_slot[5]);
          marlin_fp4_word_mac_f16(wv0.w, decode_marlin_scale_f32((sv0.y >> 8) & 0xFFu), decode_marlin_scale_f32(sv0.y >> 24), x_08, x_19, acc_slot[6], acc_slot[7]);

          const float sc = smem_scale[slot];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(acc_slot[i], sc, acc[i]);
          }
        }
      } else {
        if constexpr (slot + kPipeDepth < kTopK) {
          const int32_t e_next = smem_eids[slot + kPipeDepth];
          wv_next = __ldg(w2_kw + e_next * exp_u4_stride);
          sv_next = __ldg(reinterpret_cast<const uint2*>(s2_kw + e_next * exp_s_stride));
        }

        const uint32_t h_off = (slot * kKTiles + k_worker) * 8 + row_pair_idx;
        const __half2 x_08 = smem_h2[h_off];
        const __half2 x_19 = smem_h2[h_off + 1];

        float acc_slot[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        marlin_fp4_word_mac_f16(wv0.x, decode_marlin_scale_f32(sv0.x & 0xFFu), decode_marlin_scale_f32((sv0.x >> 16) & 0xFFu), x_08, x_19, acc_slot[0], acc_slot[1]);
        marlin_fp4_word_mac_f16(wv0.y, decode_marlin_scale_f32((sv0.x >> 8) & 0xFFu), decode_marlin_scale_f32(sv0.x >> 24), x_08, x_19, acc_slot[2], acc_slot[3]);
        marlin_fp4_word_mac_f16(wv0.z, decode_marlin_scale_f32(sv0.y & 0xFFu), decode_marlin_scale_f32((sv0.y >> 16) & 0xFFu), x_08, x_19, acc_slot[4], acc_slot[5]);
        marlin_fp4_word_mac_f16(wv0.w, decode_marlin_scale_f32((sv0.y >> 8) & 0xFFu), decode_marlin_scale_f32(sv0.y >> 24), x_08, x_19, acc_slot[6], acc_slot[7]);

        const float sc = smem_scale[slot];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[i] = fmaf(acc_slot[i], sc, acc[i]);
        }
      }

      if constexpr (kPipeDepth == 1) {
        if constexpr (slot + 1 < kTopK) {
          wv0 = wv_next;
          sv0 = sv_next;
        }
      } else {
        if constexpr (slot + 1 < kTopK) {
          wv0 = wv1;
          sv0 = sv1;
        }
        if constexpr (slot + 2 < kTopK) {
          wv1 = wv_next;
          sv1 = sv_next;
        }
      }
    });
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 1);
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 2);
  }

  __shared__ float smem_out[kNumKW][kOutCols];
  __shared__ float smem_sg[kWarps];
  if ((local_th & 3) == 0) {
    const uint32_t col_base = local_col * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      smem_out[k_worker][col_base + i] = acc[i];
    }
  }
  if constexpr (kFuseSharedGate) {
    float w_sg = warp::reduce_sum(sg_dot);
    if ((tid & 31) == 0) smem_sg[tid >> 5] = w_sg;
  }
  __syncthreads();

  if (tid < kOutCols) {
    float sum = 0.0f;
#pragma unroll
    for (uint32_t kw = 0; kw < kNumKW; ++kw) {
      sum += smem_out[kw][tid];
    }

    const uint32_t lc = tid >> 3;
    const uint32_t sub = tid & 7;
    const uint32_t w_idx = sub >> 1;
    const uint32_t half_off = (sub & 1) << 3;
    const uint32_t tc_c = (kTileDiv == 8) ? sub_idx : (sub_idx * 2 + lc);
    const uint32_t col = n_tile * 64 + w_idx * 16 + half_off + tc_c;

    if constexpr (kFuseSharedGate) {
      float g_logit = 0.0f;
#pragma unroll
      for (uint32_t w = 0; w < kWarps; ++w) g_logit += smem_sg[w];
      const float gate = 1.0f / (1.0f + __expf(-g_logit));
      const float sh = __bfloat162float(params.shared_out[static_cast<int64_t>(m) * params.N + col]);
      sum = fmaf(gate, sh, sum);
    }

    params.out[static_cast<int64_t>(m) * params.N + col] = __float2bfloat16(sum);
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Per-subtile expert split-K W2 kernel with atomic completion counter (ZERO global spin-barriers!).
// MUST be launched with enable_pdl(false) so CUDA-Graph replay is 100% deadlock-free.
// Grid: dim3((N >> 6) * kTileDiv, kExpSplits, M), Block: kThreads.
template <
    int kK,
    int kTopK,
    int kExpSplits,
    int kTileDiv,
    int kThreads,
    bool kFuseSharedGate,
    bool kEnableVT = false>
__global__ __launch_bounds__(kThreads) void moe_w4a16_w2_splitk_kernel(
    const MoeW4A16W2SplitKParams __grid_constant__ params) {
  using namespace device;
  static_assert(kK == 640 && kTopK == 10 && (kTopK % kExpSplits == 0));
  static_assert(kTileDiv == 4 || kTileDiv == 8);
  constexpr uint32_t kSlotsPerSplit = kTopK / kExpSplits;
  constexpr uint32_t kKTiles = kK >> 4;  // 40
  constexpr uint32_t kLocalThCount = (kTileDiv == 8) ? 4 : 8;
  constexpr uint32_t kNumKW = kThreads / kLocalThCount;
  constexpr uint32_t kOutCols = (kTileDiv == 8) ? 8 : 16;
  constexpr uint32_t kWarps = kThreads / 32;
  static_assert(kKTiles % kNumKW == 0);
  constexpr uint32_t kKIters = kKTiles / kNumKW;
  constexpr uint32_t kTotalSteps = kSlotsPerSplit * kKIters;

  const uint32_t subtile_global = blockIdx.x;
  const uint32_t split_id = blockIdx.y;
  const uint32_t m = blockIdx.z;
  const uint32_t n_subtiles = gridDim.x;
  const uint32_t slot_start = split_id * kSlotsPerSplit;

  const uint32_t n_tile = subtile_global / kTileDiv;
  const uint32_t sub_idx = subtile_global - n_tile * kTileDiv;

  const uint32_t tid = threadIdx.x;
  const uint32_t k_worker = tid / kLocalThCount;
  const uint32_t local_th = tid - k_worker * kLocalThCount;
  const uint32_t th_id = sub_idx * kLocalThCount + local_th;
  const uint32_t tc_col = th_id >> 2;
  const uint32_t local_col = local_th >> 2;
  const uint32_t row_pair_idx = (th_id & 3) * 2;

  const uint32_t n_tiles = params.N >> 6;
  const uint32_t tile_u4_off = n_tile * 32 + th_id;
  const uint32_t s_col_off = n_tile * 64 + tc_col * 8;
  const uint32_t k_tile_u4_stride = n_tiles * 32;
  const int64_t exp_u4_stride = static_cast<int64_t>(kKTiles) * k_tile_u4_stride;
  const int64_t exp_s_stride = static_cast<int64_t>(kKTiles) * params.N;

  const uint4* __restrict__ w2_u4 = reinterpret_cast<const uint4*>(params.w2);
  const uint8_t* __restrict__ s2_u8 = params.w2_scale;

  // Broadcast first expert id in this split and issue its DRAM fetch immediately!
  uint4 wv;
  uint2 sv;
  if constexpr (kEnableVT) {
    const int32_t e0_raw = params.topk_ids[static_cast<int64_t>(m) * kTopK + slot_start];
    const float tw0_raw = params.topk_weights[static_cast<int64_t>(m) * kTopK + slot_start];
    const int32_t e0 = (e0_raw >= 0 && tw0_raw != 0.0f) ? e0_raw : -1;
    wv = {};
    sv = {};
    if (e0 >= 0) {
      wv = __ldg(
          w2_u4 + e0 * exp_u4_stride + tile_u4_off +
          static_cast<int64_t>(k_worker) * k_tile_u4_stride);
      sv = __ldg(reinterpret_cast<const uint2*>(
          s2_u8 + e0 * exp_s_stride + s_col_off +
          static_cast<int64_t>(k_worker) * params.N));
    }
  } else {
    const int32_t e0 = params.topk_ids[static_cast<int64_t>(m) * kTopK + slot_start];
    wv = __ldg(
        w2_u4 + e0 * exp_u4_stride + tile_u4_off +
        static_cast<int64_t>(k_worker) * k_tile_u4_stride);
    sv = __ldg(reinterpret_cast<const uint2*>(
        s2_u8 + e0 * exp_s_stride + s_col_off +
        static_cast<int64_t>(k_worker) * params.N));
  }

  // Only load the `kSlotsPerSplit` slots owned by this split into SMEM (2.56 KB for kExpSplits=5!).
  __shared__ int32_t smem_eids[kSlotsPerSplit];
  __shared__ float smem_scale[kSlotsPerSplit];
  __shared__ __half2 smem_h2[kSlotsPerSplit * (kK / 2)];

  if (tid < kSlotsPerSplit) {
    const uint32_t slot = slot_start + tid;
    const int32_t eid = params.topk_ids[static_cast<int64_t>(m) * kTopK + slot];
    const float tw = params.topk_weights[static_cast<int64_t>(m) * kTopK + slot];
    if constexpr (kEnableVT) {
      if (eid >= 0 && tw != 0.0f) {
        smem_eids[tid] = eid;
        smem_scale[tid] = tw * decode_marlin_gscale(params.w2_gscale, eid);
      } else {
        smem_eids[tid] = -1;
        smem_scale[tid] = 0.0f;
      }
    } else {
      smem_eids[tid] = eid;
      smem_scale[tid] = tw * decode_marlin_gscale(params.w2_gscale, eid);
    }
  }

  const __nv_bfloat16* inter_split =
      params.inter + (static_cast<int64_t>(m) * kTopK + slot_start) * kK;
  for (uint32_t kt_local = tid; kt_local < kSlotsPerSplit * kKTiles; kt_local += kThreads) {
    const __nv_bfloat16* h_ptr = inter_split + kt_local * 16;
    const uint4 hv0 = *reinterpret_cast<const uint4*>(h_ptr);
    const uint4 hv1 = *reinterpret_cast<const uint4*>(h_ptr + 8);
    const __nv_bfloat162* lo2 = reinterpret_cast<const __nv_bfloat162*>(&hv0);
    const __nv_bfloat162* hi2 = reinterpret_cast<const __nv_bfloat162*>(&hv1);
    __half2* dst = smem_h2 + kt_local * 8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 fl = __bfloat1622float2(lo2[i]);
      float2 fh = __bfloat1622float2(hi2[i]);
      dst[i * 2 + 0] = __floats2half2_rn(fl.x, fh.x);
      dst[i * 2 + 1] = __floats2half2_rn(fl.y, fh.y);
    }
  }
  __syncthreads();

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float acc_slot[8];

  unroll_steps<kTotalSteps>([&](auto step_c) {
    constexpr uint32_t step = decltype(step_c)::value;
    constexpr uint32_t ls = step / kKIters;
    constexpr uint32_t it = step % kKIters;

    if constexpr (it == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) acc_slot[i] = 0.f;
    }

    // Software-pipeline: prefetch next step's (slot/kt) weight+scale BEFORE current MACs!
    uint4 wv_next;
    uint2 sv_next;
    if constexpr (kEnableVT) {
      wv_next = {};
      sv_next = {};
      if constexpr (step + 1 < kTotalSteps) {
        constexpr uint32_t ls_next = (step + 1) / kKIters;
        constexpr uint32_t it_next = (step + 1) % kKIters;
        const int32_t e_next = smem_eids[ls_next];
        if (e_next >= 0) {
          const uint32_t kt_next = k_worker + it_next * kNumKW;
          wv_next = __ldg(
              w2_u4 + e_next * exp_u4_stride + tile_u4_off +
              static_cast<int64_t>(kt_next) * k_tile_u4_stride);
          sv_next = __ldg(reinterpret_cast<const uint2*>(
              s2_u8 + e_next * exp_s_stride + s_col_off +
              static_cast<int64_t>(kt_next) * params.N));
        }
      }

      if (smem_eids[ls] >= 0) {
        const uint32_t kt = k_worker + it * kNumKW;
        const uint32_t h_off = (ls * kKTiles + kt) * 8 + row_pair_idx;
        const __half2 x_08 = smem_h2[h_off];
        const __half2 x_19 = smem_h2[h_off + 1];

        marlin_fp4_word_mac_f16(wv.x, decode_marlin_scale_f32(sv.x & 0xFFu), decode_marlin_scale_f32((sv.x >> 16) & 0xFFu), x_08, x_19, acc_slot[0], acc_slot[1]);
        marlin_fp4_word_mac_f16(wv.y, decode_marlin_scale_f32((sv.x >> 8) & 0xFFu), decode_marlin_scale_f32(sv.x >> 24), x_08, x_19, acc_slot[2], acc_slot[3]);
        marlin_fp4_word_mac_f16(wv.z, decode_marlin_scale_f32(sv.y & 0xFFu), decode_marlin_scale_f32((sv.y >> 16) & 0xFFu), x_08, x_19, acc_slot[4], acc_slot[5]);
        marlin_fp4_word_mac_f16(wv.w, decode_marlin_scale_f32((sv.y >> 8) & 0xFFu), decode_marlin_scale_f32(sv.y >> 24), x_08, x_19, acc_slot[6], acc_slot[7]);

        if constexpr (it == kKIters - 1) {
          const float sc = smem_scale[ls];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(acc_slot[i], sc, acc[i]);
          }
        }
      }
    } else {
      if constexpr (step + 1 < kTotalSteps) {
        constexpr uint32_t ls_next = (step + 1) / kKIters;
        constexpr uint32_t it_next = (step + 1) % kKIters;
        const int32_t e_next = smem_eids[ls_next];
        const uint32_t kt_next = k_worker + it_next * kNumKW;
        wv_next = __ldg(
            w2_u4 + e_next * exp_u4_stride + tile_u4_off +
            static_cast<int64_t>(kt_next) * k_tile_u4_stride);
        sv_next = __ldg(reinterpret_cast<const uint2*>(
            s2_u8 + e_next * exp_s_stride + s_col_off +
            static_cast<int64_t>(kt_next) * params.N));
      }

      const uint32_t kt = k_worker + it * kNumKW;
      const uint32_t h_off = (ls * kKTiles + kt) * 8 + row_pair_idx;
      const __half2 x_08 = smem_h2[h_off];
      const __half2 x_19 = smem_h2[h_off + 1];

      marlin_fp4_word_mac_f16(wv.x, decode_marlin_scale_f32(sv.x & 0xFFu), decode_marlin_scale_f32((sv.x >> 16) & 0xFFu), x_08, x_19, acc_slot[0], acc_slot[1]);
      marlin_fp4_word_mac_f16(wv.y, decode_marlin_scale_f32((sv.x >> 8) & 0xFFu), decode_marlin_scale_f32(sv.x >> 24), x_08, x_19, acc_slot[2], acc_slot[3]);
      marlin_fp4_word_mac_f16(wv.z, decode_marlin_scale_f32(sv.y & 0xFFu), decode_marlin_scale_f32((sv.y >> 16) & 0xFFu), x_08, x_19, acc_slot[4], acc_slot[5]);
      marlin_fp4_word_mac_f16(wv.w, decode_marlin_scale_f32((sv.y >> 8) & 0xFFu), decode_marlin_scale_f32(sv.y >> 24), x_08, x_19, acc_slot[6], acc_slot[7]);

      if constexpr (it == kKIters - 1) {
        const float sc = smem_scale[ls];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[i] = fmaf(acc_slot[i], sc, acc[i]);
        }
      }
    }

    if constexpr (step + 1 < kTotalSteps) {
      wv = wv_next;
      sv = sv_next;
    }
  });

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 1);
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 2);
  }

  __shared__ float smem_out[kNumKW][kOutCols];
  if ((local_th & 3) == 0) {
    const uint32_t col_base = local_col * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      smem_out[k_worker][col_base + i] = acc[i];
    }
  }
  __syncthreads();

  uint32_t col = 0;
  if (tid < kOutCols) {
    float sum = 0.0f;
#pragma unroll
    for (uint32_t kw = 0; kw < kNumKW; ++kw) {
      sum += smem_out[kw][tid];
    }

    const uint32_t lc = tid >> 3;
    const uint32_t sub = tid & 7;
    const uint32_t w_idx = sub >> 1;
    const uint32_t half_off = (sub & 1) << 3;
    const uint32_t tc_c = (kTileDiv == 8) ? sub_idx : (sub_idx * 2 + lc);
    col = n_tile * 64 + w_idx * 16 + half_off + tc_c;

    const int64_t p_idx =
        (static_cast<int64_t>(m) * kExpSplits + split_id) * params.N + col;
    __stcg(&params.partials[p_idx], sum);
    __threadfence();
  }
  __syncthreads();

  __shared__ uint32_t s_is_last;
  const uint32_t done_idx = m * n_subtiles + subtile_global;
  if (tid == 0) {
    const int32_t prev = atomicAdd(&params.done[done_idx], 1);
    s_is_last = (prev == static_cast<int32_t>(kExpSplits - 1)) ? 1u : 0u;
  }
  __syncthreads();

  if (!s_is_last) {
    return;
  }

  __shared__ float smem_sg[kWarps];
  if constexpr (kFuseSharedGate) {
    float sg_dot = 0.0f;
    const __nv_bfloat16* xm = params.x + static_cast<int64_t>(m) * params.N;
    for (uint32_t off = tid * 8; off < params.N; off += kThreads * 8) {
      const uint4 xv = *reinterpret_cast<const uint4*>(xm + off);
      const uint4 wv_sg = __ldg(reinterpret_cast<const uint4*>(params.shared_gate_w + off));
      const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
      const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv_sg);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 xf = __bfloat1622float2(x2[i]);
        float2 wf = __bfloat1622float2(w2[i]);
        sg_dot = fmaf(xf.x, wf.x, sg_dot);
        sg_dot = fmaf(xf.y, wf.y, sg_dot);
      }
    }
    float w_sg = warp::reduce_sum(sg_dot);
    if ((tid & 31) == 0) smem_sg[tid >> 5] = w_sg;
    __syncthreads();
  }

  if (tid < kOutCols) {
    __threadfence();
    float total = 0.0f;
    const int64_t base_m = static_cast<int64_t>(m) * kExpSplits * params.N + col;
#pragma unroll
    for (uint32_t s = 0; s < kExpSplits; ++s) {
      total += __ldcg(&params.partials[base_m + static_cast<int64_t>(s) * params.N]);
    }

    if constexpr (kFuseSharedGate) {
      float g_logit = 0.0f;
#pragma unroll
      for (uint32_t w = 0; w < kWarps; ++w) g_logit += smem_sg[w];
      const float gate = 1.0f / (1.0f + __expf(-g_logit));
      const float sh = __bfloat162float(
          params.shared_out[static_cast<int64_t>(m) * params.N + col]);
      total = fmaf(gate, sh, total);
    }

    params.out[static_cast<int64_t>(m) * params.N + col] = __float2bfloat16(total);
    if (tid == 0) {
      __stcg(&params.done[done_idx], 0);
    }
  }
}


// 2-Stage ZERO-ATOMIC FULL-PDL W2 kernels (modes 10, 11, 12).
// Stage 1: computes partial sums per (m, split_id) and writes to L2-resident `partials`.
// Grid: dim3((N >> 6) * 4, M * kExpSplits), Block: kThreads (160 or 320).
template <int kK, int kTopK, int kExpSplits, int kThreads, bool kUsePDL, bool kEnableVT = false>
__global__ __launch_bounds__(kThreads) void moe_w4a16_w2_part_kernel(
    const MoeW4A16W2SplitKParams __grid_constant__ params) {
  using namespace device;
  static_assert(kK == 640 && kTopK == 10 && (kTopK % kExpSplits == 0));
  constexpr uint32_t kSlotsPerSplit = kTopK / kExpSplits;  // 1 or 2
  constexpr uint32_t kKTiles = kK >> 4;                    // 40
  constexpr uint32_t kLocalThCount = 8;                    // kTileDiv == 4
  constexpr uint32_t kNumKW = kThreads / kLocalThCount;    // 20 or 40
  constexpr uint32_t kOutCols = 16;
  static_assert(kKTiles % kNumKW == 0);
  constexpr uint32_t kKIters = kKTiles / kNumKW;           // 1 or 2

  const uint32_t subtile_global = blockIdx.x;
  const uint32_t split_global = blockIdx.y;
  const uint32_t m = split_global / kExpSplits;
  const uint32_t split_id = split_global - m * kExpSplits;
  const uint32_t slot_start = split_id * kSlotsPerSplit;

  const uint32_t n_tile = subtile_global >> 2;
  const uint32_t sub_idx = subtile_global & 3;

  const uint32_t tid = threadIdx.x;
  const uint32_t k_worker = tid >> 3;
  const uint32_t local_th = tid & 7;
  const uint32_t th_id = (sub_idx << 3) | local_th;
  const uint32_t tc_col = th_id >> 2;
  const uint32_t local_col = local_th >> 2;
  const uint32_t row_pair_idx = (th_id & 3) * 2;

  // PDL SAFETY: PDLWaitPrimary MUST precede reading topk_ids, topk_weights, and inter (plain loads!).
  PDLWaitPrimary<kUsePDL>();

  const uint32_t n_tiles = params.N >> 6;
  const uint32_t tile_u4_off = n_tile * 32 + th_id;
  const uint32_t s_col_off = n_tile * 64 + tc_col * 8;
  const uint32_t k_tile_u4_stride = n_tiles * 32;
  const int64_t exp_u4_stride = static_cast<int64_t>(kKTiles) * k_tile_u4_stride;
  const int64_t exp_s_stride = static_cast<int64_t>(kKTiles) * params.N;

  const uint4* __restrict__ w2_u4 = reinterpret_cast<const uint4*>(params.w2);
  const uint8_t* __restrict__ s2_u8 = params.w2_scale;

  const int32_t* topk_ids_s = params.topk_ids + static_cast<int64_t>(m) * kTopK + slot_start;
  const float* topk_w_s = params.topk_weights + static_cast<int64_t>(m) * kTopK + slot_start;

  int32_t e0;
  uint4 wv;
  uint2 sv;
  int32_t e1;
  float sc0;
  float sc1 = 0.0f;
  if constexpr (kEnableVT) {
    const int32_t e0_raw = topk_ids_s[0];
    const float tw0 = topk_w_s[0];
    e0 = (e0_raw >= 0 && tw0 != 0.0f) ? e0_raw : -1;
    wv = {};
    sv = {};
    if (e0 >= 0) {
      wv = __ldg(
          w2_u4 + e0 * exp_u4_stride + tile_u4_off +
          static_cast<int64_t>(k_worker) * k_tile_u4_stride);
      sv = __ldg(reinterpret_cast<const uint2*>(
          s2_u8 + e0 * exp_s_stride + s_col_off +
          static_cast<int64_t>(k_worker) * params.N));
    }
    e1 = -1;
    sc0 = (e0 >= 0) ? (tw0 * decode_marlin_gscale(params.w2_gscale, e0)) : 0.0f;
    if constexpr (kSlotsPerSplit == 2) {
      const int32_t e1_raw = topk_ids_s[1];
      const float tw1 = topk_w_s[1];
      if (e1_raw >= 0 && tw1 != 0.0f) {
        e1 = e1_raw;
        sc1 = tw1 * decode_marlin_gscale(params.w2_gscale, e1);
      }
    }
  } else {
    e0 = topk_ids_s[0];
    wv = __ldg(
        w2_u4 + e0 * exp_u4_stride + tile_u4_off +
        static_cast<int64_t>(k_worker) * k_tile_u4_stride);
    sv = __ldg(reinterpret_cast<const uint2*>(
        s2_u8 + e0 * exp_s_stride + s_col_off +
        static_cast<int64_t>(k_worker) * params.N));
    e1 = e0;
    sc0 = topk_w_s[0] * decode_marlin_gscale(params.w2_gscale, e0);
    if constexpr (kSlotsPerSplit == 2) {
      e1 = topk_ids_s[1];
      sc1 = topk_w_s[1] * decode_marlin_gscale(params.w2_gscale, e1);
    }
  }

  // Tiny SMEM: 1.28 KB (kSlotsPerSplit=1) or 2.56 KB (kSlotsPerSplit=2).
  __shared__ __half2 smem_h2[kSlotsPerSplit * (kK / 2)];
  const __nv_bfloat16* inter_split =
      params.inter + (static_cast<int64_t>(m) * kTopK + slot_start) * kK;
  static_assert(kSlotsPerSplit * kKTiles <= kThreads);
  if (tid < kSlotsPerSplit * kKTiles) {
    const __nv_bfloat16* h_ptr = inter_split + tid * 16;
    const uint4 hv0 = *reinterpret_cast<const uint4*>(h_ptr);
    const uint4 hv1 = *reinterpret_cast<const uint4*>(h_ptr + 8);
    const __nv_bfloat162* lo2 = reinterpret_cast<const __nv_bfloat162*>(&hv0);
    const __nv_bfloat162* hi2 = reinterpret_cast<const __nv_bfloat162*>(&hv1);
    __half2* dst = smem_h2 + tid * 8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 fl = __bfloat1622float2(lo2[i]);
      float2 fh = __bfloat1622float2(hi2[i]);
      dst[i * 2 + 0] = __floats2half2_rn(fl.x, fh.x);
      dst[i * 2 + 1] = __floats2half2_rn(fl.y, fh.y);
    }
  }
  __syncthreads();

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  if constexpr (kSlotsPerSplit == 1) {
    // Single expert per CTA: accumulate unscaled FP32 across kKIters, apply sc0 once in epilogue!
    auto run_single_exp = [&]() {
      unroll_steps<kKIters>([&](auto it_c) {
        constexpr uint32_t it = decltype(it_c)::value;

        uint4 wv_next;
        uint2 sv_next;
        if constexpr (it + 1 < kKIters) {
          const uint32_t kt_next = k_worker + (it + 1) * kNumKW;
          wv_next = __ldg(
              w2_u4 + e0 * exp_u4_stride + tile_u4_off +
              static_cast<int64_t>(kt_next) * k_tile_u4_stride);
          sv_next = __ldg(reinterpret_cast<const uint2*>(
              s2_u8 + e0 * exp_s_stride + s_col_off +
              static_cast<int64_t>(kt_next) * params.N));
        }

        const uint32_t kt = k_worker + it * kNumKW;
        const uint32_t h_off = kt * 8 + row_pair_idx;
        const __half2 x_08 = smem_h2[h_off];
        const __half2 x_19 = smem_h2[h_off + 1];

        marlin_fp4_word_mac_f16(wv.x, decode_marlin_scale_f32(sv.x & 0xFFu), decode_marlin_scale_f32((sv.x >> 16) & 0xFFu), x_08, x_19, acc[0], acc[1]);
        marlin_fp4_word_mac_f16(wv.y, decode_marlin_scale_f32((sv.x >> 8) & 0xFFu), decode_marlin_scale_f32(sv.x >> 24), x_08, x_19, acc[2], acc[3]);
        marlin_fp4_word_mac_f16(wv.z, decode_marlin_scale_f32(sv.y & 0xFFu), decode_marlin_scale_f32((sv.y >> 16) & 0xFFu), x_08, x_19, acc[4], acc[5]);
        marlin_fp4_word_mac_f16(wv.w, decode_marlin_scale_f32((sv.y >> 8) & 0xFFu), decode_marlin_scale_f32(sv.y >> 24), x_08, x_19, acc[6], acc[7]);

        if constexpr (it + 1 < kKIters) {
          wv = wv_next;
          sv = sv_next;
        }
      });
    };
    if constexpr (kEnableVT) {
      if (e0 >= 0) run_single_exp();
    } else {
      run_single_exp();
    }
  } else {
    // Two experts per CTA (kKIters == 1): prefetch e1 before e0's 4 MACs!
    static_assert(kSlotsPerSplit == 2 && kKIters == 1);
    uint4 wv1;
    uint2 sv1;
    if constexpr (kEnableVT) {
      wv1 = {};
      sv1 = {};
      if (e1 >= 0) {
        wv1 = __ldg(
            w2_u4 + e1 * exp_u4_stride + tile_u4_off +
            static_cast<int64_t>(k_worker) * k_tile_u4_stride);
        sv1 = __ldg(reinterpret_cast<const uint2*>(
            s2_u8 + e1 * exp_s_stride + s_col_off +
            static_cast<int64_t>(k_worker) * params.N));
      }
    } else {
      wv1 = __ldg(
          w2_u4 + e1 * exp_u4_stride + tile_u4_off +
          static_cast<int64_t>(k_worker) * k_tile_u4_stride);
      sv1 = __ldg(reinterpret_cast<const uint2*>(
          s2_u8 + e1 * exp_s_stride + s_col_off +
          static_cast<int64_t>(k_worker) * params.N));
    }

    auto run_slot0 = [&]() {
      const uint32_t h_off = k_worker * 8 + row_pair_idx;
      const __half2 x_08 = smem_h2[h_off];
      const __half2 x_19 = smem_h2[h_off + 1];
      float acc_slot[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      marlin_fp4_word_mac_f16(wv.x, decode_marlin_scale_f32(sv.x & 0xFFu), decode_marlin_scale_f32((sv.x >> 16) & 0xFFu), x_08, x_19, acc_slot[0], acc_slot[1]);
      marlin_fp4_word_mac_f16(wv.y, decode_marlin_scale_f32((sv.x >> 8) & 0xFFu), decode_marlin_scale_f32(sv.x >> 24), x_08, x_19, acc_slot[2], acc_slot[3]);
      marlin_fp4_word_mac_f16(wv.z, decode_marlin_scale_f32(sv.y & 0xFFu), decode_marlin_scale_f32((sv.y >> 16) & 0xFFu), x_08, x_19, acc_slot[4], acc_slot[5]);
      marlin_fp4_word_mac_f16(wv.w, decode_marlin_scale_f32((sv.y >> 8) & 0xFFu), decode_marlin_scale_f32(sv.y >> 24), x_08, x_19, acc_slot[6], acc_slot[7]);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = fmaf(acc_slot[i], sc0, acc[i]);
    };
    auto run_slot1 = [&]() {
      const uint32_t h_off = (kKTiles + k_worker) * 8 + row_pair_idx;
      const __half2 x_08 = smem_h2[h_off];
      const __half2 x_19 = smem_h2[h_off + 1];
      float acc_slot[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      marlin_fp4_word_mac_f16(wv1.x, decode_marlin_scale_f32(sv1.x & 0xFFu), decode_marlin_scale_f32((sv1.x >> 16) & 0xFFu), x_08, x_19, acc_slot[0], acc_slot[1]);
      marlin_fp4_word_mac_f16(wv1.y, decode_marlin_scale_f32((sv1.x >> 8) & 0xFFu), decode_marlin_scale_f32(sv1.x >> 24), x_08, x_19, acc_slot[2], acc_slot[3]);
      marlin_fp4_word_mac_f16(wv1.z, decode_marlin_scale_f32(sv1.y & 0xFFu), decode_marlin_scale_f32((sv1.y >> 16) & 0xFFu), x_08, x_19, acc_slot[4], acc_slot[5]);
      marlin_fp4_word_mac_f16(wv1.w, decode_marlin_scale_f32((sv1.y >> 8) & 0xFFu), decode_marlin_scale_f32(sv1.y >> 24), x_08, x_19, acc_slot[6], acc_slot[7]);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = fmaf(acc_slot[i], sc1, acc[i]);
    };
    if constexpr (kEnableVT) {
      if (e0 >= 0) run_slot0();
      if (e1 >= 0) run_slot1();
    } else {
      run_slot0();
      run_slot1();
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 1);
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 2);
  }

  __shared__ float smem_out[kNumKW][kOutCols];
  if ((local_th & 3) == 0) {
    const uint32_t col_base = local_col * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      smem_out[k_worker][col_base + i] = acc[i];
    }
  }
  __syncthreads();

  if (tid < kOutCols) {
    float sum = 0.0f;
#pragma unroll
    for (uint32_t kw = 0; kw < kNumKW; ++kw) {
      sum += smem_out[kw][tid];
    }
    if constexpr (kSlotsPerSplit == 1) {
      sum *= sc0;
    }

    const uint32_t lc = tid >> 3;
    const uint32_t sub = tid & 7;
    const uint32_t w_idx = sub >> 1;
    const uint32_t half_off = (sub & 1) << 3;
    const uint32_t tc_c = sub_idx * 2 + lc;
    const uint32_t col = n_tile * 64 + w_idx * 16 + half_off + tc_c;

    params.partials[static_cast<int64_t>(split_global) * params.N + col] = sum;
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Stage 2: L2-resident epilogue reduction + optional fused shared_gate, FULL PDL.
// Grid: dim3(N >> 6, M) = (40, M), Block: 64 threads (2 warps/CTA, 64 cols/CTA).
template <int kExpSplits, bool kFuseSharedGate, bool kUsePDL>
__global__ __launch_bounds__(64) void moe_w4a16_w2_epilogue_kernel(
    const MoeW4A16W2SplitKParams __grid_constant__ params) {
  using namespace device;
  const uint32_t tid = threadIdx.x;
  const uint32_t col = blockIdx.x * 64 + tid;
  const uint32_t m = blockIdx.y;

  // PDL SAFETY: PDLWaitPrimary MUST precede plain loads of partials (and x/shared_out).
  // Static weight shared_gate_w uses __ldg so ptxas may overlap it with ACQBULK.
  PDLWaitPrimary<kUsePDL>();

  const float* p_base =
      params.partials + static_cast<int64_t>(m) * kExpSplits * params.N + col;
  float total = 0.0f;
#pragma unroll
  for (uint32_t s = 0; s < kExpSplits; ++s) {
    total += p_base[static_cast<int64_t>(s) * params.N];
  }

  if constexpr (kFuseSharedGate) {
    float sg_dot = 0.0f;
    const __nv_bfloat16* xm = params.x + static_cast<int64_t>(m) * params.N;
    for (uint32_t off = tid * 8; off < params.N; off += 64 * 8) {
      const uint4 xv = *reinterpret_cast<const uint4*>(xm + off);
      const uint4 wv = __ldg(reinterpret_cast<const uint4*>(params.shared_gate_w + off));
      const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
      const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 xf = __bfloat1622float2(x2[i]);
        float2 wf = __bfloat1622float2(w2[i]);
        sg_dot = fmaf(xf.x, wf.x, sg_dot);
        sg_dot = fmaf(xf.y, wf.y, sg_dot);
      }
    }
    float w_sg = warp::reduce_sum(sg_dot);
    __shared__ float smem_sg[2];
    if ((tid & 31) == 0) smem_sg[tid >> 5] = w_sg;
    __syncthreads();
    const float g_logit = smem_sg[0] + smem_sg[1];
    const float gate = 1.0f / (1.0f + __expf(-g_logit));
    const float sh = __bfloat162float(params.shared_out[static_cast<int64_t>(m) * params.N + col]);
    total = fmaf(gate, sh, total);
  }

  params.out[static_cast<int64_t>(m) * params.N + col] = __float2bfloat16(total);
  PDLTriggerSecondary<kUsePDL>();
}


struct MoeW4A16W13WithTopkParams {
  const __nv_bfloat16* __restrict__ x;          // [M, K]
  const int32_t* __restrict__ w13;              // [E, K/16, N13*2]
  const uint8_t* __restrict__ w13_scale;        // [E, K/16, N13]
  const __nv_bfloat16* __restrict__ w13_gscale; // [E]
  const float* __restrict__ logits_buf;         // [M, 512]
  int32_t* __restrict__ topk_ids;               // [M, 10] OUTPUT
  float* __restrict__ topk_weights;             // [M, 10] OUTPUT
  __nv_bfloat16* __restrict__ inter_out;        // [M, 10, N_half] OUTPUT
  uint32_t M;
  uint32_t K;
  uint32_t N_half;
  uint32_t topk;
  int32_t renormalize;
};

struct MoeW4A16W13WithTopkVtParams {
  const __nv_bfloat16* __restrict__ x;          // [M, K]
  const int32_t* __restrict__ w13;              // [E, K/16, N13*2]
  const uint8_t* __restrict__ w13_scale;        // [E, K/16, N13]
  const __nv_bfloat16* __restrict__ w13_gscale; // [E]
  const float* __restrict__ logits_buf;         // [M, 512]
  int32_t* __restrict__ topk_ids;               // [M, 10] OUTPUT
  float* __restrict__ topk_weights;             // [M, 10] OUTPUT
  __nv_bfloat16* __restrict__ inter_out;        // [M, 10, N_half] OUTPUT
  const int32_t* __restrict__ vt_lens;          // optional [bs] device int32 lengths (nullptr when VT off)
  uint32_t vt_rows_per_req;                     // M / bs when vt_lens != nullptr, else 0
  uint32_t M;
  uint32_t K;
  uint32_t N_half;
  uint32_t topk;
  int32_t renormalize;
};

template <bool kEnableVT>
using MoeW4A16W13WithTopkParamsT =
    std::conditional_t<kEnableVT, MoeW4A16W13WithTopkVtParams, MoeW4A16W13WithTopkParams>;

// Fused 1-warp TopK-10 + W13+SiLU kernel (eliminates all 48 router_topk10 launches!).
// Parallel prologue before the single existing __syncthreads():
//   - Warp 0 (tid < 32): bit-exact 1-warp 0-barrier TopK-10 on logits_buf[m, 0..511].
//     Writes smem_eid = top_i[slot]; CTA (subtile_global==0 && slot==0) writes topk_ids & topk_weights.
//   - Warps 1..N-1 (tid >= 32): simultaneously load & convert params.x[m] into smem_x2.
template <int kK, int kTileDiv, int kThreads, bool kUsePDL, bool kEnableVT = false>
__global__ __launch_bounds__(kThreads) void moe_w4a16_w13_silu_with_topk_v3_kernel(
    const MoeW4A16W13WithTopkParamsT<kEnableVT> __grid_constant__ params) {
  using namespace device;
  static_assert(kTileDiv == 4 || kTileDiv == 8);
  static_assert(kThreads >= 64);
  constexpr uint32_t kLocalThCount = (kTileDiv == 8) ? 4 : 8;
  constexpr uint32_t kNumKW = kThreads / kLocalThCount;
  constexpr uint32_t kOutCols = (kTileDiv == 8) ? 8 : 16;
  constexpr uint32_t kKTiles = kK >> 4;  // 160
  static_assert(kKTiles % kNumKW == 0);
  constexpr uint32_t kKIters = kKTiles / kNumKW;

  const uint32_t subtile_global = blockIdx.x;
  const uint32_t pair_idx = blockIdx.y;
  const uint32_t m = pair_idx / 10u;
  const uint32_t slot = pair_idx - m * 10u;

  const uint32_t n_tile = subtile_global / kTileDiv;
  const uint32_t sub_idx = subtile_global - n_tile * kTileDiv;

  const uint32_t tid = threadIdx.x;
  const uint32_t k_worker = tid / kLocalThCount;
  const uint32_t local_th = tid - k_worker * kLocalThCount;
  const uint32_t th_id = sub_idx * kLocalThCount + local_th;
  const uint32_t tc_col = th_id >> 2;
  const uint32_t local_col = local_th >> 2;
  const uint32_t row_pair_idx = (th_id & 3) * 2;

  // PDL SAFETY: ACQBULK strictly ABOVE plain loads of logits_buf and x!
  PDLWaitPrimary<kUsePDL>();

  if constexpr (kEnableVT) {
    if (params.vt_lens != nullptr) {
      const uint32_t req = m / params.vt_rows_per_req;
      const uint32_t pos = m - req * params.vt_rows_per_req;
      if (static_cast<int32_t>(pos) > params.vt_lens[req]) {
        if (subtile_global == 0 && slot == 0 && tid < 10) {
          params.topk_ids[static_cast<int64_t>(m) * 10 + tid] = -1;
          params.topk_weights[static_cast<int64_t>(m) * 10 + tid] = 0.0f;
        }
        if (tid < kOutCols) {
          const uint32_t lc = tid >> 3;
          const uint32_t sub = tid & 7;
          const uint32_t w_idx = sub >> 1;
          const uint32_t half_off = (sub & 1) << 3;
          const uint32_t tc_c = (kTileDiv == 8) ? sub_idx : (sub_idx * 2 + lc);
          const uint32_t col = n_tile * 64 + w_idx * 16 + half_off + tc_c;
          params.inter_out[static_cast<int64_t>(pair_idx) * params.N_half + col] = __float2bfloat16(0.0f);
        }
        PDLTriggerSecondary<kUsePDL>();
        return;
      }
    }
  }

  __shared__ __half2 smem_x2[kK / 2];  // 5 KB
  __shared__ int32_t smem_eid;

  if (tid < 32) {
    // Warp 0: exact 1-warp 0-barrier TopK-10 on logits_buf[m, 0..511] (plain loads below ACQBULK).
    const uint32_t lane = tid;
    const uint4* lrow_u4 =
        reinterpret_cast<const uint4*>(params.logits_buf + static_cast<int64_t>(m) * 512);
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
        for (int c = 0; c < 16; ++c) {
          es += __expf(v[c] - row_max);
        }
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

      if (k == slot && lane == 0) {
        smem_eid = bi;
      }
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
        if (base_idx + ((c >> 2) * 128) + (c & 3) == bi) {
          v[c] = -1e38f;
        }
      }
    }

    if (is_writer && lane < 10) {
      const float w_out =
          params.renormalize ? (my_top_v / top_sum) : (my_top_v * inv_sum_all);
      params.topk_weights[static_cast<int64_t>(m) * 10 + lane] = w_out;
      params.topk_ids[static_cast<int64_t>(m) * 10 + lane] = my_top_i;
    }
  } else {
    // Warps 1..N-1: simultaneously load & convert params.x[m] -> smem_x2 (plain loads below ACQBULK).
    const uint32_t tid_x = tid - 32;
    constexpr uint32_t kXThreads = kThreads - 32;
    for (uint32_t kt = tid_x; kt < kKTiles; kt += kXThreads) {
      const __nv_bfloat16* x_kt = params.x + static_cast<int64_t>(m) * kK + kt * 16;
      const uint4 xv0 = *reinterpret_cast<const uint4*>(x_kt);
      const uint4 xv1 = *reinterpret_cast<const uint4*>(x_kt + 8);
      const __nv_bfloat162* lo2 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
      const __nv_bfloat162* hi2 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
      __half2* dst = smem_x2 + kt * 8;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 fl = __bfloat1622float2(lo2[i]);
        float2 fh = __bfloat1622float2(hi2[i]);
        dst[i * 2 + 0] = __floats2half2_rn(fl.x, fh.x);
        dst[i * 2 + 1] = __floats2half2_rn(fl.y, fh.y);
      }
    }
  }
  __syncthreads();

  const int32_t e = smem_eid;
  const float gscale = decode_marlin_gscale(params.w13_gscale, e);

  const uint32_t n_tiles_half = params.N_half >> 6;
  const uint32_t n_tiles_full = n_tiles_half << 1;
  const uint32_t N13 = params.N_half << 1;
  const uint32_t k_tile_u4_stride = n_tiles_full * 32;

  const uint4* __restrict__ w_exp =
      reinterpret_cast<const uint4*>(params.w13) +
      static_cast<int64_t>(e) * kKTiles * k_tile_u4_stride;
  const uint8_t* __restrict__ s_exp =
      params.w13_scale + static_cast<int64_t>(e) * kKTiles * N13;

  const uint32_t gate_tile_u4 = n_tile * 32 + th_id;
  const uint32_t up_tile_u4 = (n_tile + n_tiles_half) * 32 + th_id;
  const uint32_t gate_s_off = n_tile * 64 + tc_col * 8;
  const uint32_t up_s_off = (n_tile + n_tiles_half) * 64 + tc_col * 8;

  const int64_t w_step = static_cast<int64_t>(kNumKW) * k_tile_u4_stride;
  const int64_t s_step = static_cast<int64_t>(kNumKW) * N13;

  const uint4* wg_ptr = w_exp + static_cast<int64_t>(k_worker) * k_tile_u4_stride + gate_tile_u4;
  const uint4* wu_ptr = w_exp + static_cast<int64_t>(k_worker) * k_tile_u4_stride + up_tile_u4;
  const uint8_t* sg_ptr = s_exp + static_cast<int64_t>(k_worker) * N13 + gate_s_off;
  const uint8_t* su_ptr = s_exp + static_cast<int64_t>(k_worker) * N13 + up_s_off;

  uint4 wg = sm120_ld_stream_u4(wg_ptr);
  uint2 sg = sm120_ld_stream_u2(sg_ptr);
  uint4 wu = sm120_ld_stream_u4(wu_ptr);
  uint2 su = sm120_ld_stream_u2(su_ptr);

  float ag[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float au[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  unroll_steps<kKIters>([&](auto it_c) {
    constexpr uint32_t it = decltype(it_c)::value;
    const uint32_t kt = k_worker + it * kNumKW;
    const __half2 x_08 = smem_x2[kt * 8 + row_pair_idx];
    const __half2 x_19 = smem_x2[kt * 8 + row_pair_idx + 1];

    uint4 wg_next, wu_next;
    uint2 sg_next, su_next;
    if constexpr (it + 1 < kKIters) {
      wg_ptr += w_step;
      wu_ptr += w_step;
      sg_ptr += s_step;
      su_ptr += s_step;
      wg_next = sm120_ld_stream_u4(wg_ptr);
      sg_next = sm120_ld_stream_u2(sg_ptr);
      wu_next = sm120_ld_stream_u4(wu_ptr);
      su_next = sm120_ld_stream_u2(su_ptr);
    }

    marlin_fp4_word_mac_f16(wg.x, decode_marlin_scale_f32(sg.x & 0xFFu), decode_marlin_scale_f32((sg.x >> 16) & 0xFFu), x_08, x_19, ag[0], ag[1]);
    marlin_fp4_word_mac_f16(wg.y, decode_marlin_scale_f32((sg.x >> 8) & 0xFFu), decode_marlin_scale_f32(sg.x >> 24), x_08, x_19, ag[2], ag[3]);
    marlin_fp4_word_mac_f16(wg.z, decode_marlin_scale_f32(sg.y & 0xFFu), decode_marlin_scale_f32((sg.y >> 16) & 0xFFu), x_08, x_19, ag[4], ag[5]);
    marlin_fp4_word_mac_f16(wg.w, decode_marlin_scale_f32((sg.y >> 8) & 0xFFu), decode_marlin_scale_f32(sg.y >> 24), x_08, x_19, ag[6], ag[7]);

    marlin_fp4_word_mac_f16(wu.x, decode_marlin_scale_f32(su.x & 0xFFu), decode_marlin_scale_f32((su.x >> 16) & 0xFFu), x_08, x_19, au[0], au[1]);
    marlin_fp4_word_mac_f16(wu.y, decode_marlin_scale_f32((su.x >> 8) & 0xFFu), decode_marlin_scale_f32(su.x >> 24), x_08, x_19, au[2], au[3]);
    marlin_fp4_word_mac_f16(wu.z, decode_marlin_scale_f32(su.y & 0xFFu), decode_marlin_scale_f32((su.y >> 16) & 0xFFu), x_08, x_19, au[4], au[5]);
    marlin_fp4_word_mac_f16(wu.w, decode_marlin_scale_f32((su.y >> 8) & 0xFFu), decode_marlin_scale_f32(su.y >> 24), x_08, x_19, au[6], au[7]);

    if constexpr (it + 1 < kKIters) {
      wg = wg_next;
      sg = sg_next;
      wu = wu_next;
      su = su_next;
    }
  });

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    ag[i] += __shfl_xor_sync(0xffffffffu, ag[i], 1);
    ag[i] += __shfl_xor_sync(0xffffffffu, ag[i], 2);
    au[i] += __shfl_xor_sync(0xffffffffu, au[i], 1);
    au[i] += __shfl_xor_sync(0xffffffffu, au[i], 2);
  }

  __shared__ float smem_g[kNumKW][kOutCols];
  __shared__ float smem_u[kNumKW][kOutCols];
  if ((local_th & 3) == 0) {
    const uint32_t col_base = local_col * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      smem_g[k_worker][col_base + i] = ag[i];
      smem_u[k_worker][col_base + i] = au[i];
    }
  }
  __syncthreads();

  if (tid < kOutCols) {
    float g_sum = 0.0f;
    float u_sum = 0.0f;
#pragma unroll
    for (uint32_t kw = 0; kw < kNumKW; ++kw) {
      g_sum += smem_g[kw][tid];
      u_sum += smem_u[kw][tid];
    }
    g_sum *= gscale;
    u_sum *= gscale;
    const float out_val = (g_sum / (1.0f + __expf(-g_sum))) * u_sum;

    const uint32_t lc = tid >> 3;
    const uint32_t sub = tid & 7;
    const uint32_t w_idx = sub >> 1;
    const uint32_t half_off = (sub & 1) << 3;
    const uint32_t tc_c = (kTileDiv == 8) ? sub_idx : (sub_idx * 2 + lc);
    const uint32_t col = n_tile * 64 + w_idx * 16 + half_off + tc_c;

    params.inter_out[static_cast<int64_t>(pair_idx) * params.N_half + col] =
        __float2bfloat16(out_val);
  }

  PDLTriggerSecondary<kUsePDL>();
}


// ============================================================================
// V9 ZERO-SMEM W13+SiLU kernel (modes 6, 7):
// Eliminates 5KB smem_x2 allocation, 160-tile BF16->FP16 conversion loop, and
// pre-loop __syncthreads()! Each thread loads only its own 2x bfloat162 (8B)
// per kt straight from L1/L2 (x is only 5KB total -> 100% L1 resident!).
// ============================================================================
template <int kK, int kTileDiv, int kThreads, bool kUsePDL, int kPipeDepth = 1, bool kStream = true, bool kEnableVT = false>
__global__ __launch_bounds__(kThreads) void moe_w4a16_w13_nosmem_v9_kernel(
    const MoeW4A16W13Params __grid_constant__ params) {
  using namespace device;
  static_assert(kTileDiv == 4 || kTileDiv == 8);
  static_assert(kPipeDepth == 1 || kPipeDepth == 2);
  constexpr uint32_t kLocalThCount = (kTileDiv == 8) ? 4 : 8;
  constexpr uint32_t kNumKW = kThreads / kLocalThCount;
  constexpr uint32_t kOutCols = (kTileDiv == 8) ? 8 : 16;
  constexpr uint32_t kKTiles = kK >> 4;  // 160
  constexpr uint32_t kKIters = kKTiles / kNumKW;

  const uint32_t subtile_global = blockIdx.x;
  const uint32_t pair_idx = blockIdx.y;
  const uint32_t m = pair_idx / params.topk;

  const uint32_t n_tile = subtile_global / kTileDiv;
  const uint32_t sub_idx = subtile_global - n_tile * kTileDiv;

  const uint32_t tid = threadIdx.x;
  const uint32_t k_worker = tid / kLocalThCount;
  const uint32_t local_th = tid - k_worker * kLocalThCount;
  const uint32_t th_id = sub_idx * kLocalThCount + local_th;
  const uint32_t tc_col = th_id >> 2;
  const uint32_t local_col = local_th >> 2;
  const uint32_t rp = th_id & 3;  // 0..3 -> element pairs (2*rp, 2*rp+1) and (8+2*rp, 9+2*rp)

  PDLWaitPrimary<kUsePDL>();

  const int32_t e = params.topk_ids[pair_idx];
  if constexpr (kEnableVT) {
    if (e < 0) {
      if (tid < kOutCols) {
        const uint32_t lc = tid >> 3;
        const uint32_t sub = tid & 7;
        const uint32_t w_idx = sub >> 1;
        const uint32_t half_off = (sub & 1) << 3;
        const uint32_t tc_c = (kTileDiv == 8) ? sub_idx : (sub_idx * 2 + lc);
        const uint32_t col = n_tile * 64 + w_idx * 16 + half_off + tc_c;
        params.inter_out[static_cast<int64_t>(pair_idx) * params.N_half + col] = __float2bfloat16(0.0f);
      }
      PDLTriggerSecondary<kUsePDL>();
      return;
    }
  }
  const float gscale = decode_marlin_gscale(params.w13_gscale, e);

  const uint32_t n_tiles_half = params.N_half >> 6;
  const uint32_t n_tiles_full = n_tiles_half << 1;
  const uint32_t N13 = params.N_half << 1;
  const uint32_t k_tile_u4_stride = n_tiles_full * 32;

  const uint4* __restrict__ w_exp =
      reinterpret_cast<const uint4*>(params.w13) +
      static_cast<int64_t>(e) * kKTiles * k_tile_u4_stride;
  const uint8_t* __restrict__ s_exp =
      params.w13_scale + static_cast<int64_t>(e) * kKTiles * N13;

  const uint32_t gate_tile_u4 = n_tile * 32 + th_id;
  const uint32_t up_tile_u4 = (n_tile + n_tiles_half) * 32 + th_id;
  const uint32_t gate_s_off = n_tile * 64 + tc_col * 8;
  const uint32_t up_s_off = (n_tile + n_tiles_half) * 64 + tc_col * 8;

  const int64_t w_step = static_cast<int64_t>(kNumKW) * k_tile_u4_stride;
  const int64_t s_step = static_cast<int64_t>(kNumKW) * N13;

  const uint4* wg_ptr = w_exp + static_cast<int64_t>(k_worker) * k_tile_u4_stride + gate_tile_u4;
  const uint4* wu_ptr = w_exp + static_cast<int64_t>(k_worker) * k_tile_u4_stride + up_tile_u4;
  const uint8_t* sg_ptr = s_exp + static_cast<int64_t>(k_worker) * N13 + gate_s_off;
  const uint8_t* su_ptr = s_exp + static_cast<int64_t>(k_worker) * N13 + up_s_off;

  uint4 wg = sm120_ld_moe_u4<kStream>(wg_ptr);
  uint2 sg = sm120_ld_moe_u2<kStream>(sg_ptr);
  uint4 wu = sm120_ld_moe_u4<kStream>(wu_ptr);
  uint2 su = sm120_ld_moe_u2<kStream>(su_ptr);

  uint4 wg1, wu1;
  uint2 sg1, su1;
  if constexpr (kPipeDepth == 2) {
    wg_ptr += w_step; wu_ptr += w_step; sg_ptr += s_step; su_ptr += s_step;
    wg1 = sm120_ld_moe_u4<kStream>(wg_ptr);
    sg1 = sm120_ld_moe_u2<kStream>(sg_ptr);
    wu1 = sm120_ld_moe_u4<kStream>(wu_ptr);
    su1 = sm120_ld_moe_u2<kStream>(su_ptr);
  }

  const __nv_bfloat16* __restrict__ xm = params.x + static_cast<int64_t>(m) * kK;
  float ag[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float au[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  unroll_steps<kKIters>([&](auto it_c) {
    constexpr uint32_t it = decltype(it_c)::value;
    const uint32_t kt = k_worker + it * kNumKW;
    const __nv_bfloat16* x_base = xm + kt * 16 + rp * 2;
    const __nv_bfloat162 xlo = *reinterpret_cast<const __nv_bfloat162*>(x_base);
    const __nv_bfloat162 xhi = *reinterpret_cast<const __nv_bfloat162*>(x_base + 8);
    const float2 fl = __bfloat1622float2(xlo);
    const float2 fh = __bfloat1622float2(xhi);
    const __half2 x_08 = __floats2half2_rn(fl.x, fh.x);
    const __half2 x_19 = __floats2half2_rn(fl.y, fh.y);

    uint4 wg_next, wu_next;
    uint2 sg_next, su_next;
    if constexpr (it + kPipeDepth < kKIters) {
      wg_ptr += w_step; wu_ptr += w_step; sg_ptr += s_step; su_ptr += s_step;
      wg_next = sm120_ld_moe_u4<kStream>(wg_ptr);
      sg_next = sm120_ld_moe_u2<kStream>(sg_ptr);
      wu_next = sm120_ld_moe_u4<kStream>(wu_ptr);
      su_next = sm120_ld_moe_u2<kStream>(su_ptr);
    }

    marlin_fp4_word_mac_f16(wg.x, decode_marlin_scale_f32(sg.x & 0xFFu), decode_marlin_scale_f32((sg.x >> 16) & 0xFFu), x_08, x_19, ag[0], ag[1]);
    marlin_fp4_word_mac_f16(wg.y, decode_marlin_scale_f32((sg.x >> 8) & 0xFFu), decode_marlin_scale_f32(sg.x >> 24), x_08, x_19, ag[2], ag[3]);
    marlin_fp4_word_mac_f16(wg.z, decode_marlin_scale_f32(sg.y & 0xFFu), decode_marlin_scale_f32((sg.y >> 16) & 0xFFu), x_08, x_19, ag[4], ag[5]);
    marlin_fp4_word_mac_f16(wg.w, decode_marlin_scale_f32((sg.y >> 8) & 0xFFu), decode_marlin_scale_f32(sg.y >> 24), x_08, x_19, ag[6], ag[7]);

    marlin_fp4_word_mac_f16(wu.x, decode_marlin_scale_f32(su.x & 0xFFu), decode_marlin_scale_f32((su.x >> 16) & 0xFFu), x_08, x_19, au[0], au[1]);
    marlin_fp4_word_mac_f16(wu.y, decode_marlin_scale_f32((su.x >> 8) & 0xFFu), decode_marlin_scale_f32(su.x >> 24), x_08, x_19, au[2], au[3]);
    marlin_fp4_word_mac_f16(wu.z, decode_marlin_scale_f32(su.y & 0xFFu), decode_marlin_scale_f32((su.y >> 16) & 0xFFu), x_08, x_19, au[4], au[5]);
    marlin_fp4_word_mac_f16(wu.w, decode_marlin_scale_f32((su.y >> 8) & 0xFFu), decode_marlin_scale_f32(su.y >> 24), x_08, x_19, au[6], au[7]);

    if constexpr (kPipeDepth == 1) {
      if constexpr (it + 1 < kKIters) { wg = wg_next; sg = sg_next; wu = wu_next; su = su_next; }
    } else {
      if constexpr (it + 1 < kKIters) { wg = wg1; sg = sg1; wu = wu1; su = su1; }
      if constexpr (it + 2 < kKIters) { wg1 = wg_next; sg1 = sg_next; wu1 = wu_next; su1 = su_next; }
    }
  });

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    ag[i] += __shfl_xor_sync(0xffffffffu, ag[i], 1);
    ag[i] += __shfl_xor_sync(0xffffffffu, ag[i], 2);
    au[i] += __shfl_xor_sync(0xffffffffu, au[i], 1);
    au[i] += __shfl_xor_sync(0xffffffffu, au[i], 2);
  }

  __shared__ float smem_g[kNumKW][kOutCols];
  __shared__ float smem_u[kNumKW][kOutCols];
  if ((local_th & 3) == 0) {
    const uint32_t col_base = local_col * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      smem_g[k_worker][col_base + i] = ag[i];
      smem_u[k_worker][col_base + i] = au[i];
    }
  }
  __syncthreads();

  if (tid < kOutCols) {
    float g_sum = 0.0f;
    float u_sum = 0.0f;
#pragma unroll
    for (uint32_t kw = 0; kw < kNumKW; ++kw) {
      g_sum += smem_g[kw][tid];
      u_sum += smem_u[kw][tid];
    }
    g_sum *= gscale;
    u_sum *= gscale;
    const float out_val = (g_sum / (1.0f + __expf(-g_sum))) * u_sum;

    const uint32_t lc = tid >> 3;
    const uint32_t sub = tid & 7;
    const uint32_t w_idx = sub >> 1;
    const uint32_t half_off = (sub & 1) << 3;
    const uint32_t tc_c = (kTileDiv == 8) ? sub_idx : (sub_idx * 2 + lc);
    const uint32_t col = n_tile * 64 + w_idx * 16 + half_off + tc_c;
    params.inter_out[static_cast<int64_t>(pair_idx) * params.N_half + col] = __float2bfloat16(out_val);
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// S1: V9 ZERO-SMEM W13+SiLU WITH INLINE TOPK-10 PROLOGUE (modes 6, 7, 22):
// Eliminates router's ~2.7 us last-CTA topk barrier! Router runs GEMV-only
// (~2.5 us) and triggers PDL; each W13 CTA runs 0-barrier 1-warp TopK-10 on
// L2-hot logits_buf[m, 0..511] (avg 5.5 passes), broadcasts smem_eid, then
// executes the exact zero-SMEM v9 streaming W13+SiLU body.
// ============================================================================
template <int kK, int kTileDiv, int kThreads, bool kUsePDL, int kPipeDepth = 1, bool kStream = true, int kTriggerKt = -1, bool kEnableVT = false>
__global__ __launch_bounds__(kThreads) void moe_w4a16_w13_nosmem_v9_with_topk_kernel(
    const MoeW4A16W13WithTopkParamsT<kEnableVT> __grid_constant__ params) {
  using namespace device;
  static_assert(kTileDiv == 4 || kTileDiv == 8);
  static_assert(kPipeDepth == 1 || kPipeDepth == 2);
  constexpr uint32_t kLocalThCount = (kTileDiv == 8) ? 4 : 8;
  constexpr uint32_t kNumKW = kThreads / kLocalThCount;
  constexpr uint32_t kOutCols = (kTileDiv == 8) ? 8 : 16;
  constexpr uint32_t kKTiles = kK >> 4;  // 160
  constexpr uint32_t kKIters = kKTiles / kNumKW;

  const uint32_t subtile_global = blockIdx.x;
  const uint32_t pair_idx = blockIdx.y;
  const uint32_t m = pair_idx / 10u;
  const uint32_t slot = pair_idx - m * 10u;

  const uint32_t n_tile = subtile_global / kTileDiv;
  const uint32_t sub_idx = subtile_global - n_tile * kTileDiv;

  const uint32_t tid = threadIdx.x;
  const uint32_t k_worker = tid / kLocalThCount;
  const uint32_t local_th = tid - k_worker * kLocalThCount;
  const uint32_t th_id = sub_idx * kLocalThCount + local_th;
  const uint32_t tc_col = th_id >> 2;
  const uint32_t local_col = local_th >> 2;
  const uint32_t rp = th_id & 3;

  PDLWaitPrimary<kUsePDL>();

  if constexpr (kEnableVT) {
    if (params.vt_lens != nullptr) {
      const uint32_t req = m / params.vt_rows_per_req;
      const uint32_t pos = m - req * params.vt_rows_per_req;
      if (static_cast<int32_t>(pos) > params.vt_lens[req]) {
        if (subtile_global == 0 && slot == 0 && tid < 10) {
          params.topk_ids[static_cast<int64_t>(m) * 10 + tid] = -1;
          params.topk_weights[static_cast<int64_t>(m) * 10 + tid] = 0.0f;
        }
        if (tid < kOutCols) {
          const uint32_t lc = tid >> 3;
          const uint32_t sub = tid & 7;
          const uint32_t w_idx = sub >> 1;
          const uint32_t half_off = (sub & 1) << 3;
          const uint32_t tc_c = (kTileDiv == 8) ? sub_idx : (sub_idx * 2 + lc);
          const uint32_t col = n_tile * 64 + w_idx * 16 + half_off + tc_c;
          params.inter_out[static_cast<int64_t>(pair_idx) * params.N_half + col] = __float2bfloat16(0.0f);
        }
        PDLTriggerSecondary<kUsePDL>();
        return;
      }
    }
  }

  __shared__ int32_t smem_eid;
  if (tid < 32) {
    const uint32_t lane = tid;
    const uint4* lrow_u4 =
        reinterpret_cast<const uint4*>(params.logits_buf + static_cast<int64_t>(m) * 512);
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
        for (int c = 0; c < 16; ++c) {
          es += __expf(v[c] - row_max);
        }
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
      if (k == slot && lane == 0) {
        smem_eid = bi;
      }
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
        if (base_idx + ((c >> 2) * 128) + (c & 3) == bi) {
          v[c] = -1e38f;
        }
      }
    }

    if (is_writer && lane < 10) {
      const float w_out =
          params.renormalize ? (my_top_v / top_sum) : (my_top_v * inv_sum_all);
      params.topk_weights[static_cast<int64_t>(m) * 10 + lane] = w_out;
      params.topk_ids[static_cast<int64_t>(m) * 10 + lane] = my_top_i;
    }
  }
  __syncthreads();

  const int32_t e = smem_eid;
  const float gscale = decode_marlin_gscale(params.w13_gscale, e);

  const uint32_t n_tiles_half = params.N_half >> 6;
  const uint32_t n_tiles_full = n_tiles_half << 1;
  const uint32_t N13 = params.N_half << 1;
  const uint32_t k_tile_u4_stride = n_tiles_full * 32;

  const uint4* __restrict__ w_exp =
      reinterpret_cast<const uint4*>(params.w13) +
      static_cast<int64_t>(e) * kKTiles * k_tile_u4_stride;
  const uint8_t* __restrict__ s_exp =
      params.w13_scale + static_cast<int64_t>(e) * kKTiles * N13;

  const uint32_t gate_tile_u4 = n_tile * 32 + th_id;
  const uint32_t up_tile_u4 = (n_tile + n_tiles_half) * 32 + th_id;
  const uint32_t gate_s_off = n_tile * 64 + tc_col * 8;
  const uint32_t up_s_off = (n_tile + n_tiles_half) * 64 + tc_col * 8;

  const int64_t w_step = static_cast<int64_t>(kNumKW) * k_tile_u4_stride;
  const int64_t s_step = static_cast<int64_t>(kNumKW) * N13;

  const uint4* wg_ptr = w_exp + static_cast<int64_t>(k_worker) * k_tile_u4_stride + gate_tile_u4;
  const uint4* wu_ptr = w_exp + static_cast<int64_t>(k_worker) * k_tile_u4_stride + up_tile_u4;
  const uint8_t* sg_ptr = s_exp + static_cast<int64_t>(k_worker) * N13 + gate_s_off;
  const uint8_t* su_ptr = s_exp + static_cast<int64_t>(k_worker) * N13 + up_s_off;

  uint4 wg = sm120_ld_moe_u4<kStream>(wg_ptr);
  uint2 sg = sm120_ld_moe_u2<kStream>(sg_ptr);
  uint4 wu = sm120_ld_moe_u4<kStream>(wu_ptr);
  uint2 su = sm120_ld_moe_u2<kStream>(su_ptr);

  uint4 wg1, wu1;
  uint2 sg1, su1;
  if constexpr (kPipeDepth == 2) {
    wg_ptr += w_step; wu_ptr += w_step; sg_ptr += s_step; su_ptr += s_step;
    wg1 = sm120_ld_moe_u4<kStream>(wg_ptr);
    sg1 = sm120_ld_moe_u2<kStream>(sg_ptr);
    wu1 = sm120_ld_moe_u4<kStream>(wu_ptr);
    su1 = sm120_ld_moe_u2<kStream>(su_ptr);
  }

  const __nv_bfloat16* __restrict__ xm = params.x + static_cast<int64_t>(m) * kK;
  float ag[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float au[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  unroll_steps<kKIters>([&](auto it_c) {
    constexpr uint32_t it = decltype(it_c)::value;
    if constexpr (kTriggerKt >= 0 && it == static_cast<uint32_t>(kTriggerKt)) {
      PDLTriggerSecondary<kUsePDL>();
    }
    const uint32_t kt = k_worker + it * kNumKW;
    const __nv_bfloat16* x_base = xm + kt * 16 + rp * 2;
    const __nv_bfloat162 xlo = *reinterpret_cast<const __nv_bfloat162*>(x_base);
    const __nv_bfloat162 xhi = *reinterpret_cast<const __nv_bfloat162*>(x_base + 8);
    const float2 fl = __bfloat1622float2(xlo);
    const float2 fh = __bfloat1622float2(xhi);
    const __half2 x_08 = __floats2half2_rn(fl.x, fh.x);
    const __half2 x_19 = __floats2half2_rn(fl.y, fh.y);

    uint4 wg_next, wu_next;
    uint2 sg_next, su_next;
    if constexpr (it + kPipeDepth < kKIters) {
      wg_ptr += w_step; wu_ptr += w_step; sg_ptr += s_step; su_ptr += s_step;
      wg_next = sm120_ld_moe_u4<kStream>(wg_ptr);
      sg_next = sm120_ld_moe_u2<kStream>(sg_ptr);
      wu_next = sm120_ld_moe_u4<kStream>(wu_ptr);
      su_next = sm120_ld_moe_u2<kStream>(su_ptr);
    }

    marlin_fp4_word_mac_f16(wg.x, decode_marlin_scale_f32(sg.x & 0xFFu), decode_marlin_scale_f32((sg.x >> 16) & 0xFFu), x_08, x_19, ag[0], ag[1]);
    marlin_fp4_word_mac_f16(wg.y, decode_marlin_scale_f32((sg.x >> 8) & 0xFFu), decode_marlin_scale_f32(sg.x >> 24), x_08, x_19, ag[2], ag[3]);
    marlin_fp4_word_mac_f16(wg.z, decode_marlin_scale_f32(sg.y & 0xFFu), decode_marlin_scale_f32((sg.y >> 16) & 0xFFu), x_08, x_19, ag[4], ag[5]);
    marlin_fp4_word_mac_f16(wg.w, decode_marlin_scale_f32((sg.y >> 8) & 0xFFu), decode_marlin_scale_f32(sg.y >> 24), x_08, x_19, ag[6], ag[7]);

    marlin_fp4_word_mac_f16(wu.x, decode_marlin_scale_f32(su.x & 0xFFu), decode_marlin_scale_f32((su.x >> 16) & 0xFFu), x_08, x_19, au[0], au[1]);
    marlin_fp4_word_mac_f16(wu.y, decode_marlin_scale_f32((su.x >> 8) & 0xFFu), decode_marlin_scale_f32(su.x >> 24), x_08, x_19, au[2], au[3]);
    marlin_fp4_word_mac_f16(wu.z, decode_marlin_scale_f32(su.y & 0xFFu), decode_marlin_scale_f32((su.y >> 16) & 0xFFu), x_08, x_19, au[4], au[5]);
    marlin_fp4_word_mac_f16(wu.w, decode_marlin_scale_f32((su.y >> 8) & 0xFFu), decode_marlin_scale_f32(su.y >> 24), x_08, x_19, au[6], au[7]);

    if constexpr (kPipeDepth == 1) {
      if constexpr (it + 1 < kKIters) { wg = wg_next; sg = sg_next; wu = wu_next; su = su_next; }
    } else {
      if constexpr (it + 1 < kKIters) { wg = wg1; sg = sg1; wu = wu1; su = su1; }
      if constexpr (it + 2 < kKIters) { wg1 = wg_next; sg1 = sg_next; wu1 = wu_next; su1 = su_next; }
    }
  });

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    ag[i] += __shfl_xor_sync(0xffffffffu, ag[i], 1);
    ag[i] += __shfl_xor_sync(0xffffffffu, ag[i], 2);
    au[i] += __shfl_xor_sync(0xffffffffu, au[i], 1);
    au[i] += __shfl_xor_sync(0xffffffffu, au[i], 2);
  }

  __shared__ float smem_g[kNumKW][kOutCols];
  __shared__ float smem_u[kNumKW][kOutCols];
  if ((local_th & 3) == 0) {
    const uint32_t col_base = local_col * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      smem_g[k_worker][col_base + i] = ag[i];
      smem_u[k_worker][col_base + i] = au[i];
    }
  }
  __syncthreads();

  if (tid < kOutCols) {
    float g_sum = 0.0f;
    float u_sum = 0.0f;
#pragma unroll
    for (uint32_t kw = 0; kw < kNumKW; ++kw) {
      g_sum += smem_g[kw][tid];
      u_sum += smem_u[kw][tid];
    }
    g_sum *= gscale;
    u_sum *= gscale;
    const float out_val = (g_sum / (1.0f + __expf(-g_sum))) * u_sum;

    const uint32_t lc = tid >> 3;
    const uint32_t sub = tid & 7;
    const uint32_t w_idx = sub >> 1;
    const uint32_t half_off = (sub & 1) << 3;
    const uint32_t tc_c = (kTileDiv == 8) ? sub_idx : (sub_idx * 2 + lc);
    const uint32_t col = n_tile * 64 + w_idx * 16 + half_off + tc_c;
    params.inter_out[static_cast<int64_t>(pair_idx) * params.N_half + col] = __float2bfloat16(out_val);
  }

  if constexpr (kTriggerKt < 0) {
    PDLTriggerSecondary<kUsePDL>();
  }
}

// ============================================================================
// V9 ZERO-SMEM W2 Reduce kernel (modes 14, 15, 16, 17):
// Eliminates 12.8KB smem_h2 allocation, 400-tile conversion loop, and pre-loop
// __syncthreads()! Each k_worker ONLY touches kt=k_worker, loading 2x bfloat162
// (8B) per expert directly from L1/L2. Unlocks 320-CTA (div=8, 160t) across all
// 188 SMs with ZERO redundant SMEM copy!
// ============================================================================

// ============================================================================
// V15 ZERO-SMEM DEDUP W13 kernel (mode 20):
// Deduplicates active experts across M=2..8 MTP tokens using MoeGroupMeta.
// Processes up to 2 tokens per pass (max 32 acc regs -> zero spills, high occ).
// For cnt <= 2 (~90% of unique experts): reads each unique expert ONCE via
// sm120_ld_stream_u4 (L1::no_allocate + L2::evict_first) -> zero HBM duplication
// and zero L2 eviction! For cnt >= 3: uses L2-cached __ldg so pass 1+ hits L2.
// ============================================================================
template <int kK, int kTileDiv, int kThreads, bool kUsePDL, bool kEnableVT = false>
__global__ __launch_bounds__(kThreads) void moe_w4a16_w13_dedup_nosmem_v15_kernel(
    const MoeW4A16W13Params __grid_constant__ params) {
  using namespace device;
  static_assert(kTileDiv == 4);
  constexpr uint32_t kLocalThCount = 8;
  constexpr uint32_t kNumKW = kThreads / kLocalThCount;  // 20
  constexpr uint32_t kOutCols = 16;
  constexpr uint32_t kKTiles = kK >> 4;  // 160
  constexpr uint32_t kKIters = kKTiles / kNumKW;  // 8

  const uint32_t subtile_global = blockIdx.x;
  const uint32_t u = blockIdx.y;

  const uint32_t n_tile = subtile_global / kTileDiv;
  const uint32_t sub_idx = subtile_global - n_tile * kTileDiv;

  const uint32_t tid = threadIdx.x;
  const uint32_t k_worker = tid / kLocalThCount;
  const uint32_t local_th = tid - k_worker * kLocalThCount;
  const uint32_t th_id = sub_idx * kLocalThCount + local_th;
  const uint32_t tc_col = th_id >> 2;
  const uint32_t local_col = local_th >> 2;
  const uint32_t rp = th_id & 3;

  PDLWaitPrimary<kUsePDL>();

  const uint32_t num_u = static_cast<uint32_t>(params.meta->num_unique);
  if (u >= num_u) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const int32_t e = params.meta->unique_eids[u];
  if constexpr (kEnableVT) {
    if (e < 0) {
      PDLTriggerSecondary<kUsePDL>();
      return;
    }
  }
  const uint32_t cnt = params.meta->unique_counts[u];
  const float gscale = decode_marlin_gscale(params.w13_gscale, e);

  const uint32_t n_tiles_half = params.N_half >> 6;
  const uint32_t n_tiles_full = n_tiles_half << 1;
  const uint32_t N13 = params.N_half << 1;
  const uint32_t k_tile_u4_stride = n_tiles_full * 32;

  const uint4* __restrict__ w_exp =
      reinterpret_cast<const uint4*>(params.w13) +
      static_cast<int64_t>(e) * kKTiles * k_tile_u4_stride;
  const uint8_t* __restrict__ s_exp =
      params.w13_scale + static_cast<int64_t>(e) * kKTiles * N13;

  const uint32_t gate_tile_u4 = n_tile * 32 + th_id;
  const uint32_t up_tile_u4 = (n_tile + n_tiles_half) * 32 + th_id;
  const uint32_t gate_s_off = n_tile * 64 + tc_col * 8;
  const uint32_t up_s_off = (n_tile + n_tiles_half) * 64 + tc_col * 8;

  const int64_t w_step = static_cast<int64_t>(kNumKW) * k_tile_u4_stride;
  const int64_t s_step = static_cast<int64_t>(kNumKW) * N13;

  const uint4* wg_base = w_exp + static_cast<int64_t>(k_worker) * k_tile_u4_stride + gate_tile_u4;
  const uint4* wu_base = w_exp + static_cast<int64_t>(k_worker) * k_tile_u4_stride + up_tile_u4;
  const uint8_t* sg_base = s_exp + static_cast<int64_t>(k_worker) * N13 + gate_s_off;
  const uint8_t* su_base = s_exp + static_cast<int64_t>(k_worker) * N13 + up_s_off;

  __shared__ float smem_g[kNumKW][kOutCols];
  __shared__ float smem_u[kNumKW][kOutCols];

  const uint32_t lc = tid >> 3;
  const uint32_t sub = tid & 7;
  const uint32_t w_idx = sub >> 1;
  const uint32_t half_off = (sub & 1) << 3;
  const uint32_t tc_c = sub_idx * 2 + lc;
  const uint32_t out_col = n_tile * 64 + w_idx * 16 + half_off + tc_c;

  if (cnt == 1) {
    const uint16_t packed0 = params.meta->unique_pairs[u * 8];
    const uint32_t m0 = packed0 >> 8;
    const uint32_t s0 = packed0 & 0xFFu;
    const uint32_t pair0 = m0 * params.topk + s0;
    const __nv_bfloat16* __restrict__ xm0 = params.x + static_cast<int64_t>(m0) * kK;

    const uint4* wg_ptr = wg_base;
    const uint4* wu_ptr = wu_base;
    const uint8_t* sg_ptr = sg_base;
    const uint8_t* su_ptr = su_base;

    uint4 wg = sm120_ld_stream_u4(wg_ptr);
    uint2 sg = sm120_ld_stream_u2(sg_ptr);
    uint4 wu = sm120_ld_stream_u4(wu_ptr);
    uint2 su = sm120_ld_stream_u2(su_ptr);

    float ag[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float au[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    unroll_steps<kKIters>([&](auto it_c) {
      constexpr uint32_t it = decltype(it_c)::value;
      const uint32_t kt = k_worker + it * kNumKW;
      const __nv_bfloat16* x_base = xm0 + kt * 16 + rp * 2;
      const __nv_bfloat162 xlo = *reinterpret_cast<const __nv_bfloat162*>(x_base);
      const __nv_bfloat162 xhi = *reinterpret_cast<const __nv_bfloat162*>(x_base + 8);
      const float2 fl = __bfloat1622float2(xlo);
      const float2 fh = __bfloat1622float2(xhi);
      const __half2 x_08 = __floats2half2_rn(fl.x, fh.x);
      const __half2 x_19 = __floats2half2_rn(fl.y, fh.y);

      uint4 wg_next, wu_next;
      uint2 sg_next, su_next;
      if constexpr (it + 1 < kKIters) {
        wg_ptr += w_step; wu_ptr += w_step; sg_ptr += s_step; su_ptr += s_step;
        wg_next = sm120_ld_stream_u4(wg_ptr);
        sg_next = sm120_ld_stream_u2(sg_ptr);
        wu_next = sm120_ld_stream_u4(wu_ptr);
        su_next = sm120_ld_stream_u2(su_ptr);
      }

      marlin_fp4_word_mac_f16(wg.x, decode_marlin_scale_f32(sg.x & 0xFFu), decode_marlin_scale_f32((sg.x >> 16) & 0xFFu), x_08, x_19, ag[0], ag[1]);
      marlin_fp4_word_mac_f16(wg.y, decode_marlin_scale_f32((sg.x >> 8) & 0xFFu), decode_marlin_scale_f32(sg.x >> 24), x_08, x_19, ag[2], ag[3]);
      marlin_fp4_word_mac_f16(wg.z, decode_marlin_scale_f32(sg.y & 0xFFu), decode_marlin_scale_f32((sg.y >> 16) & 0xFFu), x_08, x_19, ag[4], ag[5]);
      marlin_fp4_word_mac_f16(wg.w, decode_marlin_scale_f32((sg.y >> 8) & 0xFFu), decode_marlin_scale_f32(sg.y >> 24), x_08, x_19, ag[6], ag[7]);

      marlin_fp4_word_mac_f16(wu.x, decode_marlin_scale_f32(su.x & 0xFFu), decode_marlin_scale_f32((su.x >> 16) & 0xFFu), x_08, x_19, au[0], au[1]);
      marlin_fp4_word_mac_f16(wu.y, decode_marlin_scale_f32((su.x >> 8) & 0xFFu), decode_marlin_scale_f32(su.x >> 24), x_08, x_19, au[2], au[3]);
      marlin_fp4_word_mac_f16(wu.z, decode_marlin_scale_f32(su.y & 0xFFu), decode_marlin_scale_f32((su.y >> 16) & 0xFFu), x_08, x_19, au[4], au[5]);
      marlin_fp4_word_mac_f16(wu.w, decode_marlin_scale_f32((su.y >> 8) & 0xFFu), decode_marlin_scale_f32(su.y >> 24), x_08, x_19, au[6], au[7]);

      if constexpr (it + 1 < kKIters) {
        wg = wg_next; sg = sg_next; wu = wu_next; su = su_next;
      }
    });

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ag[i] += __shfl_xor_sync(0xffffffffu, ag[i], 1);
      ag[i] += __shfl_xor_sync(0xffffffffu, ag[i], 2);
      au[i] += __shfl_xor_sync(0xffffffffu, au[i], 1);
      au[i] += __shfl_xor_sync(0xffffffffu, au[i], 2);
    }
    if ((local_th & 3) == 0) {
      const uint32_t col_base = local_col * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        smem_g[k_worker][col_base + i] = ag[i];
        smem_u[k_worker][col_base + i] = au[i];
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
      g_sum *= gscale;
      u_sum *= gscale;
      const float out_val = (g_sum / (1.0f + __expf(-g_sum))) * u_sum;
      params.inter_out[static_cast<int64_t>(pair0) * params.N_half + out_col] = __float2bfloat16(out_val);
    }
  } else {
    const bool use_stream = (cnt <= 2);
    for (uint32_t t0 = 0; t0 < cnt; t0 += 2) {
      const bool has1 = (t0 + 1 < cnt);
      const uint16_t packed0 = params.meta->unique_pairs[u * 8 + t0];
      const uint32_t m0 = packed0 >> 8;
      const uint32_t s0 = packed0 & 0xFFu;
      const uint32_t pair0 = m0 * params.topk + s0;
      const __nv_bfloat16* __restrict__ xm0 = params.x + static_cast<int64_t>(m0) * kK;

      const uint16_t packed1 = has1 ? params.meta->unique_pairs[u * 8 + t0 + 1] : packed0;
      const uint32_t m1 = packed1 >> 8;
      const uint32_t s1 = packed1 & 0xFFu;
      const uint32_t pair1 = m1 * params.topk + s1;
      const __nv_bfloat16* __restrict__ xm1 = params.x + static_cast<int64_t>(m1) * kK;

      const uint4* wg_ptr = wg_base;
      const uint4* wu_ptr = wu_base;
      const uint8_t* sg_ptr = sg_base;
      const uint8_t* su_ptr = su_base;

      uint4 wg = use_stream ? sm120_ld_stream_u4(wg_ptr) : __ldg(wg_ptr);
      uint2 sg = use_stream ? sm120_ld_stream_u2(sg_ptr) : __ldg(reinterpret_cast<const uint2*>(sg_ptr));
      uint4 wu = use_stream ? sm120_ld_stream_u4(wu_ptr) : __ldg(wu_ptr);
      uint2 su = use_stream ? sm120_ld_stream_u2(su_ptr) : __ldg(reinterpret_cast<const uint2*>(su_ptr));

      float ag0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float au0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float ag1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float au1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

      unroll_steps<kKIters>([&](auto it_c) {
        constexpr uint32_t it = decltype(it_c)::value;
        const uint32_t kt = k_worker + it * kNumKW;
        const uint32_t xoff = kt * 16 + rp * 2;

        const float2 fl0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xm0 + xoff));
        const float2 fh0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xm0 + xoff + 8));
        const __half2 x0_08 = __floats2half2_rn(fl0.x, fh0.x);
        const __half2 x0_19 = __floats2half2_rn(fl0.y, fh0.y);

        const float2 fl1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xm1 + xoff));
        const float2 fh1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xm1 + xoff + 8));
        const __half2 x1_08 = __floats2half2_rn(fl1.x, fh1.x);
        const __half2 x1_19 = __floats2half2_rn(fl1.y, fh1.y);

        uint4 wg_next, wu_next;
        uint2 sg_next, su_next;
        if constexpr (it + 1 < kKIters) {
          wg_ptr += w_step; wu_ptr += w_step; sg_ptr += s_step; su_ptr += s_step;
          wg_next = use_stream ? sm120_ld_stream_u4(wg_ptr) : __ldg(wg_ptr);
          sg_next = use_stream ? sm120_ld_stream_u2(sg_ptr) : __ldg(reinterpret_cast<const uint2*>(sg_ptr));
          wu_next = use_stream ? sm120_ld_stream_u4(wu_ptr) : __ldg(wu_ptr);
          su_next = use_stream ? sm120_ld_stream_u2(su_ptr) : __ldg(reinterpret_cast<const uint2*>(su_ptr));
        }

        const float sg0 = decode_marlin_scale_f32(sg.x & 0xFFu);
        const float sg1 = decode_marlin_scale_f32((sg.x >> 16) & 0xFFu);
        const float sg2 = decode_marlin_scale_f32((sg.x >> 8) & 0xFFu);
        const float sg3 = decode_marlin_scale_f32(sg.x >> 24);
        const float sg4 = decode_marlin_scale_f32(sg.y & 0xFFu);
        const float sg5 = decode_marlin_scale_f32((sg.y >> 16) & 0xFFu);
        const float sg6 = decode_marlin_scale_f32((sg.y >> 8) & 0xFFu);
        const float sg7 = decode_marlin_scale_f32(sg.y >> 24);

        marlin_fp4_word_mac_f16(wg.x, sg0, sg1, x0_08, x0_19, ag0[0], ag0[1]);
        marlin_fp4_word_mac_f16(wg.y, sg2, sg3, x0_08, x0_19, ag0[2], ag0[3]);
        marlin_fp4_word_mac_f16(wg.z, sg4, sg5, x0_08, x0_19, ag0[4], ag0[5]);
        marlin_fp4_word_mac_f16(wg.w, sg6, sg7, x0_08, x0_19, ag0[6], ag0[7]);
        if (has1) {
          marlin_fp4_word_mac_f16(wg.x, sg0, sg1, x1_08, x1_19, ag1[0], ag1[1]);
          marlin_fp4_word_mac_f16(wg.y, sg2, sg3, x1_08, x1_19, ag1[2], ag1[3]);
          marlin_fp4_word_mac_f16(wg.z, sg4, sg5, x1_08, x1_19, ag1[4], ag1[5]);
          marlin_fp4_word_mac_f16(wg.w, sg6, sg7, x1_08, x1_19, ag1[6], ag1[7]);
        }

        const float su0 = decode_marlin_scale_f32(su.x & 0xFFu);
        const float su1 = decode_marlin_scale_f32((su.x >> 16) & 0xFFu);
        const float su2 = decode_marlin_scale_f32((su.x >> 8) & 0xFFu);
        const float su3 = decode_marlin_scale_f32(su.x >> 24);
        const float su4 = decode_marlin_scale_f32(su.y & 0xFFu);
        const float su5 = decode_marlin_scale_f32((su.y >> 16) & 0xFFu);
        const float su6 = decode_marlin_scale_f32((su.y >> 8) & 0xFFu);
        const float su7 = decode_marlin_scale_f32(su.y >> 24);

        marlin_fp4_word_mac_f16(wu.x, su0, su1, x0_08, x0_19, au0[0], au0[1]);
        marlin_fp4_word_mac_f16(wu.y, su2, su3, x0_08, x0_19, au0[2], au0[3]);
        marlin_fp4_word_mac_f16(wu.z, su4, su5, x0_08, x0_19, au0[4], au0[5]);
        marlin_fp4_word_mac_f16(wu.w, su6, su7, x0_08, x0_19, au0[6], au0[7]);
        if (has1) {
          marlin_fp4_word_mac_f16(wu.x, su0, su1, x1_08, x1_19, au1[0], au1[1]);
          marlin_fp4_word_mac_f16(wu.y, su2, su3, x1_08, x1_19, au1[2], au1[3]);
          marlin_fp4_word_mac_f16(wu.z, su4, su5, x1_08, x1_19, au1[4], au1[5]);
          marlin_fp4_word_mac_f16(wu.w, su6, su7, x1_08, x1_19, au1[6], au1[7]);
        }

        if constexpr (it + 1 < kKIters) {
          wg = wg_next; sg = sg_next; wu = wu_next; su = su_next;
        }
      });

      // Reduce token 0
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        ag0[i] += __shfl_xor_sync(0xffffffffu, ag0[i], 1);
        ag0[i] += __shfl_xor_sync(0xffffffffu, ag0[i], 2);
        au0[i] += __shfl_xor_sync(0xffffffffu, au0[i], 1);
        au0[i] += __shfl_xor_sync(0xffffffffu, au0[i], 2);
      }
      if ((local_th & 3) == 0) {
        const uint32_t col_base = local_col * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          smem_g[k_worker][col_base + i] = ag0[i];
          smem_u[k_worker][col_base + i] = au0[i];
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
        g_sum *= gscale;
        u_sum *= gscale;
        const float out_val = (g_sum / (1.0f + __expf(-g_sum))) * u_sum;
        params.inter_out[static_cast<int64_t>(pair0) * params.N_half + out_col] = __float2bfloat16(out_val);
      }
      if (has1) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          ag1[i] += __shfl_xor_sync(0xffffffffu, ag1[i], 1);
          ag1[i] += __shfl_xor_sync(0xffffffffu, ag1[i], 2);
          au1[i] += __shfl_xor_sync(0xffffffffu, au1[i], 1);
          au1[i] += __shfl_xor_sync(0xffffffffu, au1[i], 2);
        }
        if ((local_th & 3) == 0) {
          const uint32_t col_base = local_col * 8;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            smem_g[k_worker][col_base + i] = ag1[i];
            smem_u[k_worker][col_base + i] = au1[i];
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
          g_sum *= gscale;
          u_sum *= gscale;
          const float out_val = (g_sum / (1.0f + __expf(-g_sum))) * u_sum;
          params.inter_out[static_cast<int64_t>(pair1) * params.N_half + out_col] = __float2bfloat16(out_val);
        }
      }
      if (t0 + 2 < cnt) {
        __syncthreads();
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <
    int kK,
    int kTopK,
    int kTileDiv,
    int kThreads,
    bool kFuseSharedGate,
    bool kUsePDL,
    int kPipeDepth,
    bool kStream = true,
    bool kSwapXY = false,
    bool kEnableVT = false>
__global__ __launch_bounds__(kThreads) void moe_w4a16_w2_nosmem_v9_kernel(
    const MoeW4A16W2Params __grid_constant__ params) {
  using namespace device;
  static_assert(kTileDiv == 4 || kTileDiv == 8);
  static_assert(kPipeDepth >= 1 && kPipeDepth <= kTopK);
  constexpr uint32_t kLocalThCount = (kTileDiv == 8) ? 4 : 8;
  constexpr uint32_t kNumKW = kThreads / kLocalThCount;  // 40
  constexpr uint32_t kOutCols = (kTileDiv == 8) ? 8 : 16;
  constexpr uint32_t kKTiles = kK >> 4;  // 40
  static_assert(kNumKW == kKTiles);
  constexpr uint32_t kWarps = kThreads / 32;

  const uint32_t subtile_global = kSwapXY ? blockIdx.y : blockIdx.x;
  const uint32_t m = kSwapXY ? blockIdx.x : blockIdx.y;
  const uint32_t n_tile = subtile_global / kTileDiv;
  const uint32_t sub_idx = subtile_global - n_tile * kTileDiv;

  const uint32_t tid = threadIdx.x;
  const uint32_t k_worker = tid / kLocalThCount;  // 0..39 == kt!
  const uint32_t local_th = tid - k_worker * kLocalThCount;
  const uint32_t th_id = sub_idx * kLocalThCount + local_th;
  const uint32_t tc_col = th_id >> 2;
  const uint32_t local_col = local_th >> 2;
  const uint32_t rp = th_id & 3;  // 0..3

  const uint32_t n_tiles = params.N >> 6;
  const uint32_t tile_u4_off = n_tile * 32 + th_id;
  const uint32_t s_col_off = n_tile * 64 + tc_col * 8;
  const uint32_t k_tile_u4_stride = n_tiles * 32;
  const int64_t exp_u4_stride = static_cast<int64_t>(kKTiles) * k_tile_u4_stride;
  const int64_t exp_s_stride = static_cast<int64_t>(kKTiles) * params.N;

  const uint4* __restrict__ w2_kw =
      reinterpret_cast<const uint4*>(params.w2) + tile_u4_off +
      static_cast<int64_t>(k_worker) * k_tile_u4_stride;
  const uint8_t* __restrict__ s2_kw =
      params.w2_scale + s_col_off + static_cast<int64_t>(k_worker) * params.N;

  PDLWaitPrimary<kUsePDL>();

  float sg_dot = 0.0f;
  if constexpr (kFuseSharedGate) {
    const __nv_bfloat16* xm = params.x + static_cast<int64_t>(m) * params.N;
    for (uint32_t off = tid * 8; off < params.N; off += kThreads * 8) {
      const uint4 xv = *reinterpret_cast<const uint4*>(xm + off);
      const uint4 wv = __ldg(reinterpret_cast<const uint4*>(params.shared_gate_w + off));
      const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
      const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 xf = __bfloat1622float2(x2[i]);
        float2 wf = __bfloat1622float2(w2[i]);
        sg_dot = fmaf(xf.x, wf.x, sg_dot);
        sg_dot = fmaf(xf.y, wf.y, sg_dot);
      }
    }
  }

  const int32_t* topk_ids_m = params.topk_ids + static_cast<int64_t>(m) * kTopK;
  const float* topk_w_m = params.topk_weights + static_cast<int64_t>(m) * kTopK;
  int32_t eids[kTopK];
  float scales[kTopK];
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  if constexpr (kEnableVT) {
    bool any_active = false;
#pragma unroll
    for (uint32_t s = 0; s < kTopK; ++s) {
      const int32_t eid = topk_ids_m[s];
      const float tw = topk_w_m[s];
      if (eid >= 0 && tw != 0.0f) {
        eids[s] = eid;
        scales[s] = tw * decode_marlin_gscale(params.w2_gscale, eid);
        any_active = true;
      } else {
        eids[s] = -1;
        scales[s] = 0.0f;
      }
    }

    if (!any_active) {
      __shared__ float smem_sg_vt[kWarps];
      PDLTriggerSecondary<kUsePDL>();
      if constexpr (kFuseSharedGate) {
        float w_sg = warp::reduce_sum(sg_dot);
        if ((tid & 31) == 0) smem_sg_vt[tid >> 5] = w_sg;
        __syncthreads();
      }
      if (tid < kOutCols) {
        const uint32_t lc = tid >> 3;
        const uint32_t sub = tid & 7;
        const uint32_t w_idx = sub >> 1;
        const uint32_t half_off = (sub & 1) << 3;
        const uint32_t tc_c = (kTileDiv == 8) ? sub_idx : (sub_idx * 2 + lc);
        const uint32_t col = n_tile * 64 + w_idx * 16 + half_off + tc_c;
        float sum = 0.0f;
        if constexpr (kFuseSharedGate) {
          float g_logit = 0.0f;
#pragma unroll
          for (uint32_t w = 0; w < kWarps; ++w) g_logit += smem_sg_vt[w];
          const float gate = 1.0f / (1.0f + __expf(-g_logit));
          const float sh = __bfloat162float(params.shared_out[static_cast<int64_t>(m) * params.N + col]);
          sum = gate * sh;
        }
        params.out[static_cast<int64_t>(m) * params.N + col] = __float2bfloat16(sum);
      }
      return;
    }

    // Kick off initial expert weight+scale DRAM prefetches IMMEDIATELY (no SMEM copy wait!)
    uint4 wv_ring[kPipeDepth] = {};
    uint2 sv_ring[kPipeDepth] = {};
#pragma unroll
    for (int p = 0; p < kPipeDepth; ++p) {
      if (eids[p] >= 0) {
        wv_ring[p] = sm120_ld_moe_u4<kStream>(w2_kw + eids[p] * exp_u4_stride);
        sv_ring[p] = sm120_ld_moe_u2<kStream>(s2_kw + eids[p] * exp_s_stride);
      }
    }

    const __nv_bfloat16* inter_base =
        params.inter + static_cast<int64_t>(m) * kTopK * kK + k_worker * 16 + rp * 2;

    unroll_steps<kTopK>([&](auto slot_c) {
      constexpr uint32_t slot = decltype(slot_c)::value;
      if constexpr (slot == 5) { PDLTriggerSecondary<kUsePDL>(); }
      uint4 wv_next{};
      uint2 sv_next{};
      if constexpr (slot + kPipeDepth < kTopK) {
        const int32_t e_next = eids[slot + kPipeDepth];
        if (e_next >= 0) {
          wv_next = sm120_ld_moe_u4<kStream>(w2_kw + e_next * exp_u4_stride);
          sv_next = sm120_ld_moe_u2<kStream>(s2_kw + e_next * exp_s_stride);
        }
      }

      constexpr uint32_t cur = slot % kPipeDepth;
      if (eids[slot] >= 0) {
        const __nv_bfloat16* h_ptr = inter_base + slot * kK;
        const __nv_bfloat162 hlo = *reinterpret_cast<const __nv_bfloat162*>(h_ptr);
        const __nv_bfloat162 hhi = *reinterpret_cast<const __nv_bfloat162*>(h_ptr + 8);
        const float2 fl = __bfloat1622float2(hlo);
        const float2 fh = __bfloat1622float2(hhi);
        const __half2 x_08 = __floats2half2_rn(fl.x, fh.x);
        const __half2 x_19 = __floats2half2_rn(fl.y, fh.y);

        const uint4 wvc = wv_ring[cur];
        const uint2 svc = sv_ring[cur];

        float acc_slot[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        marlin_fp4_word_mac_f16(wvc.x, decode_marlin_scale_f32(svc.x & 0xFFu), decode_marlin_scale_f32((svc.x >> 16) & 0xFFu), x_08, x_19, acc_slot[0], acc_slot[1]);
        marlin_fp4_word_mac_f16(wvc.y, decode_marlin_scale_f32((svc.x >> 8) & 0xFFu), decode_marlin_scale_f32(svc.x >> 24), x_08, x_19, acc_slot[2], acc_slot[3]);
        marlin_fp4_word_mac_f16(wvc.z, decode_marlin_scale_f32(svc.y & 0xFFu), decode_marlin_scale_f32((svc.y >> 16) & 0xFFu), x_08, x_19, acc_slot[4], acc_slot[5]);
        marlin_fp4_word_mac_f16(wvc.w, decode_marlin_scale_f32((svc.y >> 8) & 0xFFu), decode_marlin_scale_f32(svc.y >> 24), x_08, x_19, acc_slot[6], acc_slot[7]);

        const float sc = scales[slot];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[i] = fmaf(acc_slot[i], sc, acc[i]);
        }
      }

      if constexpr (slot + kPipeDepth < kTopK) {
        wv_ring[cur] = wv_next;
        sv_ring[cur] = sv_next;
      }
    });
  } else {
#pragma unroll
    for (uint32_t s = 0; s < kTopK; ++s) {
      const int32_t eid = topk_ids_m[s];
      eids[s] = eid;
      scales[s] = topk_w_m[s] * decode_marlin_gscale(params.w2_gscale, eid);
    }

    // Kick off initial expert weight+scale DRAM prefetches IMMEDIATELY (no SMEM copy wait!)
    uint4 wv_ring[kPipeDepth];
    uint2 sv_ring[kPipeDepth];
#pragma unroll
    for (int p = 0; p < kPipeDepth; ++p) {
      wv_ring[p] = sm120_ld_moe_u4<kStream>(w2_kw + eids[p] * exp_u4_stride);
      sv_ring[p] = sm120_ld_moe_u2<kStream>(s2_kw + eids[p] * exp_s_stride);
    }

    // shared_gate dot moved before PDLWaitPrimary (x & shared_gate_w ready before router!)

    const __nv_bfloat16* inter_base =
        params.inter + static_cast<int64_t>(m) * kTopK * kK + k_worker * 16 + rp * 2;

    unroll_steps<kTopK>([&](auto slot_c) {
      constexpr uint32_t slot = decltype(slot_c)::value;
      if constexpr (slot == 5) { PDLTriggerSecondary<kUsePDL>(); }
      uint4 wv_next;
      uint2 sv_next;
      if constexpr (slot + kPipeDepth < kTopK) {
        const int32_t e_next = eids[slot + kPipeDepth];
        wv_next = sm120_ld_moe_u4<kStream>(w2_kw + e_next * exp_u4_stride);
        sv_next = sm120_ld_moe_u2<kStream>(s2_kw + e_next * exp_s_stride);
      }

      const __nv_bfloat16* h_ptr = inter_base + slot * kK;
      const __nv_bfloat162 hlo = *reinterpret_cast<const __nv_bfloat162*>(h_ptr);
      const __nv_bfloat162 hhi = *reinterpret_cast<const __nv_bfloat162*>(h_ptr + 8);
      const float2 fl = __bfloat1622float2(hlo);
      const float2 fh = __bfloat1622float2(hhi);
      const __half2 x_08 = __floats2half2_rn(fl.x, fh.x);
      const __half2 x_19 = __floats2half2_rn(fl.y, fh.y);

      constexpr uint32_t cur = slot % kPipeDepth;
      const uint4 wvc = wv_ring[cur];
      const uint2 svc = sv_ring[cur];

      float acc_slot[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      marlin_fp4_word_mac_f16(wvc.x, decode_marlin_scale_f32(svc.x & 0xFFu), decode_marlin_scale_f32((svc.x >> 16) & 0xFFu), x_08, x_19, acc_slot[0], acc_slot[1]);
      marlin_fp4_word_mac_f16(wvc.y, decode_marlin_scale_f32((svc.x >> 8) & 0xFFu), decode_marlin_scale_f32(svc.x >> 24), x_08, x_19, acc_slot[2], acc_slot[3]);
      marlin_fp4_word_mac_f16(wvc.z, decode_marlin_scale_f32(svc.y & 0xFFu), decode_marlin_scale_f32((svc.y >> 16) & 0xFFu), x_08, x_19, acc_slot[4], acc_slot[5]);
      marlin_fp4_word_mac_f16(wvc.w, decode_marlin_scale_f32((svc.y >> 8) & 0xFFu), decode_marlin_scale_f32(svc.y >> 24), x_08, x_19, acc_slot[6], acc_slot[7]);

      const float sc = scales[slot];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[i] = fmaf(acc_slot[i], sc, acc[i]);
      }

      if constexpr (slot + kPipeDepth < kTopK) {
        wv_ring[cur] = wv_next;
        sv_ring[cur] = sv_next;
      }
    });
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 1);
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 2);
  }

  __shared__ float smem_out[kNumKW][kOutCols];
  __shared__ float smem_sg[kWarps];
  if ((local_th & 3) == 0) {
    const uint32_t col_base = local_col * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      smem_out[k_worker][col_base + i] = acc[i];
    }
  }
  if constexpr (kFuseSharedGate) {
    float w_sg = warp::reduce_sum(sg_dot);
    if ((tid & 31) == 0) smem_sg[tid >> 5] = w_sg;
  }
  __syncthreads();

  if (tid < kOutCols) {
    float sum = 0.0f;
#pragma unroll
    for (uint32_t kw = 0; kw < kNumKW; ++kw) {
      sum += smem_out[kw][tid];
    }
    const uint32_t lc = tid >> 3;
    const uint32_t sub = tid & 7;
    const uint32_t w_idx = sub >> 1;
    const uint32_t half_off = (sub & 1) << 3;
    const uint32_t tc_c = (kTileDiv == 8) ? sub_idx : (sub_idx * 2 + lc);
    const uint32_t col = n_tile * 64 + w_idx * 16 + half_off + tc_c;
    if constexpr (kFuseSharedGate) {
      float g_logit = 0.0f;
#pragma unroll
      for (uint32_t w = 0; w < kWarps; ++w) g_logit += smem_sg[w];
      const float gate = 1.0f / (1.0f + __expf(-g_logit));
      const float sh = __bfloat162float(params.shared_out[static_cast<int64_t>(m) * params.N + col]);
      sum = fmaf(gate, sh, sum);
    }
    params.out[static_cast<int64_t>(m) * params.N + col] = __float2bfloat16(sum);
  }

  // PDLTriggerSecondary moved after PDLWaitPrimary
}


// V10 Persistent zero-SMEM dynamic work-stealing W13+SiLU kernel (M=1, modes 9/10):
// Launches exactly 188 (1/SM) or 376 (2/SM) CTAs -> ZERO 24-CTA 3rd-wave tail!
// Uses meta[0..7] as {work_idx, done_ctas} (self-reset by last exiting CTA via atom.acq_rel).
template <int kK, int kTileDiv, int kThreads, bool kUsePDL, int kPipeDepth = 1, bool kEnableVT = false>
__global__ __launch_bounds__(kThreads) void moe_w4a16_w13_persistent_v10_kernel(
    const MoeW4A16W13Params __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t kLocalThCount = 8;
  constexpr uint32_t kNumKW = kThreads / kLocalThCount;
  constexpr uint32_t kOutCols = 16;
  constexpr uint32_t kKTiles = kK >> 4;  // 160
  constexpr uint32_t kKIters = kKTiles / kNumKW;

  const uint32_t tid = threadIdx.x;
  const uint32_t k_worker = tid / kLocalThCount;
  const uint32_t local_th = tid - k_worker * kLocalThCount;
  const uint32_t local_col = local_th >> 2;
  const uint32_t n_tiles_half = params.N_half >> 6;  // 10
  const uint32_t n_tiles_full = n_tiles_half << 1;   // 20
  const uint32_t N13 = params.N_half << 1;           // 1280
  const uint32_t k_tile_u4_stride = n_tiles_full * 32;
  const uint32_t subtiles_per_exp = n_tiles_half * kTileDiv;  // 40
  const uint32_t total_tiles = subtiles_per_exp * params.M * params.topk;  // 400

  uint32_t* ctr = reinterpret_cast<uint32_t*>(const_cast<MoeGroupMeta*>(params.meta));  // [0]=work, [1]=done

  PDLWaitPrimary<kUsePDL>();

  const __nv_bfloat16* __restrict__ xm = params.x;
  const uint4* __restrict__ w13_u4 = reinterpret_cast<const uint4*>(params.w13);
  const int64_t exp_w_stride = static_cast<int64_t>(kKTiles) * k_tile_u4_stride;
  const int64_t exp_s_stride = static_cast<int64_t>(kKTiles) * N13;
  const int64_t w_step = static_cast<int64_t>(kNumKW) * k_tile_u4_stride;
  const int64_t s_step = static_cast<int64_t>(kNumKW) * N13;

  __shared__ uint32_t s_tile;
  __shared__ float smem_g[kNumKW][kOutCols];
  __shared__ float smem_u[kNumKW][kOutCols];

  while (true) {
    if (tid == 0) {
      s_tile = atomicAdd(&ctr[0], 1u);
    }
    __syncthreads();
    const uint32_t tile_id = s_tile;
    if (tile_id >= total_tiles) break;

    const uint32_t pair_idx = tile_id / subtiles_per_exp;
    const uint32_t subtile_global = tile_id - pair_idx * subtiles_per_exp;
    const uint32_t n_tile = subtile_global / kTileDiv;
    const uint32_t sub_idx = subtile_global - n_tile * kTileDiv;

    const uint32_t th_id = sub_idx * kLocalThCount + local_th;
    const uint32_t tc_col = th_id >> 2;
    const uint32_t rp = th_id & 3;

    const int32_t e = params.topk_ids[pair_idx];
    if constexpr (kEnableVT) {
      if (e < 0) {
        if (tid < kOutCols) {
          const uint32_t lc = tid >> 3;
          const uint32_t sub = tid & 7;
          const uint32_t w_idx = sub >> 1;
          const uint32_t half_off = (sub & 1) << 3;
          const uint32_t tc_c = sub_idx * 2 + lc;
          const uint32_t col = n_tile * 64 + w_idx * 16 + half_off + tc_c;
          params.inter_out[static_cast<int64_t>(pair_idx) * params.N_half + col] = __float2bfloat16(0.0f);
        }
        __syncthreads();
        continue;
      }
    }
    const float gscale = decode_marlin_gscale(params.w13_gscale, e);

    const uint4* w_exp = w13_u4 + static_cast<int64_t>(e) * exp_w_stride;
    const uint8_t* s_exp = params.w13_scale + static_cast<int64_t>(e) * exp_s_stride;

    const uint32_t gate_tile_u4 = n_tile * 32 + th_id;
    const uint32_t up_tile_u4 = (n_tile + n_tiles_half) * 32 + th_id;
    const uint32_t gate_s_off = n_tile * 64 + tc_col * 8;
    const uint32_t up_s_off = (n_tile + n_tiles_half) * 64 + tc_col * 8;

    const uint4* wg_ptr = w_exp + static_cast<int64_t>(k_worker) * k_tile_u4_stride + gate_tile_u4;
    const uint4* wu_ptr = w_exp + static_cast<int64_t>(k_worker) * k_tile_u4_stride + up_tile_u4;
    const uint8_t* sg_ptr = s_exp + static_cast<int64_t>(k_worker) * N13 + gate_s_off;
    const uint8_t* su_ptr = s_exp + static_cast<int64_t>(k_worker) * N13 + up_s_off;

    uint4 wg = sm120_ld_stream_u4(wg_ptr);
    uint2 sg = sm120_ld_stream_u2(sg_ptr);
    uint4 wu = sm120_ld_stream_u4(wu_ptr);
    uint2 su = sm120_ld_stream_u2(su_ptr);

    float ag[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float au[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    unroll_steps<kKIters>([&](auto it_c) {
      constexpr uint32_t it = decltype(it_c)::value;
      const uint32_t kt = k_worker + it * kNumKW;
      const __nv_bfloat16* x_base = xm + kt * 16 + rp * 2;
      const float2 fl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x_base));
      const float2 fh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x_base + 8));
      const __half2 x_08 = __floats2half2_rn(fl.x, fh.x);
      const __half2 x_19 = __floats2half2_rn(fl.y, fh.y);

      uint4 wg_next, wu_next;
      uint2 sg_next, su_next;
      if constexpr (it + 1 < kKIters) {
        wg_ptr += w_step; wu_ptr += w_step; sg_ptr += s_step; su_ptr += s_step;
        wg_next = sm120_ld_stream_u4(wg_ptr);
        sg_next = sm120_ld_stream_u2(sg_ptr);
        wu_next = sm120_ld_stream_u4(wu_ptr);
        su_next = sm120_ld_stream_u2(su_ptr);
      }

      marlin_fp4_word_mac_f16(wg.x, decode_marlin_scale_f32(sg.x & 0xFFu), decode_marlin_scale_f32((sg.x >> 16) & 0xFFu), x_08, x_19, ag[0], ag[1]);
      marlin_fp4_word_mac_f16(wg.y, decode_marlin_scale_f32((sg.x >> 8) & 0xFFu), decode_marlin_scale_f32(sg.x >> 24), x_08, x_19, ag[2], ag[3]);
      marlin_fp4_word_mac_f16(wg.z, decode_marlin_scale_f32(sg.y & 0xFFu), decode_marlin_scale_f32((sg.y >> 16) & 0xFFu), x_08, x_19, ag[4], ag[5]);
      marlin_fp4_word_mac_f16(wg.w, decode_marlin_scale_f32((sg.y >> 8) & 0xFFu), decode_marlin_scale_f32(sg.y >> 24), x_08, x_19, ag[6], ag[7]);
      marlin_fp4_word_mac_f16(wu.x, decode_marlin_scale_f32(su.x & 0xFFu), decode_marlin_scale_f32((su.x >> 16) & 0xFFu), x_08, x_19, au[0], au[1]);
      marlin_fp4_word_mac_f16(wu.y, decode_marlin_scale_f32((su.x >> 8) & 0xFFu), decode_marlin_scale_f32(su.x >> 24), x_08, x_19, au[2], au[3]);
      marlin_fp4_word_mac_f16(wu.z, decode_marlin_scale_f32(su.y & 0xFFu), decode_marlin_scale_f32((su.y >> 16) & 0xFFu), x_08, x_19, au[4], au[5]);
      marlin_fp4_word_mac_f16(wu.w, decode_marlin_scale_f32((su.y >> 8) & 0xFFu), decode_marlin_scale_f32(su.y >> 24), x_08, x_19, au[6], au[7]);

      if constexpr (it + 1 < kKIters) { wg = wg_next; sg = sg_next; wu = wu_next; su = su_next; }
    });

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ag[i] += __shfl_xor_sync(0xffffffffu, ag[i], 1);
      ag[i] += __shfl_xor_sync(0xffffffffu, ag[i], 2);
      au[i] += __shfl_xor_sync(0xffffffffu, au[i], 1);
      au[i] += __shfl_xor_sync(0xffffffffu, au[i], 2);
    }

    if ((local_th & 3) == 0) {
      const uint32_t col_base = local_col * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        smem_g[k_worker][col_base + i] = ag[i];
        smem_u[k_worker][col_base + i] = au[i];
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
      g_sum *= gscale;
      u_sum *= gscale;
      const float out_val = (g_sum / (1.0f + __expf(-g_sum))) * u_sum;
      const uint32_t lc = tid >> 3;
      const uint32_t sub = tid & 7;
      const uint32_t w_idx = sub >> 1;
      const uint32_t half_off = (sub & 1) << 3;
      const uint32_t tc_c = sub_idx * 2 + lc;
      const uint32_t col = n_tile * 64 + w_idx * 16 + half_off + tc_c;
      params.inter_out[static_cast<int64_t>(pair_idx) * params.N_half + col] = __float2bfloat16(out_val);
    }
    __syncthreads();
  }

  // Last exiting CTA resets ctr[0] and ctr[1] for safe CUDA graph replay!
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    uint32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev) : "l"(&ctr[1]) : "memory");
    if (prev == gridDim.x - 1u) {
      asm volatile("st.release.gpu.global.u32 [%0], 0;" :: "l"(&ctr[0]) : "memory");
      asm volatile("st.release.gpu.global.u32 [%0], 0;" :: "l"(&ctr[1]) : "memory");
    }
  }
  __syncthreads();
  PDLTriggerSecondary<kUsePDL>();
}


SGL_DEVICE void marlin_fp4_unpack_word_f16(
    uint32_t q,
    __half2& w0_08,
    __half2& w0_19,
    __half2& w1_08,
    __half2& w1_19) {
  w0_08 = cvt_e2m1x2_to_f16x2(q & 0xFFu);
  w0_19 = cvt_e2m1x2_to_f16x2((q >> 16) & 0xFFu);
  w1_08 = cvt_e2m1x2_to_f16x2((q >> 8) & 0xFFu);
  w1_19 = cvt_e2m1x2_to_f16x2(q >> 24);
}

// ============================================================================
// V12 GROUPED UNIQUE-EXPERT W2 KERNEL (modes 18, 19) for M=2..8 MTP verify!
// Reuses MoeGroupMeta already populated by w13_silu_grouped (ZERO extra launch!).
// Loads each unique expert's W2 weight+scale ONCE with ld_stream prefetch,
// decodes ONCE, and accumulates into per-token registers (ZERO atomics!).
// ============================================================================
template <
    int kK,
    int kM,
    int kTileDiv,
    int kThreads,
    bool kFuseSharedGate,
    bool kUsePDL>
__global__ __launch_bounds__(kThreads) void moe_w4a16_w2_grouped_v12_kernel(
    const MoeW4A16W2Params __grid_constant__ params) {
  using namespace device;
  static_assert(kTileDiv == 4 || kTileDiv == 8);
  constexpr uint32_t kLocalThCount = (kTileDiv == 8) ? 4 : 8;
  constexpr uint32_t kNumKW = kThreads / kLocalThCount;  // 40
  constexpr uint32_t kOutCols = (kTileDiv == 8) ? 8 : 16;
  constexpr uint32_t kKTiles = kK >> 4;  // 40
  static_assert(kNumKW == kKTiles);
  constexpr uint32_t kWarps = kThreads / 32;

  const uint32_t subtile_global = blockIdx.x;
  const uint32_t n_tile = subtile_global / kTileDiv;
  const uint32_t sub_idx = subtile_global - n_tile * kTileDiv;

  const uint32_t tid = threadIdx.x;
  const uint32_t k_worker = tid / kLocalThCount;  // 0..39 == kt
  const uint32_t local_th = tid - k_worker * kLocalThCount;
  const uint32_t th_id = sub_idx * kLocalThCount + local_th;
  const uint32_t tc_col = th_id >> 2;
  const uint32_t local_col = local_th >> 2;
  const uint32_t rp = th_id & 3;  // 0..3

  const uint32_t n_tiles = params.N >> 6;
  const uint32_t tile_u4_off = n_tile * 32 + th_id;
  const uint32_t s_col_off = n_tile * 64 + tc_col * 8;
  const uint32_t k_tile_u4_stride = n_tiles * 32;
  const int64_t exp_u4_stride = static_cast<int64_t>(kKTiles) * k_tile_u4_stride;
  const int64_t exp_s_stride = static_cast<int64_t>(kKTiles) * params.N;

  const uint4* __restrict__ w2_kw =
      reinterpret_cast<const uint4*>(params.w2) + tile_u4_off +
      static_cast<int64_t>(k_worker) * k_tile_u4_stride;
  const uint8_t* __restrict__ s2_kw =
      params.w2_scale + s_col_off + static_cast<int64_t>(k_worker) * params.N;

  // Compute shared_gate dot BEFORE PDLWaitPrimary (x & shared_gate_w are ready before w13!)
  float sg_dot[kM];
  if constexpr (kFuseSharedGate) {
#pragma unroll
    for (int m = 0; m < kM; ++m) sg_dot[m] = 0.0f;
    for (uint32_t off = tid * 8; off < params.N; off += kThreads * 8) {
      const uint4 wv = *reinterpret_cast<const uint4*>(params.shared_gate_w + off);
      const __nv_bfloat162* w2p = reinterpret_cast<const __nv_bfloat162*>(&wv);
      float2 wf[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) wf[i] = __bfloat1622float2(w2p[i]);
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        const uint4 xv = *reinterpret_cast<const uint4*>(params.x + static_cast<int64_t>(m) * params.N + off);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float2 xf = __bfloat1622float2(x2[i]);
          sg_dot[m] = fmaf(xf.x, wf[i].x, sg_dot[m]);
          sg_dot[m] = fmaf(xf.y, wf[i].y, sg_dot[m]);
        }
      }
    }
  }

  PDLWaitPrimary<kUsePDL>();

  const MoeGroupMeta* meta = params.meta;
  const int32_t num_u = meta->num_unique;

  float acc[kM][8];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[m][i] = 0.0f;
  }

  if (num_u > 0) {
    int32_t e_cur = meta->unique_eids[0];
    uint4 wv_cur = sm120_ld_stream_u4(w2_kw + e_cur * exp_u4_stride);
    uint2 sv_cur = sm120_ld_stream_u2(s2_kw + e_cur * exp_s_stride);

    for (int32_t u = 0; u < num_u; ++u) {
      int32_t e_next = 0;
      uint4 wv_next{};
      uint2 sv_next{};
      if (u + 1 < num_u) {
        e_next = meta->unique_eids[u + 1];
        wv_next = __ldg(w2_kw + e_next * exp_u4_stride);
        sv_next = __ldg(reinterpret_cast<const uint2*>(s2_kw + e_next * exp_s_stride));
      }

      const uint32_t cnt = meta->unique_counts[u];
      const float gs = decode_marlin_gscale(params.w2_gscale, e_cur);

      const float s0 = decode_marlin_scale_f32(sv_cur.x & 0xFFu);
      const float s1 = decode_marlin_scale_f32((sv_cur.x >> 16) & 0xFFu);
      const float s2 = decode_marlin_scale_f32((sv_cur.x >> 8) & 0xFFu);
      const float s3 = decode_marlin_scale_f32(sv_cur.x >> 24);
      const float s4 = decode_marlin_scale_f32(sv_cur.y & 0xFFu);
      const float s5 = decode_marlin_scale_f32((sv_cur.y >> 16) & 0xFFu);
      const float s6 = decode_marlin_scale_f32((sv_cur.y >> 8) & 0xFFu);
      const float s7 = decode_marlin_scale_f32(sv_cur.y >> 24);

      __half2 w0_08, w0_19, w1_08, w1_19;
      __half2 w2_08, w2_19, w3_08, w3_19;
      __half2 w4_08, w4_19, w5_08, w5_19;
      __half2 w6_08, w6_19, w7_08, w7_19;
      marlin_fp4_unpack_word_f16(wv_cur.x, w0_08, w0_19, w1_08, w1_19);
      marlin_fp4_unpack_word_f16(wv_cur.y, w2_08, w2_19, w3_08, w3_19);
      marlin_fp4_unpack_word_f16(wv_cur.z, w4_08, w4_19, w5_08, w5_19);
      marlin_fp4_unpack_word_f16(wv_cur.w, w6_08, w6_19, w7_08, w7_19);

      for (uint32_t t = 0; t < cnt; ++t) {
        const uint16_t pair = meta->unique_pairs[u * 8 + t];
        const uint32_t m = pair >> 8;
        const uint32_t slot = pair & 0xFFu;
        const float sc = params.topk_weights[m * params.topk + slot] * gs;

        const __nv_bfloat16* h_ptr =
            params.inter + (static_cast<int64_t>(m) * params.topk + slot) * kK + k_worker * 16 + rp * 2;
        const __nv_bfloat162 hlo = *reinterpret_cast<const __nv_bfloat162*>(h_ptr);
        const __nv_bfloat162 hhi = *reinterpret_cast<const __nv_bfloat162*>(h_ptr + 8);
        const float2 fl = __bfloat1622float2(hlo);
        const float2 fh = __bfloat1622float2(hhi);
        const __half2 x_08 = __floats2half2_rn(fl.x, fh.x);
        const __half2 x_19 = __floats2half2_rn(fl.y, fh.y);

        float d[8];
        { float2 f = __half22float2(__hfma2(w0_19, x_19, __hmul2(w0_08, x_08))); d[0] = (f.x + f.y) * s0; }
        { float2 f = __half22float2(__hfma2(w1_19, x_19, __hmul2(w1_08, x_08))); d[1] = (f.x + f.y) * s1; }
        { float2 f = __half22float2(__hfma2(w2_19, x_19, __hmul2(w2_08, x_08))); d[2] = (f.x + f.y) * s2; }
        { float2 f = __half22float2(__hfma2(w3_19, x_19, __hmul2(w3_08, x_08))); d[3] = (f.x + f.y) * s3; }
        { float2 f = __half22float2(__hfma2(w4_19, x_19, __hmul2(w4_08, x_08))); d[4] = (f.x + f.y) * s4; }
        { float2 f = __half22float2(__hfma2(w5_19, x_19, __hmul2(w5_08, x_08))); d[5] = (f.x + f.y) * s5; }
        { float2 f = __half22float2(__hfma2(w6_19, x_19, __hmul2(w6_08, x_08))); d[6] = (f.x + f.y) * s6; }
        { float2 f = __half22float2(__hfma2(w7_19, x_19, __hmul2(w7_08, x_08))); d[7] = (f.x + f.y) * s7; }

#pragma unroll
        for (int mm = 0; mm < kM; ++mm) {
          if (mm == static_cast<int>(m)) {
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[mm][i] = fmaf(d[i], sc, acc[mm][i]);
          }
        }
      }

      e_cur = e_next;
      wv_cur = wv_next;
      sv_cur = sv_next;
    }
  }

  __shared__ float smem_out[kM][kNumKW][kOutCols];
  __shared__ float smem_sg[kM][kWarps];

#pragma unroll
  for (int m = 0; m < kM; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[m][i] += __shfl_xor_sync(0xffffffffu, acc[m][i], 1);
      acc[m][i] += __shfl_xor_sync(0xffffffffu, acc[m][i], 2);
    }
    if ((local_th & 3) == 0) {
      const uint32_t col_base = local_col * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) smem_out[m][k_worker][col_base + i] = acc[m][i];
    }
    if constexpr (kFuseSharedGate) {
      float w_sg = warp::reduce_sum(sg_dot[m]);
      if ((tid & 31) == 0) smem_sg[m][tid >> 5] = w_sg;
    }
  }
  __syncthreads();

  if (tid < static_cast<uint32_t>(kM) * kOutCols) {
    const uint32_t m = tid / kOutCols;
    const uint32_t c_idx = tid - m * kOutCols;
    float sum = 0.0f;
#pragma unroll
    for (uint32_t kw = 0; kw < kNumKW; ++kw) sum += smem_out[m][kw][c_idx];
    const uint32_t lc = c_idx >> 3;
    const uint32_t sub = c_idx & 7;
    const uint32_t w_idx = sub >> 1;
    const uint32_t half_off = (sub & 1) << 3;
    const uint32_t tc_c = (kTileDiv == 8) ? sub_idx : (sub_idx * 2 + lc);
    const uint32_t col = n_tile * 64 + w_idx * 16 + half_off + tc_c;
    if constexpr (kFuseSharedGate) {
      float g_logit = 0.0f;
#pragma unroll
      for (uint32_t w = 0; w < kWarps; ++w) g_logit += smem_sg[m][w];
      const float gate = 1.0f / (1.0f + __expf(-g_logit));
      sum += gate * __bfloat162float(params.shared_out[static_cast<int64_t>(m) * params.N + col]);
    }
    params.out[static_cast<int64_t>(m) * params.N + col] = __float2bfloat16(sum);
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL, bool kEnableVT = false>
struct MoeW4A16MarlinGemvKernel {

  static void run_w13_silu_with_topk(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView w13_scale,
      const tvm::ffi::TensorView w13_gscale,
      const tvm::ffi::TensorView logits_buf,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView inter_out,
      const tvm::ffi::TensorView vt_lens,
      int64_t renormalize,
      int64_t mode) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto K_ = SymbolicSize{"K"};
    auto E_ = SymbolicSize{"E"};
    auto Kt_ = SymbolicSize{"Kt"};
    auto N13_2_ = SymbolicSize{"N13_2"};
    auto N13_ = SymbolicSize{"N13"};
    auto TopK_ = SymbolicSize{"TopK"};
    auto Nh_ = SymbolicSize{"Nh"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, K_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({E_, Kt_, N13_2_}).with_dtype<int32_t>().with_device(device).verify(w13);
    TensorMatcher({E_, Kt_, N13_}).with_dtype<uint8_t>().with_device(device).verify(w13_scale);
    TensorMatcher({E_}).with_dtype<bf16_t>().with_device(device).verify(w13_gscale);
    TensorMatcher({M_, 512}).with_dtype<fp32_t>().with_device(device).verify(logits_buf);
    TensorMatcher({M_, TopK_}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({M_, TopK_}).with_dtype<fp32_t>().with_device(device).verify(topk_weights);
    TensorMatcher({M_, TopK_, Nh_}).with_dtype<bf16_t>().with_device(device).verify(inter_out);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());
    const uint32_t N_half = static_cast<uint32_t>(Nh_.unwrap());
    const uint32_t topk = static_cast<uint32_t>(TopK_.unwrap());
    RuntimeCheck(K == 2560 && topk == 10, "moe_w4a16_w13_silu_with_topk specialized for K=2560, topk=10");
    RuntimeCheck(N_half % 64 == 0, "N_half must be multiple of 64");

    const auto dev = device.unwrap();
    auto launch_with_params = [&](const auto& params) {
      if (mode == 6) {
        LaunchKernel(dim3((N_half >> 6) * 4, M * 10), 160, dev).enable_pdl(kUsePDL)(
            moe_w4a16_w13_nosmem_v9_with_topk_kernel<2560, 4, 160, kUsePDL, 1, true, -1, kEnableVT>, params);
      } else if (mode == 7) {
        LaunchKernel(dim3((N_half >> 6) * 4, M * 10), 160, dev).enable_pdl(kUsePDL)(
            moe_w4a16_w13_nosmem_v9_with_topk_kernel<2560, 4, 160, kUsePDL, 2, true, -1, kEnableVT>, params);
      } else if (mode == 22) {
        LaunchKernel(dim3((N_half >> 6) * 4, M * 10), 160, dev).enable_pdl(kUsePDL)(
            moe_w4a16_w13_nosmem_v9_with_topk_kernel<2560, 4, 160, kUsePDL, 1, false, -1, kEnableVT>, params);
      } else if (mode == 23) {
        LaunchKernel(dim3((N_half >> 6) * 4, M * 10), 160, dev).enable_pdl(kUsePDL)(
            moe_w4a16_w13_nosmem_v9_with_topk_kernel<2560, 4, 160, kUsePDL, 1, false, 5, kEnableVT>, params);
      } else if (mode == 24) {
        LaunchKernel(dim3((N_half >> 6) * 4, M * 10), 160, dev).enable_pdl(kUsePDL)(
            moe_w4a16_w13_nosmem_v9_with_topk_kernel<2560, 4, 160, kUsePDL, 1, false, 6, kEnableVT>, params);
      } else if (mode == 25) {
        LaunchKernel(dim3((N_half >> 6) * 4, M * 10), 160, dev).enable_pdl(kUsePDL)(
            moe_w4a16_w13_nosmem_v9_with_topk_kernel<2560, 4, 160, kUsePDL, 1, false, 4, kEnableVT>, params);
      } else if (mode == 1) {
        LaunchKernel(dim3((N_half >> 6) * 4, M * 10), 256, dev).enable_pdl(kUsePDL)(
            moe_w4a16_w13_silu_with_topk_v3_kernel<2560, 4, 256, kUsePDL, kEnableVT>, params);
      } else {
        LaunchKernel(dim3((N_half >> 6) * 4, M * 10), 160, dev).enable_pdl(kUsePDL)(
            moe_w4a16_w13_silu_with_topk_v3_kernel<2560, 4, 160, kUsePDL, kEnableVT>, params);
      }
    };

    if constexpr (kEnableVT) {
      auto VtBs_ = SymbolicSize{"VtBs"};
      TensorMatcher({VtBs_}).with_dtype<int32_t>().with_device(device).verify(vt_lens);
      const uint32_t vt_bs = static_cast<uint32_t>(VtBs_.unwrap());
      const int32_t* vt_lens_ptr = nullptr;
      uint32_t vt_rows_per_req = 0;
      if (vt_bs > 0) {
        RuntimeCheck(M % vt_bs == 0, "vt_lens batch size must divide M");
        vt_lens_ptr = static_cast<const int32_t*>(vt_lens.data_ptr());
        vt_rows_per_req = M / vt_bs;
      }
      const MoeW4A16W13WithTopkVtParams params{
          .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
          .w13 = static_cast<const int32_t*>(w13.data_ptr()),
          .w13_scale = static_cast<const uint8_t*>(w13_scale.data_ptr()),
          .w13_gscale = static_cast<const __nv_bfloat16*>(w13_gscale.data_ptr()),
          .logits_buf = static_cast<const float*>(logits_buf.data_ptr()),
          .topk_ids = static_cast<int32_t*>(topk_ids.data_ptr()),
          .topk_weights = static_cast<float*>(topk_weights.data_ptr()),
          .inter_out = static_cast<__nv_bfloat16*>(inter_out.data_ptr()),
          .vt_lens = vt_lens_ptr,
          .vt_rows_per_req = vt_rows_per_req,
          .M = M,
          .K = K,
          .N_half = N_half,
          .topk = topk,
          .renormalize = static_cast<int32_t>(renormalize),
      };
      launch_with_params(params);
    } else {
      (void)vt_lens;
      const MoeW4A16W13WithTopkParams params{
          .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
          .w13 = static_cast<const int32_t*>(w13.data_ptr()),
          .w13_scale = static_cast<const uint8_t*>(w13_scale.data_ptr()),
          .w13_gscale = static_cast<const __nv_bfloat16*>(w13_gscale.data_ptr()),
          .logits_buf = static_cast<const float*>(logits_buf.data_ptr()),
          .topk_ids = static_cast<int32_t*>(topk_ids.data_ptr()),
          .topk_weights = static_cast<float*>(topk_weights.data_ptr()),
          .inter_out = static_cast<__nv_bfloat16*>(inter_out.data_ptr()),
          .M = M,
          .K = K,
          .N_half = N_half,
          .topk = topk,
          .renormalize = static_cast<int32_t>(renormalize),
      };
      launch_with_params(params);
    }
  }

  static void run_w13_silu(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView w13_scale,
      const tvm::ffi::TensorView w13_gscale,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView meta_buf,
      const tvm::ffi::TensorView inter_out,
      int64_t mode) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto K_ = SymbolicSize{"K"};
    auto E_ = SymbolicSize{"E"};
    auto Kt_ = SymbolicSize{"Kt"};
    auto N13_2_ = SymbolicSize{"N13_2"};
    auto N13_ = SymbolicSize{"N13"};
    auto TopK_ = SymbolicSize{"TopK"};
    auto Nh_ = SymbolicSize{"Nh"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, K_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({E_, Kt_, N13_2_}).with_dtype<int32_t>().with_device(device).verify(w13);
    TensorMatcher({E_, Kt_, N13_}).with_dtype<uint8_t>().with_device(device).verify(w13_scale);
    TensorMatcher({E_}).with_dtype<bf16_t>().with_device(device).verify(w13_gscale);
    TensorMatcher({M_, TopK_}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({M_, TopK_, Nh_}).with_dtype<bf16_t>().with_device(device).verify(inter_out);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());
    const uint32_t N_half = static_cast<uint32_t>(Nh_.unwrap());
    const uint32_t topk = static_cast<uint32_t>(TopK_.unwrap());
    RuntimeCheck(K == 2560, "moe_w4a16_w13_silu specialized for K=2560");
    RuntimeCheck(N_half % 64 == 0, "N_half must be multiple of 64");

    auto* meta_ptr = reinterpret_cast<MoeGroupMeta*>(meta_buf.data_ptr());
    const MoeW4A16W13Params params{
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .w13 = static_cast<const int32_t*>(w13.data_ptr()),
        .w13_scale = static_cast<const uint8_t*>(w13_scale.data_ptr()),
        .w13_gscale = static_cast<const __nv_bfloat16*>(w13_gscale.data_ptr()),
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .meta = meta_ptr,
        .inter_out = static_cast<__nv_bfloat16*>(inter_out.data_ptr()),
        .M = M,
        .K = K,
        .N_half = N_half,
        .topk = topk,
    };

    const auto dev = device.unwrap();
    if (mode == 9 && M == 1) {
      // V10 Persistent 376 CTAs (2/SM on 188 SMs) x 160t dynamic zero-SMEM!
      LaunchKernel(dim3(376), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w13_persistent_v10_kernel<2560, 4, 160, kUsePDL, 1, kEnableVT>, params);
    } else if (mode == 10 && M == 1) {
      // V10 Persistent 188 CTAs (1/SM on 188 SMs) x 320t dynamic zero-SMEM!
      LaunchKernel(dim3(188), 320, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w13_persistent_v10_kernel<2560, 4, 320, kUsePDL, 1, kEnableVT>, params);
    } else if (mode == 11 && M == 1) {
      // V10 Persistent 188 CTAs (1/SM on 188 SMs) x 160t dynamic zero-SMEM!
      LaunchKernel(dim3(188), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w13_persistent_v10_kernel<2560, 4, 160, kUsePDL, 1, kEnableVT>, params);
    } else if (mode == 6) {
      // V9 zero-SMEM div=4, 160 threads, 1-deep prefetch
      LaunchKernel(dim3((N_half >> 6) * 4, M * topk), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w13_nosmem_v9_kernel<2560, 4, 160, kUsePDL, 1, true, kEnableVT>, params);
    } else if (mode == 7) {
      // V9 zero-SMEM div=4, 160 threads, 2-deep prefetch
      LaunchKernel(dim3((N_half >> 6) * 4, M * topk), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w13_nosmem_v9_kernel<2560, 4, 160, kUsePDL, 2, true, kEnableVT>, params);
    } else if (mode == 8) {
      // V9 zero-SMEM div=8 (800 CTAs), 160 threads, 1-deep prefetch
      LaunchKernel(dim3((N_half >> 6) * 8, M * topk), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w13_nosmem_v9_kernel<2560, 8, 160, kUsePDL, 1, true, kEnableVT>, params);
    } else if (mode == 5) {
      // div=4, 160 threads, 2-deep kt+1/kt+2 prefetch (8 iters)
      LaunchKernel(dim3((N_half >> 6) * 4, M * topk), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w13_silu_v3_kernel<2560, 4, 160, kUsePDL, 2, kEnableVT>, params);
    } else if (mode == 20 && M > 1 && M <= 8 && M * topk <= 80) {
      LaunchKernel(dim3(1), 32, dev).enable_pdl(kUsePDL)(
          moe_dedup_small_m_kernel<kUsePDL, kEnableVT>, params.topk_ids, meta_ptr, M, topk);
      LaunchKernel(dim3((N_half >> 6) * 4, M * topk), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w13_dedup_nosmem_v15_kernel<2560, 4, 160, kUsePDL, kEnableVT>, params);
    } else if (mode == 22) {
      LaunchKernel(dim3((N_half >> 6) * 4, M * topk), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w13_nosmem_v9_kernel<2560, 4, 160, kUsePDL, 1, false, kEnableVT>, params);
    } else if (mode == 4 && M > 1 && M <= 4 && M * topk <= 40) {
      LaunchKernel(dim3(1), 32, dev).enable_pdl(kUsePDL)(
          moe_dedup_small_m_kernel<kUsePDL, kEnableVT>, params.topk_ids, meta_ptr, M, topk);
      LaunchKernel(dim3((N_half >> 6) * 4, M * topk), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w13_silu_grouped_kernel<2560, kUsePDL>, params);
    } else if (mode == 3) {
      // div=4 (40*M*topk CTAs), 320 threads (40 k_workers -> 4 iters, 10 warps/CTA)
      LaunchKernel(dim3((N_half >> 6) * 4, M * topk), 320, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w13_silu_v3_kernel<2560, 4, 320, kUsePDL, 1, kEnableVT>, params);
    } else if (mode == 2) {
      // div=8 (80*M*topk CTAs), 160 threads (40 k_workers -> 4 iters, 5 warps/CTA)
      LaunchKernel(dim3((N_half >> 6) * 8, M * topk), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w13_silu_v3_kernel<2560, 8, 160, kUsePDL, 1, kEnableVT>, params);
    } else if (mode == 1) {
      // div=4, 256 threads (32 k_workers -> 5 iters)
      LaunchKernel(dim3((N_half >> 6) * 4, M * topk), 256, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w13_silu_v3_kernel<2560, 4, 256, kUsePDL, 1, kEnableVT>, params);
    } else {
      // div=4, 160 threads (20 k_workers -> 8 iters, 1-deep prefetch)
      LaunchKernel(dim3((N_half >> 6) * 4, M * topk), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w13_silu_v3_kernel<2560, 4, 160, kUsePDL, 1, kEnableVT>, params);
    }
  }

  static void run_w2_reduce(
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w2_scale,
      const tvm::ffi::TensorView w2_gscale,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView out,
      int64_t mode) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto TopK_ = SymbolicSize{"TopK"};
    auto K_ = SymbolicSize{"K"};
    auto E_ = SymbolicSize{"E"};
    auto Kt_ = SymbolicSize{"Kt"};
    auto N2_ = SymbolicSize{"N2"};
    auto N_ = SymbolicSize{"N"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, TopK_, K_}).with_dtype<bf16_t>().with_device(device).verify(inter);
    TensorMatcher({E_, Kt_, N2_}).with_dtype<int32_t>().with_device(device).verify(w2);
    TensorMatcher({E_, Kt_, N_}).with_dtype<uint8_t>().with_device(device).verify(w2_scale);
    TensorMatcher({E_}).with_dtype<bf16_t>().with_device(device).verify(w2_gscale);
    TensorMatcher({M_, TopK_}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({M_, TopK_}).with_dtype<fp32_t>().with_device(device).verify(topk_weights);
    TensorMatcher({M_, N_}).with_dtype<bf16_t>().with_device(device).verify(out);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());
    const uint32_t N = static_cast<uint32_t>(N_.unwrap());
    const uint32_t topk = static_cast<uint32_t>(TopK_.unwrap());
    RuntimeCheck(K == 640 && topk == 10, "specialized for K=640, topk=10");
    RuntimeCheck(N % 64 == 0, "N must be multiple of 64");

    const MoeW4A16W2Params params{
        .inter = static_cast<const __nv_bfloat16*>(inter.data_ptr()),
        .w2 = static_cast<const int32_t*>(w2.data_ptr()),
        .w2_scale = static_cast<const uint8_t*>(w2_scale.data_ptr()),
        .w2_gscale = static_cast<const __nv_bfloat16*>(w2_gscale.data_ptr()),
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .topk_weights = static_cast<const float*>(topk_weights.data_ptr()),
        .shared_out = nullptr,
        .x = nullptr,
        .shared_gate_w = nullptr,
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .meta = nullptr,
        .M = M, .K = K, .N = N, .topk = topk,
    };

    const auto dev = device.unwrap();
    if (mode == 21) {
      LaunchKernel(dim3(M, (N >> 6) * 4), 320, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_nosmem_v9_kernel<640, 10, 4, 320, false, kUsePDL, 2, false, true, kEnableVT>, params);
    } else if (mode == 23) {
      LaunchKernel(dim3(M, (N >> 6) * 8), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_nosmem_v9_kernel<640, 10, 8, 160, false, kUsePDL, 1, false, true, kEnableVT>, params);
    } else if (mode == 14) {
      LaunchKernel(dim3((N >> 6) * 4, M), 320, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_nosmem_v9_kernel<640, 10, 4, 320, false, kUsePDL, 1, true, false, kEnableVT>, params);
    } else if (mode == 15) {
      if (M == 1) {
        LaunchKernel(dim3((N >> 6) * 4, M), 320, dev).enable_pdl(kUsePDL)(
            moe_w4a16_w2_nosmem_v9_kernel<640, 10, 4, 320, false, kUsePDL, 2, true, false, kEnableVT>, params);
      } else {
        LaunchKernel(dim3((N >> 6) * 4, M), 320, dev).enable_pdl(kUsePDL)(
            moe_w4a16_w2_nosmem_v9_kernel<640, 10, 4, 320, false, kUsePDL, 2, false, false, kEnableVT>, params);
      }
    } else if (mode == 24) {
      LaunchKernel(dim3((N >> 6) * 4, M), 320, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_nosmem_v9_kernel<640, 10, 4, 320, false, kUsePDL, 4, true, false, kEnableVT>, params);
    } else if (mode == 25) {
      LaunchKernel(dim3((N >> 6) * 4, M), 320, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_nosmem_v9_kernel<640, 10, 4, 320, false, kUsePDL, 5, true, false, kEnableVT>, params);
    } else if (mode == 26) {
      LaunchKernel(dim3((N >> 6) * 4, M), 320, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_nosmem_v9_kernel<640, 10, 4, 320, false, kUsePDL, 10, true, false, kEnableVT>, params);
    } else if (mode == 16) {
      if (M == 1) {
        LaunchKernel(dim3((N >> 6) * 8, M), 160, dev).enable_pdl(kUsePDL)(
            moe_w4a16_w2_nosmem_v9_kernel<640, 10, 8, 160, false, kUsePDL, 1, true, false, kEnableVT>, params);
      } else {
        LaunchKernel(dim3((N >> 6) * 8, M), 160, dev).enable_pdl(kUsePDL)(
            moe_w4a16_w2_nosmem_v9_kernel<640, 10, 8, 160, false, kUsePDL, 1, false, false, kEnableVT>, params);
      }
    } else if (mode == 17) {
      LaunchKernel(dim3((N >> 6) * 8, M), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_nosmem_v9_kernel<640, 10, 8, 160, false, kUsePDL, 2, true, false, kEnableVT>, params);
    } else if (mode == 6) {
      // div=4 (160 CTAs), 320 threads, 1-deep expert prefetch, FULL PDL
      LaunchKernel(dim3((N >> 6) * 4, M), 320, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_reduce_v3_kernel<640, 10, 4, 320, false, kUsePDL, 1, kEnableVT>, params);
    } else if (mode == 7) {
      // div=4 (160 CTAs), 320 threads, 2-deep expert prefetch, FULL PDL
      LaunchKernel(dim3((N >> 6) * 4, M), 320, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_reduce_v3_kernel<640, 10, 4, 320, false, kUsePDL, 2, kEnableVT>, params);
    } else if (mode == 8) {
      // div=8 (320 CTAs, all 188 SMs!), 160 threads (kKIters=1), 1-deep expert prefetch, FULL PDL
      LaunchKernel(dim3((N >> 6) * 8, M), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_reduce_v3_kernel<640, 10, 8, 160, false, kUsePDL, 1, kEnableVT>, params);
    } else if (mode == 9) {
      // div=8 (320 CTAs, all 188 SMs!), 160 threads (kKIters=1), 2-deep expert prefetch, FULL PDL
      LaunchKernel(dim3((N >> 6) * 8, M), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_reduce_v3_kernel<640, 10, 8, 160, false, kUsePDL, 2, kEnableVT>, params);
    } else if (mode == 1) {
      // div=4 (160 CTAs), 320 threads, baseline (no prefetch)
      LaunchKernel(dim3((N >> 6) * 4, M), 320, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_reduce_v3_kernel<640, 10, 4, 320, false, kUsePDL, 0, kEnableVT>, params);
    } else if (mode == 2) {
      // div=8 (320 CTAs), 160 threads, baseline (no prefetch)
      LaunchKernel(dim3((N >> 6) * 8, M), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_reduce_v3_kernel<640, 10, 8, 160, false, kUsePDL, 0, kEnableVT>, params);
    } else {
      // div=4 (160 CTAs), 160 threads, baseline (no prefetch)
      LaunchKernel(dim3((N >> 6) * 4, M), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_reduce_v3_kernel<640, 10, 4, 160, false, kUsePDL, 0, kEnableVT>, params);
    }
  }


  template <bool kFuseSG>
  static void launch_w2_grouped_impl(
      const MoeW4A16W2Params& params,
      uint32_t M,
      uint32_t N,
      int64_t mode,
      DLDevice dev) {
    using namespace host;
    const bool div8 = (mode == 19);
    auto dispatch_m = [&](auto m_tag) {
      constexpr int kM = decltype(m_tag)::value;
      if (div8) {
        LaunchKernel(dim3((N >> 6) * 8, 1), 160, dev).enable_pdl(kUsePDL)(
            moe_w4a16_w2_grouped_v12_kernel<640, kM, 8, 160, kFuseSG, kUsePDL>, params);
      } else {
        LaunchKernel(dim3((N >> 6) * 4, 1), 320, dev).enable_pdl(kUsePDL)(
            moe_w4a16_w2_grouped_v12_kernel<640, kM, 4, 320, kFuseSG, kUsePDL>, params);
      }
    };
    switch (M) {
      case 2: dispatch_m(std::integral_constant<int, 2>{}); break;
      case 3: dispatch_m(std::integral_constant<int, 3>{}); break;
      case 4: dispatch_m(std::integral_constant<int, 4>{}); break;
      case 5: dispatch_m(std::integral_constant<int, 5>{}); break;
      case 6: dispatch_m(std::integral_constant<int, 6>{}); break;
      case 7: dispatch_m(std::integral_constant<int, 7>{}); break;
      case 8: dispatch_m(std::integral_constant<int, 8>{}); break;
      default: RuntimeCheck(false, "w2_grouped supports M in 2..8");
    }
  }

  static void run_w2_grouped(
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w2_scale,
      const tvm::ffi::TensorView w2_gscale,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView meta_buf,
      const tvm::ffi::TensorView out,
      int64_t mode) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto TopK_ = SymbolicSize{"TopK"};
    auto K_ = SymbolicSize{"K"};
    auto E_ = SymbolicSize{"E"};
    auto Kt_ = SymbolicSize{"Kt"};
    auto N2_ = SymbolicSize{"N2"};
    auto N_ = SymbolicSize{"N"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, TopK_, K_}).with_dtype<bf16_t>().with_device(device).verify(inter);
    TensorMatcher({E_, Kt_, N2_}).with_dtype<int32_t>().with_device(device).verify(w2);
    TensorMatcher({E_, Kt_, N_}).with_dtype<uint8_t>().with_device(device).verify(w2_scale);
    TensorMatcher({E_}).with_dtype<bf16_t>().with_device(device).verify(w2_gscale);
    TensorMatcher({M_, TopK_}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({M_, TopK_}).with_dtype<fp32_t>().with_device(device).verify(topk_weights);
    TensorMatcher({M_, N_}).with_dtype<bf16_t>().with_device(device).verify(out);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());
    const uint32_t N = static_cast<uint32_t>(N_.unwrap());
    const uint32_t topk = static_cast<uint32_t>(TopK_.unwrap());
    RuntimeCheck(K == 640 && topk == 10 && N % 64 == 0, "specialized for K=640, topk=10, N%64==0");

    const MoeW4A16W2Params params{
        .inter = static_cast<const __nv_bfloat16*>(inter.data_ptr()),
        .w2 = static_cast<const int32_t*>(w2.data_ptr()),
        .w2_scale = static_cast<const uint8_t*>(w2_scale.data_ptr()),
        .w2_gscale = static_cast<const __nv_bfloat16*>(w2_gscale.data_ptr()),
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .topk_weights = static_cast<const float*>(topk_weights.data_ptr()),
        .shared_out = nullptr,
        .x = nullptr,
        .shared_gate_w = nullptr,
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .meta = static_cast<const MoeGroupMeta*>(meta_buf.data_ptr()),
        .M = M, .K = K, .N = N, .topk = topk,
    };
    launch_w2_grouped_impl<false>(params, M, N, mode, device.unwrap());
  }

  static void run_w2_grouped_shared_gate(
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w2_scale,
      const tvm::ffi::TensorView w2_gscale,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView shared_out,
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView shared_gate_w,
      const tvm::ffi::TensorView meta_buf,
      const tvm::ffi::TensorView out,
      int64_t mode) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto TopK_ = SymbolicSize{"TopK"};
    auto K_ = SymbolicSize{"K"};
    auto E_ = SymbolicSize{"E"};
    auto Kt_ = SymbolicSize{"Kt"};
    auto N2_ = SymbolicSize{"N2"};
    auto N_ = SymbolicSize{"N"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, TopK_, K_}).with_dtype<bf16_t>().with_device(device).verify(inter);
    TensorMatcher({E_, Kt_, N2_}).with_dtype<int32_t>().with_device(device).verify(w2);
    TensorMatcher({E_, Kt_, N_}).with_dtype<uint8_t>().with_device(device).verify(w2_scale);
    TensorMatcher({E_}).with_dtype<bf16_t>().with_device(device).verify(w2_gscale);
    TensorMatcher({M_, TopK_}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({M_, TopK_}).with_dtype<fp32_t>().with_device(device).verify(topk_weights);
    TensorMatcher({M_, N_}).with_dtype<bf16_t>().with_device(device).verify(shared_out).verify(x).verify(out);
    TensorMatcher({N_}).with_dtype<bf16_t>().with_device(device).verify(shared_gate_w);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());
    const uint32_t N = static_cast<uint32_t>(N_.unwrap());
    const uint32_t topk = static_cast<uint32_t>(TopK_.unwrap());
    RuntimeCheck(K == 640 && topk == 10 && N % 64 == 0, "specialized for K=640, topk=10, N%64==0");

    const MoeW4A16W2Params params{
        .inter = static_cast<const __nv_bfloat16*>(inter.data_ptr()),
        .w2 = static_cast<const int32_t*>(w2.data_ptr()),
        .w2_scale = static_cast<const uint8_t*>(w2_scale.data_ptr()),
        .w2_gscale = static_cast<const __nv_bfloat16*>(w2_gscale.data_ptr()),
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .topk_weights = static_cast<const float*>(topk_weights.data_ptr()),
        .shared_out = static_cast<const __nv_bfloat16*>(shared_out.data_ptr()),
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .shared_gate_w = static_cast<const __nv_bfloat16*>(shared_gate_w.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .meta = static_cast<const MoeGroupMeta*>(meta_buf.data_ptr()),
        .M = M, .K = K, .N = N, .topk = topk,
    };
    launch_w2_grouped_impl<true>(params, M, N, mode, device.unwrap());
  }

  static void run_w2_reduce_shared_gate(
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w2_scale,
      const tvm::ffi::TensorView w2_gscale,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView shared_out,
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView shared_gate_w,
      const tvm::ffi::TensorView out,
      int64_t mode) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto TopK_ = SymbolicSize{"TopK"};
    auto K_ = SymbolicSize{"K"};
    auto E_ = SymbolicSize{"E"};
    auto Kt_ = SymbolicSize{"Kt"};
    auto N2_ = SymbolicSize{"N2"};
    auto N_ = SymbolicSize{"N"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, TopK_, K_}).with_dtype<bf16_t>().with_device(device).verify(inter);
    TensorMatcher({E_, Kt_, N2_}).with_dtype<int32_t>().with_device(device).verify(w2);
    TensorMatcher({E_, Kt_, N_}).with_dtype<uint8_t>().with_device(device).verify(w2_scale);
    TensorMatcher({E_}).with_dtype<bf16_t>().with_device(device).verify(w2_gscale);
    TensorMatcher({M_, TopK_}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({M_, TopK_}).with_dtype<fp32_t>().with_device(device).verify(topk_weights);
    TensorMatcher({M_, N_}).with_dtype<bf16_t>().with_device(device).verify(shared_out).verify(x).verify(out);
    TensorMatcher({N_}).with_dtype<bf16_t>().with_device(device).verify(shared_gate_w);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());
    const uint32_t N = static_cast<uint32_t>(N_.unwrap());
    const uint32_t topk = static_cast<uint32_t>(TopK_.unwrap());
    RuntimeCheck(K == 640 && topk == 10, "specialized for K=640, topk=10");
    RuntimeCheck(N % 64 == 0, "N must be multiple of 64");

    const MoeW4A16W2Params params{
        .inter = static_cast<const __nv_bfloat16*>(inter.data_ptr()),
        .w2 = static_cast<const int32_t*>(w2.data_ptr()),
        .w2_scale = static_cast<const uint8_t*>(w2_scale.data_ptr()),
        .w2_gscale = static_cast<const __nv_bfloat16*>(w2_gscale.data_ptr()),
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .topk_weights = static_cast<const float*>(topk_weights.data_ptr()),
        .shared_out = static_cast<const __nv_bfloat16*>(shared_out.data_ptr()),
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .shared_gate_w = static_cast<const __nv_bfloat16*>(shared_gate_w.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .meta = nullptr,
        .M = M, .K = K, .N = N, .topk = topk,
    };

    const auto dev = device.unwrap();
    if (mode == 21) {
      LaunchKernel(dim3(M, (N >> 6) * 4), 320, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_nosmem_v9_kernel<640, 10, 4, 320, true, kUsePDL, 2, false, true, kEnableVT>, params);
    } else if (mode == 23) {
      LaunchKernel(dim3(M, (N >> 6) * 8), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_nosmem_v9_kernel<640, 10, 8, 160, true, kUsePDL, 1, false, true, kEnableVT>, params);
    } else if (mode == 14) {
      LaunchKernel(dim3((N >> 6) * 4, M), 320, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_nosmem_v9_kernel<640, 10, 4, 320, true, kUsePDL, 1, true, false, kEnableVT>, params);
    } else if (mode == 15) {
      if (M == 1) {
        LaunchKernel(dim3((N >> 6) * 4, M), 320, dev).enable_pdl(kUsePDL)(
            moe_w4a16_w2_nosmem_v9_kernel<640, 10, 4, 320, true, kUsePDL, 2, true, false, kEnableVT>, params);
      } else {
        LaunchKernel(dim3((N >> 6) * 4, M), 320, dev).enable_pdl(kUsePDL)(
            moe_w4a16_w2_nosmem_v9_kernel<640, 10, 4, 320, true, kUsePDL, 2, false, false, kEnableVT>, params);
      }
    } else if (mode == 24) {
      LaunchKernel(dim3((N >> 6) * 4, M), 320, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_nosmem_v9_kernel<640, 10, 4, 320, true, kUsePDL, 4, true, false, kEnableVT>, params);
    } else if (mode == 25) {
      LaunchKernel(dim3((N >> 6) * 4, M), 320, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_nosmem_v9_kernel<640, 10, 4, 320, true, kUsePDL, 5, true, false, kEnableVT>, params);
    } else if (mode == 26) {
      LaunchKernel(dim3((N >> 6) * 4, M), 320, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_nosmem_v9_kernel<640, 10, 4, 320, true, kUsePDL, 10, true, false, kEnableVT>, params);
    } else if (mode == 16) {
      if (M == 1) {
        LaunchKernel(dim3((N >> 6) * 8, M), 160, dev).enable_pdl(kUsePDL)(
            moe_w4a16_w2_nosmem_v9_kernel<640, 10, 8, 160, true, kUsePDL, 1, true, false, kEnableVT>, params);
      } else {
        LaunchKernel(dim3((N >> 6) * 8, M), 160, dev).enable_pdl(kUsePDL)(
            moe_w4a16_w2_nosmem_v9_kernel<640, 10, 8, 160, true, kUsePDL, 1, false, false, kEnableVT>, params);
      }
    } else if (mode == 17) {
      LaunchKernel(dim3((N >> 6) * 8, M), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_nosmem_v9_kernel<640, 10, 8, 160, true, kUsePDL, 2, true, false, kEnableVT>, params);
    } else if (mode == 6) {
      LaunchKernel(dim3((N >> 6) * 4, M), 320, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_reduce_v3_kernel<640, 10, 4, 320, true, kUsePDL, 1, kEnableVT>, params);
    } else if (mode == 7) {
      LaunchKernel(dim3((N >> 6) * 4, M), 320, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_reduce_v3_kernel<640, 10, 4, 320, true, kUsePDL, 2, kEnableVT>, params);
    } else if (mode == 8) {
      LaunchKernel(dim3((N >> 6) * 8, M), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_reduce_v3_kernel<640, 10, 8, 160, true, kUsePDL, 1, kEnableVT>, params);
    } else if (mode == 9) {
      LaunchKernel(dim3((N >> 6) * 8, M), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_reduce_v3_kernel<640, 10, 8, 160, true, kUsePDL, 2, kEnableVT>, params);
    } else if (mode == 1) {
      LaunchKernel(dim3((N >> 6) * 4, M), 320, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_reduce_v3_kernel<640, 10, 4, 320, true, kUsePDL, 0, kEnableVT>, params);
    } else if (mode == 2) {
      LaunchKernel(dim3((N >> 6) * 8, M), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_reduce_v3_kernel<640, 10, 8, 160, true, kUsePDL, 0, kEnableVT>, params);
    } else {
      LaunchKernel(dim3((N >> 6) * 4, M), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_reduce_v3_kernel<640, 10, 4, 160, true, kUsePDL, 0, kEnableVT>, params);
    }
  }

  static void run_w2_splitk(
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w2_scale,
      const tvm::ffi::TensorView w2_gscale,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView partials,
      const tvm::ffi::TensorView done,
      const tvm::ffi::TensorView out,
      int64_t mode) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto TopK_ = SymbolicSize{"TopK"};
    auto K_ = SymbolicSize{"K"};
    auto E_ = SymbolicSize{"E"};
    auto Kt_ = SymbolicSize{"Kt"};
    auto N2_ = SymbolicSize{"N2"};
    auto N_ = SymbolicSize{"N"};
    auto P0_ = SymbolicSize{"P0"};
    auto P1_ = SymbolicSize{"P1"};
    auto P2_ = SymbolicSize{"P2"};
    auto D0_ = SymbolicSize{"D0"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, TopK_, K_}).with_dtype<bf16_t>().with_device(device).verify(inter);
    TensorMatcher({E_, Kt_, N2_}).with_dtype<int32_t>().with_device(device).verify(w2);
    TensorMatcher({E_, Kt_, N_}).with_dtype<uint8_t>().with_device(device).verify(w2_scale);
    TensorMatcher({E_}).with_dtype<bf16_t>().with_device(device).verify(w2_gscale);
    TensorMatcher({M_, TopK_}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({M_, TopK_}).with_dtype<fp32_t>().with_device(device).verify(topk_weights);
    TensorMatcher({P0_, P1_, P2_}).with_dtype<fp32_t>().with_device(device).verify(partials);
    TensorMatcher({D0_}).with_dtype<int32_t>().with_device(device).verify(done);
    TensorMatcher({M_, N_}).with_dtype<bf16_t>().with_device(device).verify(out);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());
    const uint32_t N = static_cast<uint32_t>(N_.unwrap());
    const uint32_t topk = static_cast<uint32_t>(TopK_.unwrap());
    const uint64_t p_cap = static_cast<uint64_t>(P0_.unwrap()) *
                           static_cast<uint64_t>(P1_.unwrap()) *
                           static_cast<uint64_t>(P2_.unwrap());
    const uint64_t d_cap = static_cast<uint64_t>(D0_.unwrap());
    RuntimeCheck(K == 640 && topk == 10, "specialized for K=640, topk=10");
    RuntimeCheck(N % 64 == 0, "N must be multiple of 64");
    RuntimeCheck(p_cap >= static_cast<uint64_t>(M) * 5 * N, "partials buffer too small");
    RuntimeCheck(d_cap >= static_cast<uint64_t>(M) * (N >> 6) * 4, "done buffer too small");

    const MoeW4A16W2SplitKParams params{
        .inter = static_cast<const __nv_bfloat16*>(inter.data_ptr()),
        .w2 = static_cast<const int32_t*>(w2.data_ptr()),
        .w2_scale = static_cast<const uint8_t*>(w2_scale.data_ptr()),
        .w2_gscale = static_cast<const __nv_bfloat16*>(w2_gscale.data_ptr()),
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .topk_weights = static_cast<const float*>(topk_weights.data_ptr()),
        .shared_out = nullptr,
        .x = nullptr,
        .shared_gate_w = nullptr,
        .partials = static_cast<float*>(partials.data_ptr()),
        .done = static_cast<int32_t*>(done.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .M = M, .K = K, .N = N, .topk = topk,
    };

    const auto dev = device.unwrap();
    if (mode == 3) {
      LaunchKernel(dim3((N >> 6) * 4, 5, M), 160, dev).enable_pdl(false)(
          moe_w4a16_w2_splitk_kernel<640, 10, 5, 4, 160, false, kEnableVT>, params);
    } else if (mode == 4) {
      LaunchKernel(dim3((N >> 6) * 4, 2, M), 320, dev).enable_pdl(false)(
          moe_w4a16_w2_splitk_kernel<640, 10, 2, 4, 320, false, kEnableVT>, params);
    } else if (mode == 5) {
      LaunchKernel(dim3((N >> 6) * 4, 5, M), 320, dev).enable_pdl(false)(
          moe_w4a16_w2_splitk_kernel<640, 10, 5, 4, 320, false, kEnableVT>, params);
    } else {
      RuntimeCheck(false, "unsupported splitk mode (expected 3, 4, or 5)");
    }
  }

  static void run_w2_splitk_shared_gate(
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w2_scale,
      const tvm::ffi::TensorView w2_gscale,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView shared_out,
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView shared_gate_w,
      const tvm::ffi::TensorView partials,
      const tvm::ffi::TensorView done,
      const tvm::ffi::TensorView out,
      int64_t mode) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto TopK_ = SymbolicSize{"TopK"};
    auto K_ = SymbolicSize{"K"};
    auto E_ = SymbolicSize{"E"};
    auto Kt_ = SymbolicSize{"Kt"};
    auto N2_ = SymbolicSize{"N2"};
    auto N_ = SymbolicSize{"N"};
    auto P0_ = SymbolicSize{"P0"};
    auto P1_ = SymbolicSize{"P1"};
    auto P2_ = SymbolicSize{"P2"};
    auto D0_ = SymbolicSize{"D0"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, TopK_, K_}).with_dtype<bf16_t>().with_device(device).verify(inter);
    TensorMatcher({E_, Kt_, N2_}).with_dtype<int32_t>().with_device(device).verify(w2);
    TensorMatcher({E_, Kt_, N_}).with_dtype<uint8_t>().with_device(device).verify(w2_scale);
    TensorMatcher({E_}).with_dtype<bf16_t>().with_device(device).verify(w2_gscale);
    TensorMatcher({M_, TopK_}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({M_, TopK_}).with_dtype<fp32_t>().with_device(device).verify(topk_weights);
    TensorMatcher({M_, N_}).with_dtype<bf16_t>().with_device(device).verify(shared_out).verify(x).verify(out);
    TensorMatcher({N_}).with_dtype<bf16_t>().with_device(device).verify(shared_gate_w);
    TensorMatcher({P0_, P1_, P2_}).with_dtype<fp32_t>().with_device(device).verify(partials);
    TensorMatcher({D0_}).with_dtype<int32_t>().with_device(device).verify(done);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());
    const uint32_t N = static_cast<uint32_t>(N_.unwrap());
    const uint32_t topk = static_cast<uint32_t>(TopK_.unwrap());
    const uint64_t p_cap = static_cast<uint64_t>(P0_.unwrap()) *
                           static_cast<uint64_t>(P1_.unwrap()) *
                           static_cast<uint64_t>(P2_.unwrap());
    const uint64_t d_cap = static_cast<uint64_t>(D0_.unwrap());
    RuntimeCheck(K == 640 && topk == 10, "specialized for K=640, topk=10");
    RuntimeCheck(N % 64 == 0, "N must be multiple of 64");
    RuntimeCheck(p_cap >= static_cast<uint64_t>(M) * 5 * N, "partials buffer too small");
    RuntimeCheck(d_cap >= static_cast<uint64_t>(M) * (N >> 6) * 4, "done buffer too small");

    const MoeW4A16W2SplitKParams params{
        .inter = static_cast<const __nv_bfloat16*>(inter.data_ptr()),
        .w2 = static_cast<const int32_t*>(w2.data_ptr()),
        .w2_scale = static_cast<const uint8_t*>(w2_scale.data_ptr()),
        .w2_gscale = static_cast<const __nv_bfloat16*>(w2_gscale.data_ptr()),
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .topk_weights = static_cast<const float*>(topk_weights.data_ptr()),
        .shared_out = static_cast<const __nv_bfloat16*>(shared_out.data_ptr()),
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .shared_gate_w = static_cast<const __nv_bfloat16*>(shared_gate_w.data_ptr()),
        .partials = static_cast<float*>(partials.data_ptr()),
        .done = static_cast<int32_t*>(done.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .M = M, .K = K, .N = N, .topk = topk,
    };

    const auto dev = device.unwrap();
    if (mode == 3) {
      LaunchKernel(dim3((N >> 6) * 4, 5, M), 160, dev).enable_pdl(false)(
          moe_w4a16_w2_splitk_kernel<640, 10, 5, 4, 160, true, kEnableVT>, params);
    } else if (mode == 4) {
      LaunchKernel(dim3((N >> 6) * 4, 2, M), 320, dev).enable_pdl(false)(
          moe_w4a16_w2_splitk_kernel<640, 10, 2, 4, 320, true, kEnableVT>, params);
    } else if (mode == 5) {
      LaunchKernel(dim3((N >> 6) * 4, 5, M), 320, dev).enable_pdl(false)(
          moe_w4a16_w2_splitk_kernel<640, 10, 5, 4, 320, true, kEnableVT>, params);
    } else {
      RuntimeCheck(false, "unsupported splitk mode (expected 3, 4, or 5)");
    }
  }

  static void run_w2_twostage(
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w2_scale,
      const tvm::ffi::TensorView w2_gscale,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView partials,
      const tvm::ffi::TensorView out,
      int64_t mode) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto TopK_ = SymbolicSize{"TopK"};
    auto K_ = SymbolicSize{"K"};
    auto E_ = SymbolicSize{"E"};
    auto Kt_ = SymbolicSize{"Kt"};
    auto N2_ = SymbolicSize{"N2"};
    auto N_ = SymbolicSize{"N"};
    auto P0_ = SymbolicSize{"P0"};
    auto P1_ = SymbolicSize{"P1"};
    auto P2_ = SymbolicSize{"P2"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, TopK_, K_}).with_dtype<bf16_t>().with_device(device).verify(inter);
    TensorMatcher({E_, Kt_, N2_}).with_dtype<int32_t>().with_device(device).verify(w2);
    TensorMatcher({E_, Kt_, N_}).with_dtype<uint8_t>().with_device(device).verify(w2_scale);
    TensorMatcher({E_}).with_dtype<bf16_t>().with_device(device).verify(w2_gscale);
    TensorMatcher({M_, TopK_}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({M_, TopK_}).with_dtype<fp32_t>().with_device(device).verify(topk_weights);
    TensorMatcher({P0_, P1_, P2_}).with_dtype<fp32_t>().with_device(device).verify(partials);
    TensorMatcher({M_, N_}).with_dtype<bf16_t>().with_device(device).verify(out);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());
    const uint32_t N = static_cast<uint32_t>(N_.unwrap());
    const uint32_t topk = static_cast<uint32_t>(TopK_.unwrap());
    const uint64_t p_cap = static_cast<uint64_t>(P0_.unwrap()) *
                           static_cast<uint64_t>(P1_.unwrap()) *
                           static_cast<uint64_t>(P2_.unwrap());
    RuntimeCheck(K == 640 && topk == 10, "specialized for K=640, topk=10");
    RuntimeCheck(N % 64 == 0, "N must be multiple of 64");
    RuntimeCheck(p_cap >= static_cast<uint64_t>(M) * 10 * N, "partials buffer too small");

    const MoeW4A16W2SplitKParams params{
        .inter = static_cast<const __nv_bfloat16*>(inter.data_ptr()),
        .w2 = static_cast<const int32_t*>(w2.data_ptr()),
        .w2_scale = static_cast<const uint8_t*>(w2_scale.data_ptr()),
        .w2_gscale = static_cast<const __nv_bfloat16*>(w2_gscale.data_ptr()),
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .topk_weights = static_cast<const float*>(topk_weights.data_ptr()),
        .shared_out = nullptr,
        .x = nullptr,
        .shared_gate_w = nullptr,
        .partials = static_cast<float*>(partials.data_ptr()),
        .done = nullptr,
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .M = M, .K = K, .N = N, .topk = topk,
    };

    const auto dev = device.unwrap();
    if (mode == 10) {
      LaunchKernel(dim3((N >> 6) * 4, M * 10), 320, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_part_kernel<640, 10, 10, 320, kUsePDL, kEnableVT>, params);
      LaunchKernel(dim3(N >> 6, M), 64, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_epilogue_kernel<10, false, kUsePDL>, params);
    } else if (mode == 11) {
      LaunchKernel(dim3((N >> 6) * 4, M * 5), 320, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_part_kernel<640, 10, 5, 320, kUsePDL, kEnableVT>, params);
      LaunchKernel(dim3(N >> 6, M), 64, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_epilogue_kernel<5, false, kUsePDL>, params);
    } else if (mode == 12) {
      LaunchKernel(dim3((N >> 6) * 4, M * 10), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_part_kernel<640, 10, 10, 160, kUsePDL, kEnableVT>, params);
      LaunchKernel(dim3(N >> 6, M), 64, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_epilogue_kernel<10, false, kUsePDL>, params);
    } else {
      RuntimeCheck(false, "unsupported twostage mode (expected 10, 11, or 12)");
    }
  }

  static void run_w2_twostage_shared_gate(
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w2_scale,
      const tvm::ffi::TensorView w2_gscale,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView shared_out,
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView shared_gate_w,
      const tvm::ffi::TensorView partials,
      const tvm::ffi::TensorView out,
      int64_t mode) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto TopK_ = SymbolicSize{"TopK"};
    auto K_ = SymbolicSize{"K"};
    auto E_ = SymbolicSize{"E"};
    auto Kt_ = SymbolicSize{"Kt"};
    auto N2_ = SymbolicSize{"N2"};
    auto N_ = SymbolicSize{"N"};
    auto P0_ = SymbolicSize{"P0"};
    auto P1_ = SymbolicSize{"P1"};
    auto P2_ = SymbolicSize{"P2"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, TopK_, K_}).with_dtype<bf16_t>().with_device(device).verify(inter);
    TensorMatcher({E_, Kt_, N2_}).with_dtype<int32_t>().with_device(device).verify(w2);
    TensorMatcher({E_, Kt_, N_}).with_dtype<uint8_t>().with_device(device).verify(w2_scale);
    TensorMatcher({E_}).with_dtype<bf16_t>().with_device(device).verify(w2_gscale);
    TensorMatcher({M_, TopK_}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({M_, TopK_}).with_dtype<fp32_t>().with_device(device).verify(topk_weights);
    TensorMatcher({M_, N_}).with_dtype<bf16_t>().with_device(device).verify(shared_out).verify(x).verify(out);
    TensorMatcher({N_}).with_dtype<bf16_t>().with_device(device).verify(shared_gate_w);
    TensorMatcher({P0_, P1_, P2_}).with_dtype<fp32_t>().with_device(device).verify(partials);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());
    const uint32_t N = static_cast<uint32_t>(N_.unwrap());
    const uint32_t topk = static_cast<uint32_t>(TopK_.unwrap());
    const uint64_t p_cap = static_cast<uint64_t>(P0_.unwrap()) *
                           static_cast<uint64_t>(P1_.unwrap()) *
                           static_cast<uint64_t>(P2_.unwrap());
    RuntimeCheck(K == 640 && topk == 10, "specialized for K=640, topk=10");
    RuntimeCheck(N % 64 == 0, "N must be multiple of 64");
    RuntimeCheck(p_cap >= static_cast<uint64_t>(M) * 10 * N, "partials buffer too small");

    const MoeW4A16W2SplitKParams params{
        .inter = static_cast<const __nv_bfloat16*>(inter.data_ptr()),
        .w2 = static_cast<const int32_t*>(w2.data_ptr()),
        .w2_scale = static_cast<const uint8_t*>(w2_scale.data_ptr()),
        .w2_gscale = static_cast<const __nv_bfloat16*>(w2_gscale.data_ptr()),
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .topk_weights = static_cast<const float*>(topk_weights.data_ptr()),
        .shared_out = static_cast<const __nv_bfloat16*>(shared_out.data_ptr()),
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .shared_gate_w = static_cast<const __nv_bfloat16*>(shared_gate_w.data_ptr()),
        .partials = static_cast<float*>(partials.data_ptr()),
        .done = nullptr,
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .M = M, .K = K, .N = N, .topk = topk,
    };

    const auto dev = device.unwrap();
    if (mode == 10) {
      LaunchKernel(dim3((N >> 6) * 4, M * 10), 320, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_part_kernel<640, 10, 10, 320, kUsePDL, kEnableVT>, params);
      LaunchKernel(dim3(N >> 6, M), 64, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_epilogue_kernel<10, true, kUsePDL>, params);
    } else if (mode == 11) {
      LaunchKernel(dim3((N >> 6) * 4, M * 5), 320, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_part_kernel<640, 10, 5, 320, kUsePDL, kEnableVT>, params);
      LaunchKernel(dim3(N >> 6, M), 64, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_epilogue_kernel<5, true, kUsePDL>, params);
    } else if (mode == 12) {
      LaunchKernel(dim3((N >> 6) * 4, M * 10), 160, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_part_kernel<640, 10, 10, 160, kUsePDL, kEnableVT>, params);
      LaunchKernel(dim3(N >> 6, M), 64, dev).enable_pdl(kUsePDL)(
          moe_w4a16_w2_epilogue_kernel<10, true, kUsePDL>, params);
    } else {
      RuntimeCheck(false, "unsupported twostage mode (expected 10, 11, or 12)");
    }
  }
};

}  // namespace sglang
