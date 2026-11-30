#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace sglang {

struct QsaSparseGqaDecodeParams {
  const __nv_bfloat16* __restrict__ q;         // [B, 24, 256]
  const uint8_t* __restrict__ k_buf;           // [pool_slots, 2, 256] fp8_e4m3
  const uint8_t* __restrict__ v_buf;           // [pool_slots, 2, 256] fp8_e4m3
  const int32_t* __restrict__ req_to_token;    // [max_reqs, req_stride]
  const int32_t* __restrict__ req_indices;     // [B]
  const int32_t* __restrict__ block_indices;   // [B, 512] OR expanded [B, topk]
  const int32_t* __restrict__ query_positions; // [B]
  const int32_t* __restrict__ seq_lens;        // [B]
  const int32_t* __restrict__ comp_lens;       // [B]
  __nv_bfloat16* __restrict__ out;             // [B, 24, 256]
  float* __restrict__ partial_o;               // [B, 24, kMaxSplits, 256]
  float* __restrict__ partial_m;               // [B, 24, kMaxSplits]
  float* __restrict__ partial_l;               // [B, 24, kMaxSplits]
  uint32_t* __restrict__ done_cnt;             // [B * 24]
  float scale;
  uint32_t req_stride;
  uint32_t idx_stride;
  uint32_t topk;
  uint32_t block_topk;
  uint32_t compress_ratio;
};

__device__ __forceinline__ __half2 qsa_cvt_e4m3x2_to_f16x2(uint16_t raw2) {
  uint32_t out_u32;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out_u32) : "h"(raw2));
  return *reinterpret_cast<__half2*>(&out_u32);
}

__device__ __forceinline__ float qsa_half_warp_reduce_sum(float v, uint32_t mask = 0xffffffffu) {
  v += __shfl_xor_sync(mask, v, 8);
  v += __shfl_xor_sync(mask, v, 4);
  v += __shfl_xor_sync(mask, v, 2);
  v += __shfl_xor_sync(mask, v, 1);
  return v;
}

// V3: Half-warp (16 lanes x 16 dims = 256 dims!) 128-bit LDG.128 + 4-token block batching + __hfma2 Q.K!
// Grid = (B, 24, kMaxSplits=8) -> up to 192 CTAs at B=1 (fills 188 SMs!), 256 threads = 16 half-warps/CTA!
// - Every K and V load is a FULL 128-bit uint4 (16 FP8 bytes/lane x 16 lanes = 256 bytes/token = 2 cache lines)!
// - Each half-warp processes 4-token QSA blocks at a time: ONE block_indices read + ONE int4 req_to_token read
//   + 4 simultaneous K/V LDG.128 loads in flight (4x MLP hiding DRAM/L2 latency)!
// - ZERO __syncthreads() inside the token loop!
// - active_splits = 1 for total_toks <= 256 (ZERO global scratch / atomicAdd!), up to 8 for 2051 tokens!
template <int kMaxSplits, bool kUseBlockIndices, bool kUsePDL>
__global__ __launch_bounds__(256) void qsa_sparse_gqa_decode_v3_sm120_kernel(
    const QsaSparseGqaDecodeParams __grid_constant__ params) {
  using namespace device;
  constexpr int kDim = 256;
  constexpr int kHW = 16;  // 16 half-warps per 256-thread CTA!

  const uint32_t b = blockIdx.x;
  const uint32_t h_q = blockIdx.y;    // 0..23
  const uint32_t sp = blockIdx.z;     // 0..7
  const uint32_t h_kv = h_q / 12u;    // 0..1
  const uint32_t tid = threadIdx.x;   // 0..255
  const uint32_t hw = tid >> 4;       // 0..15 (half-warp ID)
  const uint32_t hl = tid & 15;       // 0..15 (16 dims per lane -> 16*16=256!)
  const uint32_t d_off = hl * 16;

  PDLWaitPrimary<kUsePDL>();

  const int32_t seq_len = params.seq_lens[b];
  if (seq_len <= 0) {
    if (sp == 0 && hw == 0) {
      uint4 z0 = make_uint4(0, 0, 0, 0);
      __nv_bfloat16* out_p = params.out + (static_cast<int64_t>(b) * 24 + h_q) * kDim + d_off;
      *reinterpret_cast<uint4*>(out_p + 0) = z0;
      *reinterpret_cast<uint4*>(out_p + 8) = z0;
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  int32_t total_toks = 0;
  bool direct_linear = false;
  int32_t tail_start = 0;
  int32_t valid_block_toks = 0;
  if constexpr (kUseBlockIndices) {
    const int32_t comp_len = params.comp_lens[b];
    const int32_t qpos = params.query_positions[b];
    const int32_t visible = (qpos + 1 < seq_len) ? (qpos + 1) : seq_len;
    if (comp_len <= static_cast<int32_t>(params.block_topk)) {
      direct_linear = true;
      total_toks = visible;
    } else {
      valid_block_toks = static_cast<int32_t>(params.block_topk * params.compress_ratio);
      const int32_t full_visible = qpos + 1;
      tail_start = (full_visible / static_cast<int32_t>(params.compress_ratio)) *
                   static_cast<int32_t>(params.compress_ratio);
      int32_t tail_cnt = full_visible - tail_start;
      if (tail_start + tail_cnt > seq_len) {
        tail_cnt = seq_len - tail_start;
        if (tail_cnt < 0) tail_cnt = 0;
      }
      if (tail_cnt > static_cast<int32_t>(params.compress_ratio) - 1) {
        tail_cnt = static_cast<int32_t>(params.compress_ratio) - 1;
      }
      total_toks = valid_block_toks + tail_cnt;
    }
  } else {
    total_toks = (seq_len < static_cast<int32_t>(params.topk))
                     ? seq_len
                     : static_cast<int32_t>(params.topk);
  }

  // Split by 4-token blocks! active_splits=1 for <= 256 tokens (zero atomic!), up to 8 for 2051 tokens!
  uint32_t active_splits = (static_cast<uint32_t>(total_toks) + 255u) >> 8;
  if (active_splits < 1u) active_splits = 1u;
  if (active_splits > static_cast<uint32_t>(kMaxSplits)) active_splits = static_cast<uint32_t>(kMaxSplits);

  if (sp >= active_splits) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const uint32_t total_groups = (static_cast<uint32_t>(total_toks) + 3u) >> 2;
  const uint32_t grps_per_split = (total_groups + active_splits - 1u) / active_splits;
  const uint32_t g_beg = sp * grps_per_split;
  uint32_t g_end = g_beg + grps_per_split;
  if (g_end > total_groups) g_end = total_groups;

  // Load 16 BF16 elements of Q into 8 __half2 registers (pre-scaled!)
  const __nv_bfloat16* q_p = params.q + (static_cast<int64_t>(b) * 24 + h_q) * kDim + d_off;
  const uint4 q0 = *reinterpret_cast<const uint4*>(q_p + 0);
  const uint4 q1 = *reinterpret_cast<const uint4*>(q_p + 8);
  const __nv_bfloat162* q0_2 = reinterpret_cast<const __nv_bfloat162*>(&q0);
  const __nv_bfloat162* q1_2 = reinterpret_cast<const __nv_bfloat162*>(&q1);
  __half2 rq[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f0 = __bfloat1622float2(q0_2[i]);
    float2 f1 = __bfloat1622float2(q1_2[i]);
    rq[i]     = __floats2half2_rn(f0.x * params.scale, f0.y * params.scale);
    rq[i + 4] = __floats2half2_rn(f1.x * params.scale, f1.y * params.scale);
  }

  const int32_t req = params.req_indices[b];
  const int32_t* __restrict__ req_row = params.req_to_token + static_cast<int64_t>(req) * params.req_stride;
  const int32_t* __restrict__ idx_row = params.block_indices + static_cast<int64_t>(b) * params.idx_stride;

  float m_val = -1e30f;
  float l_val = 0.0f;
  float ro[16] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

  // Process 4-token groups with 4 simultaneous LDG.128 K/V loads in flight!
  for (uint32_t g = g_beg + hw; g < g_end; g += kHW) {
    const uint32_t c_base = g << 2;
    int32_t slots[4] = {-1, -1, -1, -1};

    if constexpr (kUseBlockIndices) {
      if (direct_linear) {
        if (c_base + 4 <= static_cast<uint32_t>(total_toks)) {
          const int4 s4 = *reinterpret_cast<const int4*>(req_row + c_base);
          slots[0] = s4.x; slots[1] = s4.y; slots[2] = s4.z; slots[3] = s4.w;
        } else {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            if (static_cast<int32_t>(c_base + k) < total_toks) slots[k] = req_row[c_base + k];
          }
        }
      } else if (static_cast<int32_t>(c_base) < valid_block_toks) {
        const int32_t blk = idx_row[g];
        if (blk >= 0) {
          const int32_t p_base = blk << 2;
          if (p_base + 4 <= seq_len) {
            const int4 s4 = *reinterpret_cast<const int4*>(req_row + p_base);
            slots[0] = s4.x; slots[1] = s4.y; slots[2] = s4.z; slots[3] = s4.w;
          } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              if (p_base + k < seq_len) slots[k] = req_row[p_base + k];
            }
          }
        }
      } else {
        // Tail group (1..3 tokens)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          if (static_cast<int32_t>(c_base + k) < total_toks) {
            const int32_t pos = tail_start + static_cast<int32_t>(c_base + k - static_cast<uint32_t>(valid_block_toks));
            if (pos >= 0 && pos < seq_len) slots[k] = req_row[pos];
          }
        }
      }
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        if (static_cast<int32_t>(c_base + k) < total_toks) {
          const int32_t pos = idx_row[c_base + k];
          if (pos >= 0 && pos < seq_len) slots[k] = req_row[pos];
        }
      }
    }

    // Issue ALL 4 K+V coherent 128-bit loads up-front (no __ldg on freshly-written KV cache)
    uint4 kv_k[4], kv_v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (slots[k] >= 0) {
        const int64_t off = (static_cast<int64_t>(slots[k]) * 2 + h_kv) * kDim + d_off;
        kv_k[k] = *reinterpret_cast<const uint4*>(params.k_buf + off);
        kv_v[k] = *reinterpret_cast<const uint4*>(params.v_buf + off);
      }
    }

    // Compute Q.K via FP16x2 __hfma2 + exact FP32 online softmax + P.V!
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (slots[k] < 0) continue;
      const uint16_t* k16 = reinterpret_cast<const uint16_t*>(&kv_k[k]);
      __half2 s0 = __hmul2(rq[0], qsa_cvt_e4m3x2_to_f16x2(k16[0]));
      __half2 s1 = __hmul2(rq[1], qsa_cvt_e4m3x2_to_f16x2(k16[1]));
      s0 = __hfma2(rq[2], qsa_cvt_e4m3x2_to_f16x2(k16[2]), s0);
      s1 = __hfma2(rq[3], qsa_cvt_e4m3x2_to_f16x2(k16[3]), s1);
      s0 = __hfma2(rq[4], qsa_cvt_e4m3x2_to_f16x2(k16[4]), s0);
      s1 = __hfma2(rq[5], qsa_cvt_e4m3x2_to_f16x2(k16[5]), s1);
      s0 = __hfma2(rq[6], qsa_cvt_e4m3x2_to_f16x2(k16[6]), s0);
      s1 = __hfma2(rq[7], qsa_cvt_e4m3x2_to_f16x2(k16[7]), s1);
      float2 sf = __half22float2(__hadd2(s0, s1));
      const float score = qsa_half_warp_reduce_sum(sf.x + sf.y, (hw & 1u) ? 0xffff0000u : 0x0000ffffu);

      const float new_m = fmaxf(m_val, score);
      const float alpha = __expf(m_val - new_m);
      const float p = __expf(score - new_m);
      l_val = fmaf(l_val, alpha, p);
      m_val = new_m;

      const uint16_t* v16 = reinterpret_cast<const uint16_t*>(&kv_v[k]);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float2 vf = __half22float2(qsa_cvt_e4m3x2_to_f16x2(v16[i]));
        ro[2 * i + 0] = fmaf(ro[2 * i + 0], alpha, p * vf.x);
        ro[2 * i + 1] = fmaf(ro[2 * i + 1], alpha, p * vf.y);
      }
    }
  }

  // Reduce 16 half-warps inside this CTA via SMEM (16 * 256 * 4 = 16 KB)
  __shared__ float smem_m[kHW];
  __shared__ float smem_l[kHW];
  __shared__ float smem_o[kHW][kDim];

  if (hl == 0) {
    smem_m[hw] = m_val;
    smem_l[hw] = l_val;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    *reinterpret_cast<float4*>(&smem_o[hw][d_off + i * 4]) =
        make_float4(ro[i * 4 + 0], ro[i * 4 + 1], ro[i * 4 + 2], ro[i * 4 + 3]);
  }
  __syncthreads();

  if (hw == 0) {
    float cm = -1e30f;
    float cl = 0.0f;
    float co[16] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
#pragma unroll
    for (int w = 0; w < kHW; ++w) {
      const float wl = smem_l[w];
      if (wl <= 0.0f) continue;
      const float wm = smem_m[w];
      const float nm = fmaxf(cm, wm);
      const float a_old = __expf(cm - nm);
      const float a_new = __expf(wm - nm);
      cl = cl * a_old + wl * a_new;
      cm = nm;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 vv = *reinterpret_cast<const float4*>(&smem_o[w][d_off + i * 4]);
        co[i * 4 + 0] = co[i * 4 + 0] * a_old + vv.x * a_new;
        co[i * 4 + 1] = co[i * 4 + 1] * a_old + vv.y * a_new;
        co[i * 4 + 2] = co[i * 4 + 2] * a_old + vv.z * a_new;
        co[i * 4 + 3] = co[i * 4 + 3] * a_old + vv.w * a_new;
      }
    }

    auto store_out = [&](const float vals[16], float inv_l) {
      uint4 u0, u1;
      __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&u0);
      __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&u1);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        p0[i] = __floats2bfloat162_rn(vals[2 * i] * inv_l, vals[2 * i + 1] * inv_l);
        p1[i] = __floats2bfloat162_rn(vals[8 + 2 * i] * inv_l, vals[8 + 2 * i + 1] * inv_l);
      }
      __nv_bfloat16* out_p = params.out + (static_cast<int64_t>(b) * 24 + h_q) * kDim + d_off;
      *reinterpret_cast<uint4*>(out_p + 0) = u0;
      *reinterpret_cast<uint4*>(out_p + 8) = u1;
    };

    if (active_splits == 1u) {
      store_out(co, (cl > 0.0f) ? (1.0f / cl) : 0.0f);
      PDLTriggerSecondary<kUsePDL>();
      return;
    }

    const int64_t bhq = static_cast<int64_t>(b) * 24 + h_q;
    const int64_t sb = bhq * kMaxSplits + sp;
    float* po = params.partial_o + sb * kDim + d_off;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      *reinterpret_cast<float4*>(po + i * 4) =
          make_float4(co[i * 4 + 0], co[i * 4 + 1], co[i * 4 + 2], co[i * 4 + 3]);
    }
    if (hl == 0) {
      params.partial_m[sb] = cm;
      params.partial_l[sb] = cl;
    }
    __syncwarp(0x0000ffffu);

    uint32_t is_last_flag = 0u;
    if (hl == 0) {
      __threadfence();
      const uint32_t arrived = atomicAdd(&params.done_cnt[bhq], 1u) + 1u;
      is_last_flag = (arrived == active_splits) ? 1u : 0u;
    }
    is_last_flag = __shfl_sync(0x0000ffffu, is_last_flag, 0);

    if (is_last_flag) {
      float gm = -1e30f;
      float gl = 0.0f;
      float go[16] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
      for (uint32_t s = 0; s < active_splits; ++s) {
        const int64_t sidx = bhq * kMaxSplits + s;
        const float sl = params.partial_l[sidx];
        if (sl <= 0.0f) continue;
        const float sm = params.partial_m[sidx];
        const float nm = fmaxf(gm, sm);
        const float a_old = __expf(gm - nm);
        const float a_new = __expf(sm - nm);
        gl = gl * a_old + sl * a_new;
        gm = nm;
        const float* spo = params.partial_o + sidx * kDim + d_off;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float4 vv = *reinterpret_cast<const float4*>(spo + i * 4);
          go[i * 4 + 0] = go[i * 4 + 0] * a_old + vv.x * a_new;
          go[i * 4 + 1] = go[i * 4 + 1] * a_old + vv.y * a_new;
          go[i * 4 + 2] = go[i * 4 + 2] * a_old + vv.z * a_new;
          go[i * 4 + 3] = go[i * 4 + 3] * a_old + vv.w * a_new;
        }
      }
      store_out(go, (gl > 0.0f) ? (1.0f / gl) : 0.0f);
      __syncwarp(0x0000ffffu);
      if (hl == 0) {
        params.done_cnt[bhq] = 0u;
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct QsaSparseGqaDecodeSm120Kernel {
  static void run(
      const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k_buf,
      const tvm::ffi::TensorView v_buf,
      const tvm::ffi::TensorView req_to_token,
      const tvm::ffi::TensorView req_indices,
      const tvm::ffi::TensorView block_indices,
      const tvm::ffi::TensorView query_positions,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::TensorView comp_lens,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView partial_o,
      const tvm::ffi::TensorView partial_m,
      const tvm::ffi::TensorView partial_l,
      const tvm::ffi::TensorView done_cnt,
      double scale,
      int64_t use_block_indices,
      int64_t block_topk,
      int64_t compress_ratio) {
    using namespace host;
    const auto dev = q.device();
    const uint32_t batch = static_cast<uint32_t>(q.size(0));
    constexpr int kMaxSplits = 8;
    const QsaSparseGqaDecodeParams params{
        .q = static_cast<const __nv_bfloat16*>(q.data_ptr()),
        .k_buf = static_cast<const uint8_t*>(k_buf.data_ptr()),
        .v_buf = static_cast<const uint8_t*>(v_buf.data_ptr()),
        .req_to_token = static_cast<const int32_t*>(req_to_token.data_ptr()),
        .req_indices = static_cast<const int32_t*>(req_indices.data_ptr()),
        .block_indices = static_cast<const int32_t*>(block_indices.data_ptr()),
        .query_positions = static_cast<const int32_t*>(query_positions.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .comp_lens = static_cast<const int32_t*>(comp_lens.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .partial_o = static_cast<float*>(partial_o.data_ptr()),
        .partial_m = static_cast<float*>(partial_m.data_ptr()),
        .partial_l = static_cast<float*>(partial_l.data_ptr()),
        .done_cnt = static_cast<uint32_t*>(done_cnt.data_ptr()),
        .scale = static_cast<float>(scale),
        .req_stride = static_cast<uint32_t>(req_to_token.stride(0)),
        .idx_stride = static_cast<uint32_t>(block_indices.stride(0)),
        .topk = static_cast<uint32_t>(block_indices.size(1)),
        .block_topk = static_cast<uint32_t>(block_topk),
        .compress_ratio = static_cast<uint32_t>(compress_ratio),
    };
    const dim3 grid(batch, 24, kMaxSplits);
    if (use_block_indices) {
      LaunchKernel(grid, 256, dev).enable_pdl(kUsePDL)(
          qsa_sparse_gqa_decode_v3_sm120_kernel<kMaxSplits, true, kUsePDL>, params);
    } else {
      LaunchKernel(grid, 256, dev).enable_pdl(kUsePDL)(
          qsa_sparse_gqa_decode_v3_sm120_kernel<kMaxSplits, false, kUsePDL>, params);
    }
  }
};

}  // namespace sglang
