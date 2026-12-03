#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace sglang {

// ============================================================================
// Single-Launch Persistent Tensor-Core HyperConnection Kernel for SM120
// Shapes: HC = 4, HS = 2560, D = 10240, R = 320, M = 1..16 (target M = 2..16).
//
// Fused CN mode (kFuseCN == true):
//   Phase 0 (CTAs 0..4*M-1): combine residual + prev_alpha * block_output and
//            per-branch Gemma RMSNorm -> out_residual, out_normed.
//            Meanwhile CTAs 4*M..159 prefetch w_down into registers!
//   Barrier 0: CUDA-graph-safe uint64_t monotonic GPU-scope barrier (0 memsets).
//   Phase 1 (CTAs 0..159): 5 N-blocks (BLOCK_N=64) x 32 K-splits (K_SPLIT=320).
//            All 8 warps cooperatively stage x[M, 320] (BF16->FP16) into SMEM,
//            then run mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 with
//            16B streaming loads (L1::no_allocate, L2::evict_first) of w_down.
//            Deterministic fixed-order last-split reduction computes SiLU -> t_buf.
//           (CTAs 160..163, when kFuseInject): 4 K-splits (K=2560/CTA) compute
//            exact FP32 inject dot products -> alpha_out[M, 4].
//   Barrier 1: uint64_t monotonic barrier; CTAs 0..159 prefetch all 5 chunks of
//            w_up + up_scale into registers BEFORE spinning so w_up DRAM latency
//            overlaps the tail of Phase 1 and Barrier 1!
//   Phase 2 (CTAs 0..159): 160 CTAs x 16 cols j (4 branches x 16 = 64 rows/CTA).
//            Loads t_buf[M, 320] into SMEM once, runs mma.sync.m16n8k16 on w_up,
//            applies up_scale + sigmoid + coalesced BF16x2 x load + branch mean -> out.
//
// Standalone mode (kFuseCN == false):
//   Skips Phase 0 and Barrier 0 completely (1 global barrier total), preloading
//   all 160 CTAs' w_down before PDLWaitPrimary!
// ============================================================================

struct HcCnDownUpTcParams {
  // Combine + norm inputs/outputs (valid when kFuseCN == true; nullptr otherwise)
  const __nv_bfloat16* __restrict__ block_output;   // [M, 2560] bf16
  const __nv_bfloat16* __restrict__ residual;       // [M, 10240] bf16
  const float* __restrict__ prev_alpha;             // [M, 4] fp32
  const __nv_bfloat16* __restrict__ norm_weight;    // [10240] bf16 (Gemma 1 + w)
  __nv_bfloat16* __restrict__ out_residual;         // [M, 10240] bf16
  __nv_bfloat16* __restrict__ out_normed;           // [M, 10240] bf16

  // Standalone mix input (valid when kFuseCN == false; nullptr otherwise)
  const __nv_bfloat16* __restrict__ x_in;           // [M, 10240] bf16

  // Mix weights and outputs
  const uint8_t* __restrict__ w_down;               // [320, 10240] fp8 e4m3
  const float* __restrict__ down_scale;             // [320] fp32
  const uint8_t* __restrict__ w_up;                 // [10240, 320] fp8 e4m3
  const float* __restrict__ up_scale;               // [10240] fp32
  const __nv_bfloat16* __restrict__ inject_weight;  // [4, 10240] bf16 or nullptr
  float* __restrict__ alpha_out;                    // [M, 4] fp32 or nullptr
  __nv_bfloat16* __restrict__ out;                  // [M, 2560] bf16

  // Fixed-size per-device L2-resident scratch
  __half* __restrict__ t_buf;                       // [16, 320] fp16
  float* __restrict__ partials_buf;                 // [5, 32, 16, 64] fp32
  float* __restrict__ inject_partials_buf;          // [4, 16, 4] fp32
  uint64_t* barrier_state;                          // [16] u64: 0=gen, 1=b0, 2=b1, 3..7=done_down, 8=done_inj

  float eps;
  uint32_t M;
};

// Streamed (read-once) 16B weight load: L1::no_allocate + L2::evict_first
// keeps x / partials / t_buf hot in SM120's L2 while streaming 6.7 MB weights.
SGL_DEVICE uint4 hc_tc_ld_stream_u4(const void* p) {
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

SGL_DEVICE uint4 hc_tc_ld_cg_u4(const void* p) {
  uint4 r;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p)
               : "memory");
  return r;
}

SGL_DEVICE uint32_t hc_tc_ld_cg_u32(const void* p) {
  uint32_t r;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(r) : "l"(p) : "memory");
  return r;
}

SGL_DEVICE float hc_tc_ld_cg_f32(const float* p) {
  float r;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p) : "memory");
  return r;
}

SGL_DEVICE uint64_t hc_tc_ld_acq_u64(const uint64_t* p) {
  unsigned long long v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return static_cast<uint64_t>(v);
}

SGL_DEVICE void hc_tc_st_rel_u64(uint64_t* p, uint64_t val) {
  unsigned long long v = static_cast<unsigned long long>(val);
  asm volatile("st.release.gpu.global.u64 [%0], %1;" : : "l"(p), "l"(v) : "memory");
}

SGL_DEVICE uint64_t hc_tc_atom_add_acq_rel_u64(uint64_t* p, uint64_t val) {
  unsigned long long old;
  unsigned long long v = static_cast<unsigned long long>(val);
  asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], %2;"
               : "=l"(old)
               : "l"(p), "l"(v)
               : "memory");
  return static_cast<uint64_t>(old);
}

SGL_DEVICE uint32_t hc_tc_cvt_e4m3x2_to_f16x2_u32(uint16_t raw) {
  uint32_t out_bits;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out_bits) : "h"(raw));
  return out_bits;
}

SGL_DEVICE void hc_tc_mma_m16n8k16_f16f32(
    float (&d)[4],
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Prefetch all 5 streaming 16B FP8 chunks (80B/lane = 8 rows x 320 cols/warp) of w_down.
SGL_DEVICE void hc_tc_prefetch_w_down(
    const uint8_t* __restrict__ w_down,
    uint32_t bid,
    uint32_t warp_id,
    uint32_t g_lane,
    uint32_t t_lane,
    uint4 (&wv)[5]) {
  const uint32_t nb = bid >> 5;
  const uint32_t split = bid & 31u;
  const uint32_t row = nb * 64u + warp_id * 8u + g_lane;
  const uint8_t* w_row = w_down + static_cast<int64_t>(row) * 10240 + static_cast<int64_t>(split) * 320;
#pragma unroll
  for (uint32_t c = 0; c < 5; ++c) {
    wv[c] = hc_tc_ld_stream_u4(w_row + (c * 4u + t_lane) * 16u);
  }
}

// Prefetch all 5 streaming 16B FP8 chunks (80B/lane = 8 rows x 320 cols/warp) of w_up.
SGL_DEVICE void hc_tc_prefetch_w_up(
    const uint8_t* __restrict__ w_up,
    uint32_t bid,
    uint32_t warp_id,
    uint32_t g_lane,
    uint32_t t_lane,
    uint4 (&wv)[5]) {
  const uint32_t b = warp_id >> 1;
  const uint32_t j_half = warp_id & 1u;
  const uint32_t up_row = b * 2560u + bid * 16u + j_half * 8u + g_lane;
  const uint8_t* w_row = w_up + static_cast<int64_t>(up_row) * 320;
#pragma unroll
  for (uint32_t c = 0; c < 5; ++c) {
    wv[c] = hc_tc_ld_stream_u4(w_row + (c * 4u + t_lane) * 16u);
  }
}

// Unpack a warp-coalesced 8x64 FP8 tile (16 bytes per lane: row=g_lane, k=16*t_lane..+15)
// into 4 consecutive mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 instructions
// using 4 __byte_perm + 4 __shfl_xor_sync and 0-bank-conflict SMEM A loads.
// smem_a stores packed fp16x2 pairs in uint32_t[16][164] (row stride 656B = 41*16B, 4 banks mod 32).
template <bool kMLe8>
SGL_DEVICE void hc_tc_mma_fp8_chunk64(
    float (&acc)[4],
    const uint32_t (&smem_a)[16][164],
    const uint4 wv,
    uint32_t k_chunk_base,
    uint32_t g_lane,
    uint32_t t_lane) {
  uint32_t u0 = __byte_perm(wv.x, wv.z, 0x5410u);  // {b0, b1, b8,  b9}
  uint32_t u1 = __byte_perm(wv.x, wv.z, 0x7632u);  // {b2, b3, b10, b11}
  uint32_t u2 = __byte_perm(wv.y, wv.w, 0x5410u);  // {b4, b5, b12, b13}
  uint32_t u3 = __byte_perm(wv.y, wv.w, 0x7632u);  // {b6, b7, b14, b15}

  // 4x4 in-group transpose across t_lane = 0..3:
  // After transpose, lane t_lane holds u[ks] = {W[g_lane, k0+16*ks+2*t..+1], W[g_lane, k0+16*ks+8+2*t..+1]}.
  const uint32_t s1a = __shfl_xor_sync(0xffffffffu, (t_lane & 1u) ? u0 : u1, 1);
  if (t_lane & 1u) { u0 = s1a; } else { u1 = s1a; }
  const uint32_t s1b = __shfl_xor_sync(0xffffffffu, (t_lane & 1u) ? u2 : u3, 1);
  if (t_lane & 1u) { u2 = s1b; } else { u3 = s1b; }

  const uint32_t s2a = __shfl_xor_sync(0xffffffffu, (t_lane & 2u) ? u0 : u2, 2);
  if (t_lane & 2u) { u0 = s2a; } else { u2 = s2a; }
  const uint32_t s2b = __shfl_xor_sync(0xffffffffu, (t_lane & 2u) ? u1 : u3, 2);
  if (t_lane & 2u) { u1 = s2b; } else { u3 = s2b; }

  const uint32_t pk[4] = {u0, u1, u2, u3};
#pragma unroll
  for (uint32_t ks = 0; ks < 4; ++ks) {
    const uint32_t k0_h2 = (k_chunk_base >> 1) + ks * 8u;
    const uint32_t b0 = hc_tc_cvt_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(pk[ks] & 0xFFFFu));
    const uint32_t b1 = hc_tc_cvt_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(pk[ks] >> 16));
    const uint32_t a0 = smem_a[g_lane][k0_h2 + t_lane];
    const uint32_t a2 = smem_a[g_lane][k0_h2 + 4u + t_lane];
    uint32_t a1 = 0u;
    uint32_t a3 = 0u;
    if constexpr (!kMLe8) {
      a1 = smem_a[g_lane + 8u][k0_h2 + t_lane];
      a3 = smem_a[g_lane + 8u][k0_h2 + 4u + t_lane];
    }
    hc_tc_mma_m16n8k16_f16f32(acc, a0, a1, a2, a3, b0, b1);
  }
}

template <bool kMLe8, bool kFuseCN, bool kFuseInject, bool kUsePDL>
__global__ __launch_bounds__(256, 1) void hc_cn_down_up_tc_fp8_kernel(
    const HcCnDownUpTcParams __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t kHidden = 2560;
  constexpr uint32_t kRowSize = 10240;
  constexpr uint32_t kRank = 320;
  constexpr uint32_t kGrid = kFuseInject ? 164u : 160u;
  constexpr uint32_t kMPad = kMLe8 ? 8u : 16u;

  const uint32_t bid = blockIdx.x;
  const uint32_t tid = threadIdx.x;     // 0..255
  const uint32_t warp_id = tid >> 5;    // 0..7
  const uint32_t lane = tid & 31u;      // 0..31
  const uint32_t g_lane = lane >> 2;    // 0..7
  const uint32_t t_lane = lane & 3u;    // 0..3
  const uint32_t M = params.M;

  // Disjoint-phase SMEM union (16 KB, trivially constructible, 16B aligned)
  // + Phase 2 epilogue scratch (~4.6 KB) = ~21 KB/CTA (out of 100 KB on SM120).
  __shared__ union {
    alignas(16) uint32_t smem_a[16][164];  // 10,496 B (packed fp16x2, 16B-aligned rows, 0-bank-conflict)
    float smem_red[4][16][64];             // 16,384 B (last-split 32->4->1 reduction)
    float smem_inj[4][5][16];              //  1,280 B (inject 5-warp reduction)
    float smem_sq[8];                      //     32 B (Phase 0 8-warp RMSNorm reduction)
  } smem_u;
  __shared__ float smem_ep[4][16][18];  // 4,608 B (Phase 2 branch mean epilogue)
  __shared__ int s_last;

  // ==========================================================================
  // Pre-PDL static weight prefetches ONLY (never touch barrier_state or acts!)
  // ==========================================================================
  uint4 wv_down[5];
  uint4 nw0 = make_uint4(0, 0, 0, 0);
  uint4 nw1 = make_uint4(0, 0, 0, 0);
  uint4 iw_lo[4];
  uint4 iw_hi[4];

  if constexpr (kFuseCN) {
    if (bid < 4u * M) {
      const uint32_t b_p0 = bid & 3u;
      const int64_t nw_off = static_cast<int64_t>(b_p0) * kHidden + tid * 8u;
      nw0 = *reinterpret_cast<const uint4*>(params.norm_weight + nw_off);
      if (tid < 64u) {
        nw1 = *reinterpret_cast<const uint4*>(params.norm_weight + nw_off + 2048);
      }
    } else if (bid < 160u) {
      hc_tc_prefetch_w_down(params.w_down, bid, warp_id, g_lane, t_lane, wv_down);
    } else if constexpr (kFuseInject) {
      if (tid < 160u) {
        const uint32_t split_i = bid - 160u;
        const int64_t k_off = static_cast<int64_t>(split_i) * kHidden + static_cast<int64_t>(tid) * 16;
#pragma unroll
        for (uint32_t c = 0; c < 4; ++c) {
          const __nv_bfloat16* iwp = params.inject_weight + static_cast<int64_t>(c) * kRowSize + k_off;
          iw_lo[c] = hc_tc_ld_stream_u4(iwp);
          iw_hi[c] = hc_tc_ld_stream_u4(iwp + 8);
        }
      }
    }
  } else {
    if (bid < 160u) {
      hc_tc_prefetch_w_down(params.w_down, bid, warp_id, g_lane, t_lane, wv_down);
    } else if constexpr (kFuseInject) {
      if (tid < 160u) {
        const uint32_t split_i = bid - 160u;
        const int64_t k_off = static_cast<int64_t>(split_i) * kHidden + static_cast<int64_t>(tid) * 16;
#pragma unroll
        for (uint32_t c = 0; c < 4; ++c) {
          const __nv_bfloat16* iwp = params.inject_weight + static_cast<int64_t>(c) * kRowSize + k_off;
          iw_lo[c] = hc_tc_ld_stream_u4(iwp);
          iw_hi[c] = hc_tc_ld_stream_u4(iwp + 8);
        }
      }
    }
  }

  PDLWaitPrimary<kUsePDL>();

  // Only thread 0 reads the persistent monotonic generation counter (after PDLWaitPrimary!).
  uint64_t gen = 0;
  if (tid == 0) {
    gen = hc_tc_ld_acq_u64(&params.barrier_state[0]);
  }

  // ==========================================================================
  // Phase 0 (kFuseCN only): Combine + Per-Branch Gemma RMSNorm -> Barrier 0
  // ==========================================================================
  if constexpr (kFuseCN) {
    if (bid < 4u * M) {
      const uint32_t m_p0 = bid >> 2;
      const uint32_t b_p0 = bid & 3u;
      const float a = params.prev_alpha[m_p0 * 4u + b_p0];
      const int64_t r_base = static_cast<int64_t>(m_p0) * kRowSize + static_cast<int64_t>(b_p0) * kHidden;
      const int64_t y_base = static_cast<int64_t>(m_p0) * kHidden;
      const uint32_t col0 = tid * 8u;

      const uint4 r0_v = *reinterpret_cast<const uint4*>(params.residual + r_base + col0);
      const uint4 y0_v = *reinterpret_cast<const uint4*>(params.block_output + y_base + col0);
      const __nv_bfloat162* r0_2 = reinterpret_cast<const __nv_bfloat162*>(&r0_v);
      const __nv_bfloat162* y0_2 = reinterpret_cast<const __nv_bfloat162*>(&y0_v);

      uint4 out_r0, out_r1 = make_uint4(0, 0, 0, 0);
      __nv_bfloat162* or0_2 = reinterpret_cast<__nv_bfloat162*>(&out_r0);
      __nv_bfloat162* or1_2 = reinterpret_cast<__nv_bfloat162*>(&out_r1);

      float sq_sum = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 rf = __bfloat1622float2(r0_2[i]);
        const float2 yf = __bfloat1622float2(y0_2[i]);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(fmaf(a, yf.x, rf.x), fmaf(a, yf.y, rf.y));
        or0_2[i] = b2;
        const float2 bf = __bfloat1622float2(b2);
        sq_sum = fmaf(bf.x, bf.x, fmaf(bf.y, bf.y, sq_sum));
      }
      *reinterpret_cast<uint4*>(params.out_residual + r_base + col0) = out_r0;

      if (tid < 64u) {
        const uint32_t col1 = col0 + 2048u;
        const uint4 r1_v = *reinterpret_cast<const uint4*>(params.residual + r_base + col1);
        const uint4 y1_v = *reinterpret_cast<const uint4*>(params.block_output + y_base + col1);
        const __nv_bfloat162* r1_2 = reinterpret_cast<const __nv_bfloat162*>(&r1_v);
        const __nv_bfloat162* y1_2 = reinterpret_cast<const __nv_bfloat162*>(&y1_v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 rf = __bfloat1622float2(r1_2[i]);
          const float2 yf = __bfloat1622float2(y1_2[i]);
          const __nv_bfloat162 b2 = __floats2bfloat162_rn(fmaf(a, yf.x, rf.x), fmaf(a, yf.y, rf.y));
          or1_2[i] = b2;
          const float2 bf = __bfloat1622float2(b2);
          sq_sum = fmaf(bf.x, bf.x, fmaf(bf.y, bf.y, sq_sum));
        }
        *reinterpret_cast<uint4*>(params.out_residual + r_base + col1) = out_r1;
      }

      sq_sum = warp::reduce_sum(sq_sum);
      if (lane == 0) {
        smem_u.smem_sq[warp_id] = sq_sum;
      }
      __syncthreads();

      const float tot_sq =
          ((smem_u.smem_sq[0] + smem_u.smem_sq[1]) + (smem_u.smem_sq[2] + smem_u.smem_sq[3])) +
          ((smem_u.smem_sq[4] + smem_u.smem_sq[5]) + (smem_u.smem_sq[6] + smem_u.smem_sq[7]));
      const float inv_rms = rsqrtf(tot_sq * (1.0f / static_cast<float>(kHidden)) + params.eps);

      const __nv_bfloat162* nw0_2 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
      uint4 out_n0;
      __nv_bfloat162* on0_2 = reinterpret_cast<__nv_bfloat162*>(&out_n0);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 bf = __bfloat1622float2(or0_2[i]);
        const float2 wf = __bfloat1622float2(nw0_2[i]);
        on0_2[i] = __floats2bfloat162_rn(bf.x * inv_rms * (1.0f + wf.x), bf.y * inv_rms * (1.0f + wf.y));
      }
      *reinterpret_cast<uint4*>(params.out_normed + r_base + col0) = out_n0;

      if (tid < 64u) {
        const __nv_bfloat162* nw1_2 = reinterpret_cast<const __nv_bfloat162*>(&nw1);
        uint4 out_n1;
        __nv_bfloat162* on1_2 = reinterpret_cast<__nv_bfloat162*>(&out_n1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 bf = __bfloat1622float2(or1_2[i]);
          const float2 wf = __bfloat1622float2(nw1_2[i]);
          on1_2[i] = __floats2bfloat162_rn(bf.x * inv_rms * (1.0f + wf.x), bf.y * inv_rms * (1.0f + wf.y));
        }
        *reinterpret_cast<uint4*>(params.out_normed + r_base + col0 + 2048u) = out_n1;
      }

      __syncthreads();
      uint64_t b0_old = 0;
      if (tid == 0) {
        b0_old = hc_tc_atom_add_acq_rel_u64(&params.barrier_state[1], 1ULL);
      }
      // Overlap w_down streaming loads for Phase-0 CTAs with Barrier 0 wait!
      hc_tc_prefetch_w_down(params.w_down, bid, warp_id, g_lane, t_lane, wv_down);
      if (tid == 0) {
        const uint64_t target0 = (gen + 1ULL) * kGrid;
        if (b0_old + 1ULL < target0) {
          while (hc_tc_ld_acq_u64(&params.barrier_state[1]) < target0) {}
        }
      }
      __syncthreads();
    } else {
      if (tid == 0) {
        const uint64_t target0 = (gen + 1ULL) * kGrid;
        const uint64_t b0_old = hc_tc_atom_add_acq_rel_u64(&params.barrier_state[1], 1ULL);
        if (b0_old + 1ULL < target0) {
          while (hc_tc_ld_acq_u64(&params.barrier_state[1]) < target0) {}
        }
      }
      __syncthreads();
    }
  }

  const __nv_bfloat16* x_src = kFuseCN ? static_cast<const __nv_bfloat16*>(params.out_normed) : params.x_in;

  // ==========================================================================
  // Phase 1A (kFuseInject, CTAs 160..163): 4-split inject dot -> alpha_out
  // ==========================================================================
  if constexpr (kFuseInject) {
    if (bid >= 160u) {
      const uint32_t split_i = bid - 160u;
      const int64_t k_base = static_cast<int64_t>(split_i) * kHidden;
      if (tid < 160u) {
        const int64_t k_off = k_base + static_cast<int64_t>(tid) * 16;
        const __nv_bfloat162* w0a = reinterpret_cast<const __nv_bfloat162*>(&iw_lo[0]);
        const __nv_bfloat162* w0b = reinterpret_cast<const __nv_bfloat162*>(&iw_hi[0]);
        const __nv_bfloat162* w1a = reinterpret_cast<const __nv_bfloat162*>(&iw_lo[1]);
        const __nv_bfloat162* w1b = reinterpret_cast<const __nv_bfloat162*>(&iw_hi[1]);
        const __nv_bfloat162* w2a = reinterpret_cast<const __nv_bfloat162*>(&iw_lo[2]);
        const __nv_bfloat162* w2b = reinterpret_cast<const __nv_bfloat162*>(&iw_hi[2]);
        const __nv_bfloat162* w3a = reinterpret_cast<const __nv_bfloat162*>(&iw_lo[3]);
        const __nv_bfloat162* w3b = reinterpret_cast<const __nv_bfloat162*>(&iw_hi[3]);

        for (uint32_t m = 0; m < M; ++m) {
          const __nv_bfloat16* xp = x_src + static_cast<int64_t>(m) * kRowSize + k_off;
          const uint4 x_lo = hc_tc_ld_cg_u4(xp);
          const uint4 x_hi = hc_tc_ld_cg_u4(xp + 8);
          const __nv_bfloat162* xa = reinterpret_cast<const __nv_bfloat162*>(&x_lo);
          const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x_hi);
          float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 xf0 = __bfloat1622float2(xa[i]);
            const float2 xf1 = __bfloat1622float2(xb[i]);
            const float2 f0a = __bfloat1622float2(w0a[i]), f0b = __bfloat1622float2(w0b[i]);
            const float2 f1a = __bfloat1622float2(w1a[i]), f1b = __bfloat1622float2(w1b[i]);
            const float2 f2a = __bfloat1622float2(w2a[i]), f2b = __bfloat1622float2(w2b[i]);
            const float2 f3a = __bfloat1622float2(w3a[i]), f3b = __bfloat1622float2(w3b[i]);
            a0 = fmaf(xf0.x, f0a.x, fmaf(xf0.y, f0a.y, a0));
            a0 = fmaf(xf1.x, f0b.x, fmaf(xf1.y, f0b.y, a0));
            a1 = fmaf(xf0.x, f1a.x, fmaf(xf0.y, f1a.y, a1));
            a1 = fmaf(xf1.x, f1b.x, fmaf(xf1.y, f1b.y, a1));
            a2 = fmaf(xf0.x, f2a.x, fmaf(xf0.y, f2a.y, a2));
            a2 = fmaf(xf1.x, f2b.x, fmaf(xf1.y, f2b.y, a2));
            a3 = fmaf(xf0.x, f3a.x, fmaf(xf0.y, f3a.y, a3));
            a3 = fmaf(xf1.x, f3b.x, fmaf(xf1.y, f3b.y, a3));
          }
          a0 = warp::reduce_sum(a0);
          a1 = warp::reduce_sum(a1);
          a2 = warp::reduce_sum(a2);
          a3 = warp::reduce_sum(a3);
          if (lane == 0) {
            smem_u.smem_inj[0][warp_id][m] = a0;
            smem_u.smem_inj[1][warp_id][m] = a1;
            smem_u.smem_inj[2][warp_id][m] = a2;
            smem_u.smem_inj[3][warp_id][m] = a3;
          }
        }
      }
      __syncthreads();

      if (tid < M * 4u) {
        const uint32_t m = tid >> 2;
        const uint32_t c = tid & 3u;
        const float part =
            smem_u.smem_inj[c][0][m] + smem_u.smem_inj[c][1][m] + smem_u.smem_inj[c][2][m] +
            smem_u.smem_inj[c][3][m] + smem_u.smem_inj[c][4][m];
        params.inject_partials_buf[(split_i * 16u + m) * 4u + c] = part;
      }
      __syncthreads();

      if (tid == 0) {
        const uint64_t old_i = hc_tc_atom_add_acq_rel_u64(&params.barrier_state[8], 1ULL);
        s_last = (old_i + 1ULL == (gen + 1ULL) * 4ULL) ? 1 : 0;
      }
      __syncthreads();

      if (s_last) {
        if (tid < M * 4u) {
          const uint32_t m = tid >> 2;
          const uint32_t c = tid & 3u;
          const float tot =
              (hc_tc_ld_cg_f32(&params.inject_partials_buf[(0u * 16u + m) * 4u + c]) +
               hc_tc_ld_cg_f32(&params.inject_partials_buf[(1u * 16u + m) * 4u + c])) +
              (hc_tc_ld_cg_f32(&params.inject_partials_buf[(2u * 16u + m) * 4u + c]) +
               hc_tc_ld_cg_f32(&params.inject_partials_buf[(3u * 16u + m) * 4u + c]));
          params.alpha_out[m * 4u + c] = 2.0f / (1.0f + __expf(-tot * 0.25f));
        }
        __syncthreads();
      }

      // Arrive at Barrier 1 so CTAs 0..159 observe alpha_out and gen read completion, then exit.
      if (tid == 0) {
        hc_tc_atom_add_acq_rel_u64(&params.barrier_state[2], 1ULL);
      }
      return;
    }
  }

  // ==========================================================================
  // Phase 1B (CTAs 0..159): Tensor-Core Down Projection + Deterministic Split-K
  // ==========================================================================
  const uint32_t nb = bid >> 5;            // 0..4 (N-block of 64 rows)
  const uint32_t split = bid & 31u;        // 0..31 (K-split of 320 cols)
  const uint32_t k_split_base = split * 320u;

  // Cooperatively stage x[0..M-1, k_split_base..+319] (BF16 -> FP16) into smem_a.
  for (uint32_t idx = tid; idx < M * 40u; idx += 256u) {
    const uint32_t m = idx / 40u;
    const uint32_t k8 = idx - m * 40u;
    const uint4 xv = hc_tc_ld_cg_u4(x_src + static_cast<int64_t>(m) * kRowSize + k_split_base + k8 * 8u);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    uint4 xh_vec;
    __half2* xh = reinterpret_cast<__half2*>(&xh_vec);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      xh[i] = __float22half2_rn(__bfloat1622float2(xb[i]));
    }
    *reinterpret_cast<uint4*>(&smem_u.smem_a[m][k8 * 4u]) = xh_vec;
  }
  const uint32_t pad_vecs_down = (kMPad - M) * 40u;
  for (uint32_t idx = tid; idx < pad_vecs_down; idx += 256u) {
    const uint32_t m = M + idx / 40u;
    const uint32_t k8 = idx % 40u;
    *reinterpret_cast<uint4*>(&smem_u.smem_a[m][k8 * 4u]) = make_uint4(0, 0, 0, 0);
  }
  __syncthreads();

  float acc_dn[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (uint32_t c = 0; c < 5; ++c) {
    hc_tc_mma_fp8_chunk64<kMLe8>(acc_dn, smem_u.smem_a, wv_down[c], c * 64u, g_lane, t_lane);
  }

  // Coalesced float2 writes of FP32 split-K partials: partials[nb][split][m][n_loc].
  float* p_base = params.partials_buf + static_cast<int64_t>(nb * 32u + split) * 1024;
  if (g_lane < M) {
    *reinterpret_cast<float2*>(p_base + g_lane * 64u + warp_id * 8u + t_lane * 2u) =
        make_float2(acc_dn[0], acc_dn[1]);
  }
  if constexpr (!kMLe8) {
    if (g_lane + 8u < M) {
      *reinterpret_cast<float2*>(p_base + (g_lane + 8u) * 64u + warp_id * 8u + t_lane * 2u) =
          make_float2(acc_dn[2], acc_dn[3]);
    }
  }
  __syncthreads();

  if (tid == 0) {
    const uint64_t old_d = hc_tc_atom_add_acq_rel_u64(&params.barrier_state[3u + nb], 1ULL);
    s_last = (old_d + 1ULL == (gen + 1ULL) * 32ULL) ? 1 : 0;
  }
  __syncthreads();

  // Deterministic fixed-order reduction across all 32 K-splits by the last CTA of N-block nb.
  if (s_last) {
    const uint32_t s_grp = tid >> 6;   // 0..3 (each reduces 8 splits)
    const uint32_t n_loc = tid & 63u;  // 0..63 (fully coalesced across 64 columns)
    const uint32_t n_global = nb * 64u + n_loc;
    const float ds = (s_grp == 0u) ? params.down_scale[n_global] : 0.0f;

    for (uint32_t m = 0; m < M; ++m) {
      float sum = 0.0f;
#pragma unroll
      for (uint32_t s = 0; s < 8; ++s) {
        const float* sp = params.partials_buf +
                          static_cast<int64_t>(nb * 32u + s_grp * 8u + s) * 1024 +
                          m * 64u + n_loc;
        sum += hc_tc_ld_cg_f32(sp);
      }
      smem_u.smem_red[s_grp][m][n_loc] = sum;
    }
    __syncthreads();

    if (s_grp == 0u) {
      for (uint32_t m = 0; m < M; ++m) {
        const float tot =
            (smem_u.smem_red[0][m][n_loc] + smem_u.smem_red[1][m][n_loc]) +
            (smem_u.smem_red[2][m][n_loc] + smem_u.smem_red[3][m][n_loc]);
        const float d = tot * ds * 0.25f;
        params.t_buf[m * kRank + n_global] = __float2half(d / (1.0f + __expf(-d)));
      }
    }
    __syncthreads();
  }

  // ==========================================================================
  // Barrier 1: Prefetch ALL 5 w_up chunks + up_scale BEFORE spinning!
  // ==========================================================================
  uint64_t b1_old = 0;
  if (tid == 0) {
    b1_old = hc_tc_atom_add_acq_rel_u64(&params.barrier_state[2], 1ULL);
  }

  uint4 wv_up[5];
  hc_tc_prefetch_w_up(params.w_up, bid, warp_id, g_lane, t_lane, wv_up);
  const uint32_t b_up = warp_id >> 1;      // 0..3
  const uint32_t j_half = warp_id & 1u;    // 0..1
  const uint32_t j_base = bid * 16u;       // 0..2544
  const uint32_t j_loc0 = j_half * 8u + t_lane * 2u;
  const float2 us = *reinterpret_cast<const float2*>(
      params.up_scale + static_cast<int64_t>(b_up) * kHidden + j_base + j_loc0);

  if (tid == 0) {
    const uint64_t target1 = (gen + 1ULL) * kGrid;
    if (b1_old + 1ULL < target1) {
      while (hc_tc_ld_acq_u64(&params.barrier_state[2]) < target1) {}
    }
    if (bid == 0) {
      // Every CTA of launch `gen` has read `gen` and arrived at Barrier 1;
      // advance generation once for the next launch / CUDA-graph replay.
      hc_tc_st_rel_u64(&params.barrier_state[0], gen + 1ULL);
    }
  }
  __syncthreads();

  // All CTAs are resident and past the final global barrier: safe to trigger PDL secondary.
  PDLTriggerSecondary<kUsePDL>();

  // ==========================================================================
  // Phase 2 (CTAs 0..159): Tensor-Core Up Projection + Sigmoid Gate + Mean
  // ==========================================================================
  for (uint32_t idx = tid; idx < M * 40u; idx += 256u) {
    const uint32_t m = idx / 40u;
    const uint32_t k8 = idx - m * 40u;
    *reinterpret_cast<uint4*>(&smem_u.smem_a[m][k8 * 4u]) =
        hc_tc_ld_cg_u4(params.t_buf + m * kRank + k8 * 8u);
  }
  const uint32_t pad_vecs_up = (kMPad - M) * 40u;
  for (uint32_t idx = tid; idx < pad_vecs_up; idx += 256u) {
    const uint32_t m = M + idx / 40u;
    const uint32_t k8 = idx % 40u;
    *reinterpret_cast<uint4*>(&smem_u.smem_a[m][k8 * 4u]) = make_uint4(0, 0, 0, 0);
  }
  __syncthreads();

  float acc_up[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (uint32_t c = 0; c < 5; ++c) {
    hc_tc_mma_fp8_chunk64<kMLe8>(acc_up, smem_u.smem_a, wv_up[c], c * 64u, g_lane, t_lane);
  }

  // Coalesced BF16x2 loads of x_src + sigmoid gating -> smem_ep[b][m][j_loc].
  const int64_t x_branch_col = static_cast<int64_t>(b_up) * kHidden + j_base + j_loc0;
  if (g_lane < M) {
    const uint32_t raw_x0 = hc_tc_ld_cg_u32(x_src + static_cast<int64_t>(g_lane) * kRowSize + x_branch_col);
    const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_x0));
    smem_ep[b_up][g_lane][j_loc0 + 0u] = (1.0f / (1.0f + __expf(-(acc_up[0] * us.x)))) * xf0.x;
    smem_ep[b_up][g_lane][j_loc0 + 1u] = (1.0f / (1.0f + __expf(-(acc_up[1] * us.y)))) * xf0.y;
  }
  if constexpr (!kMLe8) {
    if (g_lane + 8u < M) {
      const uint32_t m1 = g_lane + 8u;
      const uint32_t raw_x1 = hc_tc_ld_cg_u32(x_src + static_cast<int64_t>(m1) * kRowSize + x_branch_col);
      const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_x1));
      smem_ep[b_up][m1][j_loc0 + 0u] = (1.0f / (1.0f + __expf(-(acc_up[2] * us.x)))) * xf1.x;
      smem_ep[b_up][m1][j_loc0 + 1u] = (1.0f / (1.0f + __expf(-(acc_up[3] * us.y)))) * xf1.y;
    }
  }
  __syncthreads();

  // Coalesced BF16x2 branch-mean write: 8 threads per token (16 cols = 32B/row).
  if (tid < M * 8u) {
    const uint32_t m = tid >> 3;
    const uint32_t jl = (tid & 7u) * 2u;
    const float v0 = 0.25f * ((smem_ep[0][m][jl] + smem_ep[1][m][jl]) +
                              (smem_ep[2][m][jl] + smem_ep[3][m][jl]));
    const float v1 = 0.25f * ((smem_ep[0][m][jl + 1u] + smem_ep[1][m][jl + 1u]) +
                              (smem_ep[2][m][jl + 1u] + smem_ep[3][m][jl + 1u]));
    *reinterpret_cast<__nv_bfloat162*>(
        params.out + static_cast<int64_t>(m) * kHidden + j_base + jl) = __floats2bfloat162_rn(v0, v1);
  }
}

template <bool kUsePDL>
struct HcCnDownUpTcKernel {
  template <bool kFuseCN, bool kFuseInject>
  static void dispatch(const HcCnDownUpTcParams& p, DLDevice dev) {
    using namespace host;
    constexpr uint32_t kGrid = kFuseInject ? 164u : 160u;
    if (p.M <= 8u) {
      LaunchKernel(dim3(kGrid), 256, dev).enable_pdl(kUsePDL)(
          hc_cn_down_up_tc_fp8_kernel<true, kFuseCN, kFuseInject, kUsePDL>, p);
    } else {
      LaunchKernel(dim3(kGrid), 256, dev).enable_pdl(kUsePDL)(
          hc_cn_down_up_tc_fp8_kernel<false, kFuseCN, kFuseInject, kUsePDL>, p);
    }
  }

  static void run_cn_impl(
      const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView prev_alpha,
      const tvm::ffi::TensorView norm_weight,
      double eps,
      const tvm::ffi::TensorView w_down,
      const tvm::ffi::TensorView down_scale,
      const tvm::ffi::TensorView w_up,
      const tvm::ffi::TensorView up_scale,
      const tvm::ffi::TensorView* inject_weight_opt,
      const tvm::ffi::TensorView* alpha_out_opt,
      const tvm::ffi::TensorView out_residual,
      const tvm::ffi::TensorView out_normed,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView t_buf,
      const tvm::ffi::TensorView partials_buf,
      const tvm::ffi::TensorView inject_partials_buf,
      const tvm::ffi::TensorView barrier_state) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M_, 2560}).with_dtype<bf16_t>().with_device(device).verify(block_output).verify(out);
    TensorMatcher({M_, 10240}).with_dtype<bf16_t>().with_device(device)
        .verify(residual).verify(out_residual).verify(out_normed);
    TensorMatcher({M_, 4}).with_dtype<fp32_t>().with_device(device).verify(prev_alpha);
    TensorMatcher({10240}).with_dtype<bf16_t>().with_device(device).verify(norm_weight);
    TensorMatcher({320, 10240}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w_down);
    TensorMatcher({320}).with_dtype<fp32_t>().with_device(device).verify(down_scale);
    TensorMatcher({10240, 320}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w_up);
    TensorMatcher({10240}).with_dtype<fp32_t>().with_device(device).verify(up_scale);
    TensorMatcher({16, 320}).with_dtype<fp16_t>().with_device(device).verify(t_buf);
    TensorMatcher({5, 32, 16, 64}).with_dtype<fp32_t>().with_device(device).verify(partials_buf);
    TensorMatcher({4, 16, 4}).with_dtype<fp32_t>().with_device(device).verify(inject_partials_buf);
    TensorMatcher({16}).with_dtype<int64_t>().with_device(device).verify(barrier_state);

    const bool fuse_inject = (inject_weight_opt != nullptr);
    const __nv_bfloat16* inject_w_ptr = nullptr;
    float* alpha_out_ptr = nullptr;
    if (fuse_inject) {
      TensorMatcher({4, 10240}).with_dtype<bf16_t>().with_device(device).verify(*inject_weight_opt);
      TensorMatcher({M_, 4}).with_dtype<fp32_t>().with_device(device).verify(*alpha_out_opt);
      inject_w_ptr = static_cast<const __nv_bfloat16*>(inject_weight_opt->data_ptr());
      alpha_out_ptr = static_cast<float*>(alpha_out_opt->data_ptr());
    }

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    RuntimeCheck(M >= 1 && M <= 16, "hc_cn_down_up_tc requires 1 <= M <= 16");
    const HcCnDownUpTcParams p{
        static_cast<const __nv_bfloat16*>(block_output.data_ptr()),
        static_cast<const __nv_bfloat16*>(residual.data_ptr()),
        static_cast<const float*>(prev_alpha.data_ptr()),
        static_cast<const __nv_bfloat16*>(norm_weight.data_ptr()),
        static_cast<__nv_bfloat16*>(out_residual.data_ptr()),
        static_cast<__nv_bfloat16*>(out_normed.data_ptr()),
        nullptr,
        static_cast<const uint8_t*>(w_down.data_ptr()),
        static_cast<const float*>(down_scale.data_ptr()),
        static_cast<const uint8_t*>(w_up.data_ptr()),
        static_cast<const float*>(up_scale.data_ptr()),
        inject_w_ptr,
        alpha_out_ptr,
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        static_cast<__half*>(t_buf.data_ptr()),
        static_cast<float*>(partials_buf.data_ptr()),
        static_cast<float*>(inject_partials_buf.data_ptr()),
        static_cast<uint64_t*>(barrier_state.data_ptr()),
        static_cast<float>(eps),
        M,
    };
    const auto dev = device.unwrap();
    if (fuse_inject) {
      dispatch<true, true>(p, dev);
    } else {
      dispatch<true, false>(p, dev);
    }
  }

  static void run_mix_impl(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w_down,
      const tvm::ffi::TensorView down_scale,
      const tvm::ffi::TensorView w_up,
      const tvm::ffi::TensorView up_scale,
      const tvm::ffi::TensorView* inject_weight_opt,
      const tvm::ffi::TensorView* alpha_out_opt,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView t_buf,
      const tvm::ffi::TensorView partials_buf,
      const tvm::ffi::TensorView inject_partials_buf,
      const tvm::ffi::TensorView barrier_state) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M_, 10240}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({M_, 2560}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({320, 10240}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w_down);
    TensorMatcher({320}).with_dtype<fp32_t>().with_device(device).verify(down_scale);
    TensorMatcher({10240, 320}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w_up);
    TensorMatcher({10240}).with_dtype<fp32_t>().with_device(device).verify(up_scale);
    TensorMatcher({16, 320}).with_dtype<fp16_t>().with_device(device).verify(t_buf);
    TensorMatcher({5, 32, 16, 64}).with_dtype<fp32_t>().with_device(device).verify(partials_buf);
    TensorMatcher({4, 16, 4}).with_dtype<fp32_t>().with_device(device).verify(inject_partials_buf);
    TensorMatcher({16}).with_dtype<int64_t>().with_device(device).verify(barrier_state);

    const bool fuse_inject = (inject_weight_opt != nullptr);
    const __nv_bfloat16* inject_w_ptr = nullptr;
    float* alpha_out_ptr = nullptr;
    if (fuse_inject) {
      TensorMatcher({4, 10240}).with_dtype<bf16_t>().with_device(device).verify(*inject_weight_opt);
      TensorMatcher({M_, 4}).with_dtype<fp32_t>().with_device(device).verify(*alpha_out_opt);
      inject_w_ptr = static_cast<const __nv_bfloat16*>(inject_weight_opt->data_ptr());
      alpha_out_ptr = static_cast<float*>(alpha_out_opt->data_ptr());
    }

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    RuntimeCheck(M >= 1 && M <= 16, "hc_mix_tc requires 1 <= M <= 16");
    const HcCnDownUpTcParams p{
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const uint8_t*>(w_down.data_ptr()),
        static_cast<const float*>(down_scale.data_ptr()),
        static_cast<const uint8_t*>(w_up.data_ptr()),
        static_cast<const float*>(up_scale.data_ptr()),
        inject_w_ptr,
        alpha_out_ptr,
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        static_cast<__half*>(t_buf.data_ptr()),
        static_cast<float*>(partials_buf.data_ptr()),
        static_cast<float*>(inject_partials_buf.data_ptr()),
        static_cast<uint64_t*>(barrier_state.data_ptr()),
        0.0f,
        M,
    };
    const auto dev = device.unwrap();
    if (fuse_inject) {
      dispatch<false, true>(p, dev);
    } else {
      dispatch<false, false>(p, dev);
    }
  }

  static void run_cn(
      const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView prev_alpha,
      const tvm::ffi::TensorView norm_weight,
      double eps,
      const tvm::ffi::TensorView w_down,
      const tvm::ffi::TensorView down_scale,
      const tvm::ffi::TensorView w_up,
      const tvm::ffi::TensorView up_scale,
      const tvm::ffi::TensorView out_residual,
      const tvm::ffi::TensorView out_normed,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView t_buf,
      const tvm::ffi::TensorView partials_buf,
      const tvm::ffi::TensorView inject_partials_buf,
      const tvm::ffi::TensorView barrier_state) {
    run_cn_impl(
        block_output, residual, prev_alpha, norm_weight, eps,
        w_down, down_scale, w_up, up_scale,
        nullptr, nullptr, out_residual, out_normed, out,
        t_buf, partials_buf, inject_partials_buf, barrier_state);
  }

  static void run_cn_with_inject(
      const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView prev_alpha,
      const tvm::ffi::TensorView norm_weight,
      double eps,
      const tvm::ffi::TensorView w_down,
      const tvm::ffi::TensorView down_scale,
      const tvm::ffi::TensorView w_up,
      const tvm::ffi::TensorView up_scale,
      const tvm::ffi::TensorView inject_weight,
      const tvm::ffi::TensorView alpha_out,
      const tvm::ffi::TensorView out_residual,
      const tvm::ffi::TensorView out_normed,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView t_buf,
      const tvm::ffi::TensorView partials_buf,
      const tvm::ffi::TensorView inject_partials_buf,
      const tvm::ffi::TensorView barrier_state) {
    run_cn_impl(
        block_output, residual, prev_alpha, norm_weight, eps,
        w_down, down_scale, w_up, up_scale,
        &inject_weight, &alpha_out, out_residual, out_normed, out,
        t_buf, partials_buf, inject_partials_buf, barrier_state);
  }

  static void run_mix(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w_down,
      const tvm::ffi::TensorView down_scale,
      const tvm::ffi::TensorView w_up,
      const tvm::ffi::TensorView up_scale,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView t_buf,
      const tvm::ffi::TensorView partials_buf,
      const tvm::ffi::TensorView inject_partials_buf,
      const tvm::ffi::TensorView barrier_state) {
    run_mix_impl(
        x, w_down, down_scale, w_up, up_scale,
        nullptr, nullptr, out,
        t_buf, partials_buf, inject_partials_buf, barrier_state);
  }

  static void run_mix_with_inject(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w_down,
      const tvm::ffi::TensorView down_scale,
      const tvm::ffi::TensorView w_up,
      const tvm::ffi::TensorView up_scale,
      const tvm::ffi::TensorView inject_weight,
      const tvm::ffi::TensorView alpha_out,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView t_buf,
      const tvm::ffi::TensorView partials_buf,
      const tvm::ffi::TensorView inject_partials_buf,
      const tvm::ffi::TensorView barrier_state) {
    run_mix_impl(
        x, w_down, down_scale, w_up, up_scale,
        &inject_weight, &alpha_out, out,
        t_buf, partials_buf, inject_partials_buf, barrier_state);
  }
};

}  // namespace sglang
