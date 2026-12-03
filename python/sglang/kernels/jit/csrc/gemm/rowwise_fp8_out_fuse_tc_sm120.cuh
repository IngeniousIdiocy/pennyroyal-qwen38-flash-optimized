// Clean-room SM120 unified multi-row streaming Tensor-Core kernel fusing:
//   - GDN per-head GatedRMSNorm (head_dim = 128, norm_before_gate = True) + row-wise FP8 out_proj
//   - QSA sigmoid output gate + row-wise FP8 o_proj
// Targets decode/verify widths M = 2..16 (also supports M = 1) with K % 128 == 0 (K = 6144).
//
// Geometry (N = 2560, K = 6144 on 188-SM SM120):
//   - BLOCK_N = 64 (40 N-blocks, 4 warps = 128 threads/CTA, 2 m16n8 tiles = 16 cols/warp)
//   - K_chunk = 128 (1 exact GDN head / half QSA head -> per-head RMSNorm is 100% warp-local)
//   - SPLIT_K = 6 (default, 240 CTAs, 8 chunks/split) or 8 (320 CTAs, 6 chunks/split)
//   - Ping-pong activation SMEM s_xhat[2][16][136] FP16 (8.5 KiB, 1 __syncthreads()/chunk)
//   - 16B streaming FP8 weight loads (L1::no_allocate + L2::evict_first) with pre-PDL chunk-0
//     prefetch, software-pipelined next-chunk prefetch, 4x4 in-register warp transpose,
//     exact cvt.rn.f16x2.e4m3x2 unpacking, ldmatrix.x4, and mma.sync.m16n8k16.f32.f16.f16.f32.
//   - Single-launch CUDA-graph-safe split-K reduction via L2-coherent partials + self-resetting
//     acq_rel completion counter (zero cudaMemset).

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

namespace rowwise_out_fuse_tc {

struct Params {
  const __nv_bfloat16* __restrict__ x;  // [M, K] contiguous bf16
  const __nv_bfloat16* __restrict__ z;  // GDN: [M, H, 128] bf16; QSA: [M, H, D] or [M, K] bf16
  const void* __restrict__ norm_w;      // GDN only: [128] bf16 or fp32
  const uint8_t* __restrict__ w;        // [N, K] contiguous float8_e4m3fn
  const float* __restrict__ s;          // [N] contiguous fp32 per-row scale
  __nv_bfloat16* __restrict__ out;      // [M, N] contiguous bf16
  float* __restrict__ partials;         // split-K scratch: >= n_blocks * split_k * M * 64 floats
  int32_t* __restrict__ counters;       // split-K counters: >= n_blocks int32 (0-init, self-reset)
  int64_t z_stride_m;                   // z stride along M (elements)
  int64_t z_stride_h;                   // z stride along head dim (elements)
  float eps;                            // GDN RMSNorm epsilon
  uint32_t M;                           // 1..16
  uint32_t N;                           // output columns
  uint32_t K;                           // input columns (multiple of 128)
  uint32_t gate_head_dim;               // QSA head_dim (128 for GDN)
  uint32_t split_k;                     // 1..K/128 (6 or 8 typical)
};

SGL_DEVICE uint32_t to_shared(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

SGL_DEVICE uint4 ld_stream_u4(const void* p) {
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

SGL_DEVICE uint32_t cvt_e4m3x2_to_f16x2_u32(uint16_t raw) {
  uint32_t out_bits;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out_bits) : "h"(raw));
  return out_bits;
}

SGL_DEVICE void ldmatrix_x4_b16(
    uint32_t smem_addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
}

SGL_DEVICE void mma_m16n8k16_f16f32(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

SGL_DEVICE void st_cg_f32x2(float* ptr, float v0, float v1) {
  asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};" ::"l"(ptr), "f"(v0), "f"(v1) : "memory");
}

SGL_DEVICE float ld_cg_f32(const float* ptr) {
  float val;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(ptr) : "memory");
  return val;
}

SGL_DEVICE uint32_t atom_add_acq_rel_u32(int32_t* ptr, uint32_t val) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(ptr), "r"(val)
               : "memory");
  return old;
}

SGL_DEVICE void st_cg_u32(int32_t* ptr, uint32_t val) {
  asm volatile("st.global.cg.u32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
}

// 4-lane in-register transpose of a 64B FP8 weight slice per row (16B/lane across
// t_in_g = lane & 3 in {0..3}) into exact m16n8k16 B-operand packing for 4 k-substeps.
// On entry: lane s holds bytes [16*s .. 16*s+15] of its row in w_vec.
// On exit:  lane t holds q[ks] for ks in 0..3 where:
//   low  16 bits = bytes [16*ks + 2*t     .. 16*ks + 2*t + 1] (for MMA b0)
//   high 16 bits = bytes [16*ks + 2*t + 8 .. 16*ks + 2*t + 9] (for MMA b1)
SGL_DEVICE void transpose_fp8_4x4(uint4 w_vec, uint32_t t_in_g, uint32_t (&q)[4]) {
  const uint32_t p0 = __byte_perm(w_vec.x, w_vec.z, 0x5410u);
  const uint32_t p1 = __byte_perm(w_vec.x, w_vec.z, 0x7632u);
  const uint32_t p2 = __byte_perm(w_vec.y, w_vec.w, 0x5410u);
  const uint32_t p3 = __byte_perm(w_vec.y, w_vec.w, 0x7632u);

  const bool odd = (t_in_g & 1u) != 0u;
  const uint32_t s1_a = odd ? p0 : p1;
  const uint32_t s1_b = odd ? p2 : p3;
  const uint32_t r1_a = __shfl_xor_sync(0xffffffffu, s1_a, 1);
  const uint32_t r1_b = __shfl_xor_sync(0xffffffffu, s1_b, 1);

  const uint32_t a0 = odd ? r1_a : p0;
  const uint32_t a1 = odd ? p1 : r1_a;
  const uint32_t a2 = odd ? r1_b : p2;
  const uint32_t a3 = odd ? p3 : r1_b;

  const bool hi2 = (t_in_g & 2u) != 0u;
  const uint32_t s2_a = hi2 ? a0 : a2;
  const uint32_t s2_b = hi2 ? a1 : a3;
  const uint32_t r2_a = __shfl_xor_sync(0xffffffffu, s2_a, 2);
  const uint32_t r2_b = __shfl_xor_sync(0xffffffffu, s2_b, 2);

  q[0] = hi2 ? r2_a : a0;
  q[1] = hi2 ? r2_b : a1;
  q[2] = hi2 ? a2 : r2_a;
  q[3] = hi2 ? a3 : r2_b;
}

template <bool kDoRmsNorm, bool kUsePDL, bool kNormWIsFp32 = false, bool kIsSigmoid = false>
__global__ __launch_bounds__(128, 2) void rowwise_fp8_out_fuse_tc_kernel(
    const Params __grid_constant__ params) {
  using namespace device;

  const uint32_t n_block = blockIdx.x;
  const uint32_t split = blockIdx.y;
  const uint32_t split_k = params.split_k;
  const uint32_t n_block_base = n_block << 6;  // blockIdx.x * 64
  if (n_block_base >= params.N || split >= split_k) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const uint32_t tid = threadIdx.x;     // 0..127
  const uint32_t warp_id = tid >> 5;    // 0..3
  const uint32_t lane = tid & 31u;      // 0..31
  const uint32_t group_id = lane >> 2;  // 0..7
  const uint32_t t_in_g = lane & 3u;    // 0..3
  const uint32_t d_off = lane << 2;     // 0, 4, ..., 124 (4 bf16/lane = 128 elems/warp)

  // Partition K/128 chunks evenly across split_k CTAs.
  const uint32_t total_chunks = params.K >> 7;
  const uint32_t base_chunks = total_chunks / split_k;
  const uint32_t rem_chunks = total_chunks - base_chunks * split_k;
  const uint32_t chunk_start = split * base_chunks + (split < rem_chunks ? split : rem_chunks);
  const uint32_t chunk_count = base_chunks + (split < rem_chunks ? 1u : 0u);

  // Ping-pong FP16 activation tiles: [2][16][136] = 8.5 KiB (stride 136 halves = 272B -> 0 bank conflicts).
  __shared__ alignas(16) __half s_xhat[2][16][136];

  // Zero padded rows M..15 once before PDLWaitPrimary (CTA-private SMEM).
  for (uint32_t m = params.M + warp_id; m < 16u; m += 4u) {
    *reinterpret_cast<uint2*>(&s_xhat[0][m][d_off]) = make_uint2(0u, 0u);
    *reinterpret_cast<uint2*>(&s_xhat[1][m][d_off]) = make_uint2(0u, 0u);
  }

  // Load static GDN RMSNorm weights [128] into registers once before PDLWaitPrimary.
  float nw0 = 0.0f, nw1 = 0.0f, nw2 = 0.0f, nw3 = 0.0f;
  if constexpr (kDoRmsNorm) {
    if constexpr (kNormWIsFp32) {
      const float4 wf = *reinterpret_cast<const float4*>(
          static_cast<const float*>(params.norm_w) + d_off);
      nw0 = wf.x;
      nw1 = wf.y;
      nw2 = wf.z;
      nw3 = wf.w;
    } else {
      const uint2 wb = *reinterpret_cast<const uint2*>(
          static_cast<const __nv_bfloat16*>(params.norm_w) + d_off);
      const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wb);
      const float2 f0 = __bfloat1622float2(wp[0]);
      const float2 f1 = __bfloat1622float2(wp[1]);
      nw0 = f0.x;
      nw1 = f0.y;
      nw2 = f1.x;
      nw3 = f1.y;
    }
  }

  // Each warp owns 16 output columns: 2 m16n8 tiles (rows n_warp_base + 0..7 and + 8..15).
  const uint32_t n_warp_base = n_block_base + (warp_id << 4);
  const uint32_t row0_n = n_warp_base + group_id;
  const uint32_t row1_n = n_warp_base + 8u + group_id;
  const bool valid_row0 = (row0_n < params.N);
  const bool valid_row1 = (row1_n < params.N);
  const uint8_t* __restrict__ w_row0 =
      valid_row0 ? (params.w + static_cast<int64_t>(row0_n) * params.K) : nullptr;
  const uint8_t* __restrict__ w_row1 =
      valid_row1 ? (params.w + static_cast<int64_t>(row1_n) * params.K) : nullptr;
  const uint32_t t_byte_off = t_in_g << 4;  // 0, 16, 32, 48

  // Prefetch static chunk-0 FP8 weights BEFORE PDLWaitPrimary.
  uint4 w0_lo = make_uint4(0u, 0u, 0u, 0u);
  uint4 w0_hi = make_uint4(0u, 0u, 0u, 0u);
  uint4 w1_lo = make_uint4(0u, 0u, 0u, 0u);
  uint4 w1_hi = make_uint4(0u, 0u, 0u, 0u);
  if (chunk_count > 0u) {
    const uint32_t k0_init = chunk_start << 7;
    if (valid_row0) {
      w0_lo = ld_stream_u4(w_row0 + k0_init + t_byte_off);
      w0_hi = ld_stream_u4(w_row0 + k0_init + 64u + t_byte_off);
    }
    if (valid_row1) {
      w1_lo = ld_stream_u4(w_row1 + k0_init + t_byte_off);
      w1_hi = ld_stream_u4(w_row1 + k0_init + 64u + t_byte_off);
    }
  }

  // Precompute per-lane ldmatrix base addresses for both ping-pong SMEM buffers.
  const uint32_t a_row = lane & 15u;
  const uint32_t a_ka = lane >> 4;
  const uint32_t smem_a_base[2] = {
      to_shared(&s_xhat[0][a_row][a_ka << 3]),
      to_shared(&s_xhat[1][a_row][a_ka << 3]),
  };

  PDLWaitPrimary<kUsePDL>();

  float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

  for (uint32_t iter = 0u; iter < chunk_count; ++iter) {
    const uint32_t chunk = chunk_start + iter;
    const uint32_t k0 = chunk << 7;
    const uint32_t stage = iter & 1u;

    // 1. Cooperative prologue: 1 warp per active row m (4 rows in parallel -> 0 extra sync).
    // Plain global loads on primary-dependent x/z so ptxas keeps them strictly below PDLWaitPrimary.
    for (uint32_t m = warp_id; m < params.M; m += 4u) {
      const uint2 xb = *reinterpret_cast<const uint2*>(
          params.x + static_cast<int64_t>(m) * params.K + k0 + d_off);

      const __nv_bfloat16* z_ptr;
      if constexpr (kDoRmsNorm) {
        z_ptr = params.z + static_cast<int64_t>(m) * params.z_stride_m +
                static_cast<int64_t>(chunk) * params.z_stride_h + d_off;
      } else {
        const uint32_t g_col = k0 + d_off;
        uint32_t g_head;
        uint32_t g_dim;
        if (params.gate_head_dim == 256u) {
          g_head = k0 >> 8;
          g_dim = (k0 & 128u) + d_off;
        } else if (params.gate_head_dim == params.K) {
          g_head = 0u;
          g_dim = g_col;
        } else {
          g_head = g_col / params.gate_head_dim;
          g_dim = g_col - g_head * params.gate_head_dim;
        }
        z_ptr = params.z + static_cast<int64_t>(m) * params.z_stride_m +
                static_cast<int64_t>(g_head) * params.z_stride_h + g_dim;
      }
      const uint2 zb = *reinterpret_cast<const uint2*>(z_ptr);

      const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xb);
      const __nv_bfloat162* zp = reinterpret_cast<const __nv_bfloat162*>(&zb);
      const float2 x0 = __bfloat1622float2(xp[0]);
      const float2 x1 = __bfloat1622float2(xp[1]);
      const float2 z0 = __bfloat1622float2(zp[0]);
      const float2 z1 = __bfloat1622float2(zp[1]);

      float y0, y1, y2, y3;
      if constexpr (kDoRmsNorm) {
        float sq = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x1.x, x1.x, x1.y * x1.y)));
        sq = warp::reduce_sum(sq);
        const float rstd = rsqrtf(sq * (1.0f / 128.0f) + params.eps);
        float g0, g1, g2, g3;
        if constexpr (kIsSigmoid) {
          g0 = nw0 / (1.0f + __expf(-z0.x));
          g1 = nw1 / (1.0f + __expf(-z0.y));
          g2 = nw2 / (1.0f + __expf(-z1.x));
          g3 = nw3 / (1.0f + __expf(-z1.y));
        } else {
          g0 = nw0 * z0.x / (1.0f + __expf(-z0.x));
          g1 = nw1 * z0.y / (1.0f + __expf(-z0.y));
          g2 = nw2 * z1.x / (1.0f + __expf(-z1.x));
          g3 = nw3 * z1.y / (1.0f + __expf(-z1.y));
        }
        y0 = x0.x * rstd * g0;
        y1 = x0.y * rstd * g1;
        y2 = x1.x * rstd * g2;
        y3 = x1.y * rstd * g3;
      } else {
        y0 = x0.x / (1.0f + __expf(-z0.x));
        y1 = x0.y / (1.0f + __expf(-z0.y));
        y2 = x1.x / (1.0f + __expf(-z1.x));
        y3 = x1.y / (1.0f + __expf(-z1.y));
      }

      // Clamp to finite FP16 bounds before packing so extreme inputs never form Inf/NaN.
      y0 = fminf(fmaxf(y0, -65504.0f), 65504.0f);
      y1 = fminf(fmaxf(y1, -65504.0f), 65504.0f);
      y2 = fminf(fmaxf(y2, -65504.0f), 65504.0f);
      y3 = fminf(fmaxf(y3, -65504.0f), 65504.0f);

      const __half2 h0 = __float22half2_rn(make_float2(y0, y1));
      const __half2 h1 = __float22half2_rn(make_float2(y2, y3));
      uint2 packed;
      reinterpret_cast<__half2*>(&packed)[0] = h0;
      reinterpret_cast<__half2*>(&packed)[1] = h1;
      *reinterpret_cast<uint2*>(&s_xhat[stage][m][d_off]) = packed;
    }

    // Single CTA barrier per 128-K chunk (ping-pong buffers eliminate second barrier).
    __syncthreads();

    // 2. Software-pipeline next chunk's streaming weight loads before current MMAs.
    uint4 w0_lo_next = make_uint4(0u, 0u, 0u, 0u);
    uint4 w0_hi_next = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_lo_next = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_hi_next = make_uint4(0u, 0u, 0u, 0u);
    if (iter + 1u < chunk_count) {
      const uint32_t k0_next = (chunk + 1u) << 7;
      if (valid_row0) {
        w0_lo_next = ld_stream_u4(w_row0 + k0_next + t_byte_off);
        w0_hi_next = ld_stream_u4(w_row0 + k0_next + 64u + t_byte_off);
      }
      if (valid_row1) {
        w1_lo_next = ld_stream_u4(w_row1 + k0_next + t_byte_off);
        w1_hi_next = ld_stream_u4(w_row1 + k0_next + 64u + t_byte_off);
      }
    }

    // 3. Tensor-Core matmul: 8 k-substeps of 16 -> 8 ldmatrix.x4 + 16 mma.m16n8k16 per warp.
    const uint32_t a_base = smem_a_base[stage];
    uint32_t q0[4];
    uint32_t q1[4];

    // First half: k_sub = 0..3 (cols 0..63).
    transpose_fp8_4x4(w0_lo, t_in_g, q0);
    transpose_fp8_4x4(w1_lo, t_in_g, q1);
#pragma unroll
    for (uint32_t ks = 0u; ks < 4u; ++ks) {
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4_b16(a_base + (ks << 5), a0, a1, a2, a3);
      const uint32_t b00 = cvt_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(q0[ks] & 0xFFFFu));
      const uint32_t b01 = cvt_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(q0[ks] >> 16));
      mma_m16n8k16_f16f32(acc[0], a0, a1, a2, a3, b00, b01);
      const uint32_t b10 = cvt_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(q1[ks] & 0xFFFFu));
      const uint32_t b11 = cvt_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(q1[ks] >> 16));
      mma_m16n8k16_f16f32(acc[1], a0, a1, a2, a3, b10, b11);
    }

    // Second half: k_sub = 4..7 (cols 64..127).
    transpose_fp8_4x4(w0_hi, t_in_g, q0);
    transpose_fp8_4x4(w1_hi, t_in_g, q1);
#pragma unroll
    for (uint32_t ks = 0u; ks < 4u; ++ks) {
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4_b16(a_base + ((4u + ks) << 5), a0, a1, a2, a3);
      const uint32_t b00 = cvt_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(q0[ks] & 0xFFFFu));
      const uint32_t b01 = cvt_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(q0[ks] >> 16));
      mma_m16n8k16_f16f32(acc[0], a0, a1, a2, a3, b00, b01);
      const uint32_t b10 = cvt_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(q1[ks] & 0xFFFFu));
      const uint32_t b11 = cvt_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(q1[ks] >> 16));
      mma_m16n8k16_f16f32(acc[1], a0, a1, a2, a3, b10, b11);
    }

    if (iter + 1u < chunk_count) {
      w0_lo = w0_lo_next;
      w0_hi = w0_hi_next;
      w1_lo = w1_lo_next;
      w1_hi = w1_hi_next;
    }
  }

  // 4. Epilogue: direct write when split_k == 1, else single-launch split-K reduction.
  const uint32_t M = params.M;
  const uint32_t row0 = group_id;
  const uint32_t row1 = group_id + 8u;

  if (split_k == 1u) {
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
      const uint32_t col0 = n_warp_base + (static_cast<uint32_t>(tile) << 3) + (t_in_g << 1);
      const uint32_t col1 = col0 + 1u;
      const float s0 = (col0 < params.N) ? __ldg(params.s + col0) : 0.0f;
      const float s1 = (col1 < params.N) ? __ldg(params.s + col1) : 0.0f;
      if (row0 < M) {
        if (col0 < params.N) {
          params.out[static_cast<int64_t>(row0) * params.N + col0] =
              __float2bfloat16(acc[tile][0] * s0);
        }
        if (col1 < params.N) {
          params.out[static_cast<int64_t>(row0) * params.N + col1] =
              __float2bfloat16(acc[tile][1] * s1);
        }
      }
      if (row1 < M) {
        if (col0 < params.N) {
          params.out[static_cast<int64_t>(row1) * params.N + col0] =
              __float2bfloat16(acc[tile][2] * s0);
        }
        if (col1 < params.N) {
          params.out[static_cast<int64_t>(row1) * params.N + col1] =
              __float2bfloat16(acc[tile][3] * s1);
        }
      }
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const int64_t nblock_partials_off = static_cast<int64_t>(n_block) * split_k * M * 64;
  float* const p_split =
      params.partials + nblock_partials_off + static_cast<int64_t>(split) * M * 64;

#pragma unroll
  for (int tile = 0; tile < 2; ++tile) {
    const uint32_t lcol0 = (warp_id << 4) + (static_cast<uint32_t>(tile) << 3) + (t_in_g << 1);
    if (row0 < M) {
      st_cg_f32x2(p_split + static_cast<int64_t>(row0) * 64 + lcol0, acc[tile][0], acc[tile][1]);
    }
    if (row1 < M) {
      st_cg_f32x2(p_split + static_cast<int64_t>(row1) * 64 + lcol0, acc[tile][2], acc[tile][3]);
    }
  }

  __threadfence();
  __syncthreads();

  __shared__ int s_last;
  if (tid == 0u) {
    const uint32_t old = atom_add_acq_rel_u32(params.counters + n_block, 1u);
    s_last = (old == split_k - 1u) ? 1 : 0;
  }
  __syncthreads();

  if (s_last) {
    const float* const p_nblock = params.partials + nblock_partials_off;
    const int64_t split_stride = static_cast<int64_t>(M) * 64;
    const uint32_t total_elems = M * 64u;
    const uint32_t c = tid & 63u;
    const uint32_t col_n = n_block_base + c;
    const float row_scale = (col_n < params.N) ? __ldg(params.s + col_n) : 0.0f;

    for (uint32_t idx = tid; idx < total_elems; idx += 128u) {
      const uint32_t m = idx >> 6;
      if (col_n < params.N) {
        float total = 0.0f;
        const float* const p_cur = p_nblock + static_cast<int64_t>(m) * 64 + c;
#pragma unroll 4
        for (uint32_t s = 0u; s < split_k; ++s) {
          total += ld_cg_f32(p_cur + static_cast<int64_t>(s) * split_stride);
        }
        params.out[static_cast<int64_t>(m) * params.N + col_n] =
            __float2bfloat16(total * row_scale);
      }
    }

    __syncthreads();
    if (tid == 0u) {
      st_cg_u32(params.counters + n_block, 0u);
      __threadfence();
    }
    __syncthreads();
  }

  PDLTriggerSecondary<kUsePDL>();
}

}  // namespace rowwise_out_fuse_tc

template <bool kUsePDL>
struct RowwiseFp8OutFuseTcKernel {
  static void run_gdn_norm_out(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView z,
      const tvm::ffi::TensorView norm_w,
      double eps,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView s,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView partials,
      const tvm::ffi::TensorView counters,
      bool is_sigmoid,
      int64_t split_k_req) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto N_ = SymbolicSize{"N"};
    auto K_ = SymbolicSize{"K"};
    auto P_ = SymbolicSize{"P"};
    auto C_ = SymbolicSize{"C"};
    auto nw_dtype = SymbolicDType{};
    nw_dtype.set_options<bf16_t, fp32_t>();
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, K_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({128}).with_dtype(nw_dtype).with_device(device).verify(norm_w);
    TensorMatcher({N_, K_}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w);
    TensorMatcher({N_}).with_dtype<fp32_t>().with_device(device).verify(s);
    TensorMatcher({M_, N_}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({P_}).with_dtype<fp32_t>().with_device(device).verify(partials);
    TensorMatcher({C_}).with_dtype<int32_t>().with_device(device).verify(counters);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t N = static_cast<uint32_t>(N_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());
    RuntimeCheck(M >= 1u && M <= 16u, "M must be in 1..16");
    RuntimeCheck(N > 0u, "N must be positive");
    RuntimeCheck(K > 0u && (K % 128u) == 0u, "K must be a positive multiple of 128");
    RuntimeCheck(
        (reinterpret_cast<uintptr_t>(x.data_ptr()) % 8u) == 0u,
        "x must be 8-byte aligned");
    RuntimeCheck(
        (reinterpret_cast<uintptr_t>(w.data_ptr()) % 16u) == 0u,
        "w must be 16-byte aligned");

    RuntimeCheck(is_type<bf16_t>(z.dtype()), "z must be bf16");
    RuntimeCheck(
        z.device().device_type == kDLCUDA && z.device().device_id == device.unwrap().device_id,
        "z must be on same CUDA device");
    RuntimeCheck(
        (reinterpret_cast<uintptr_t>(z.data_ptr()) % 8u) == 0u,
        "z must be 8-byte aligned");

    int64_t z_stride_m = 0;
    int64_t z_stride_h = 0;
    if (z.ndim() == 3) {
      RuntimeCheck(
          z.size(0) == M && z.size(1) == static_cast<int64_t>(K >> 7) && z.size(2) == 128,
          "3D z must have shape [M, K/128, 128]");
      RuntimeCheck(z.stride(2) == 1, "z must be contiguous along head_dim");
      RuntimeCheck(
          (z.stride(0) % 4 == 0) && (z.stride(1) % 4 == 0),
          "z strides must be 8-byte (4-bf16) aligned");
      z_stride_m = z.stride(0);
      z_stride_h = z.stride(1);
    } else if (z.ndim() == 2) {
      RuntimeCheck(z.size(0) == M && z.size(1) == K, "2D z must have shape [M, K]");
      RuntimeCheck(z.stride(1) == 1, "2D z must be contiguous along K");
      RuntimeCheck((z.stride(0) % 4 == 0), "2D z stride(0) must be 8-byte aligned");
      z_stride_m = z.stride(0);
      z_stride_h = 128;
    } else {
      RuntimeCheck(false, "z must be 2D [M, K] or 3D [M, K/128, 128]");
    }

    const uint32_t n_blocks = (N + 63u) >> 6;
    const uint32_t total_chunks = K >> 7;
    uint32_t split_k = (split_k_req <= 0) ? 6u : static_cast<uint32_t>(split_k_req);
    if (split_k > total_chunks) split_k = total_chunks;
    if (split_k > 1u) {
      RuntimeCheck(
          static_cast<int64_t>(n_blocks) <= C_.unwrap(),
          "counters scratch too small for n_blocks");
      RuntimeCheck(
          static_cast<int64_t>(n_blocks) * split_k * M * 64 <= P_.unwrap(),
          "partials scratch too small for (n_blocks, split_k, M)");
    }

    const rowwise_out_fuse_tc::Params params{
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .z = static_cast<const __nv_bfloat16*>(z.data_ptr()),
        .norm_w = norm_w.data_ptr(),
        .w = static_cast<const uint8_t*>(w.data_ptr()),
        .s = static_cast<const float*>(s.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .partials = static_cast<float*>(partials.data_ptr()),
        .counters = static_cast<int32_t*>(counters.data_ptr()),
        .z_stride_m = z_stride_m,
        .z_stride_h = z_stride_h,
        .eps = static_cast<float>(eps),
        .M = M,
        .N = N,
        .K = K,
        .gate_head_dim = 128u,
        .split_k = split_k,
    };

    const auto dev = device.unwrap();
    const dim3 grid(n_blocks, split_k);
    if (is_type<fp32_t>(nw_dtype.unwrap())) {
      if (is_sigmoid) {
        LaunchKernel(grid, 128, dev).enable_pdl(kUsePDL)(
            rowwise_out_fuse_tc::rowwise_fp8_out_fuse_tc_kernel<true, kUsePDL, true, true>,
            params);
      } else {
        LaunchKernel(grid, 128, dev).enable_pdl(kUsePDL)(
            rowwise_out_fuse_tc::rowwise_fp8_out_fuse_tc_kernel<true, kUsePDL, true, false>,
            params);
      }
    } else {
      if (is_sigmoid) {
        LaunchKernel(grid, 128, dev).enable_pdl(kUsePDL)(
            rowwise_out_fuse_tc::rowwise_fp8_out_fuse_tc_kernel<true, kUsePDL, false, true>,
            params);
      } else {
        LaunchKernel(grid, 128, dev).enable_pdl(kUsePDL)(
            rowwise_out_fuse_tc::rowwise_fp8_out_fuse_tc_kernel<true, kUsePDL, false, false>,
            params);
      }
    }
  }

  static void run_qsa_sigmoid_out(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView gate,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView s,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView partials,
      const tvm::ffi::TensorView counters,
      int64_t gate_head_dim,
      int64_t gate_stride_m,
      int64_t gate_stride_h,
      int64_t split_k_req) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto N_ = SymbolicSize{"N"};
    auto K_ = SymbolicSize{"K"};
    auto P_ = SymbolicSize{"P"};
    auto C_ = SymbolicSize{"C"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, K_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({N_, K_}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w);
    TensorMatcher({N_}).with_dtype<fp32_t>().with_device(device).verify(s);
    TensorMatcher({M_, N_}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({P_}).with_dtype<fp32_t>().with_device(device).verify(partials);
    TensorMatcher({C_}).with_dtype<int32_t>().with_device(device).verify(counters);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t N = static_cast<uint32_t>(N_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());
    RuntimeCheck(M >= 1u && M <= 16u, "M must be in 1..16");
    RuntimeCheck(N > 0u, "N must be positive");
    RuntimeCheck(K > 0u && (K % 128u) == 0u, "K must be a positive multiple of 128");
    RuntimeCheck(
        (reinterpret_cast<uintptr_t>(x.data_ptr()) % 8u) == 0u,
        "x must be 8-byte aligned");
    RuntimeCheck(
        (reinterpret_cast<uintptr_t>(w.data_ptr()) % 16u) == 0u,
        "w must be 16-byte aligned");

    RuntimeCheck(is_type<bf16_t>(gate.dtype()), "gate must be bf16");
    RuntimeCheck(
        gate.device().device_type == kDLCUDA && gate.device().device_id == device.unwrap().device_id,
        "gate must be on same CUDA device");
    RuntimeCheck(
        (reinterpret_cast<uintptr_t>(gate.data_ptr()) % 8u) == 0u,
        "gate must be 8-byte aligned");
    RuntimeCheck(
        gate_head_dim > 0 && (static_cast<int64_t>(K) % gate_head_dim) == 0 &&
            (gate_head_dim % 4) == 0,
        "gate_head_dim must divide K and be a multiple of 4");
    RuntimeCheck(
        (gate_stride_m % 4 == 0) && (gate_stride_h % 4 == 0),
        "gate strides must be 8-byte (4-bf16) aligned");

    const uint32_t n_blocks = (N + 63u) >> 6;
    const uint32_t total_chunks = K >> 7;
    uint32_t split_k = (split_k_req <= 0) ? 6u : static_cast<uint32_t>(split_k_req);
    if (split_k > total_chunks) split_k = total_chunks;
    if (split_k > 1u) {
      RuntimeCheck(
          static_cast<int64_t>(n_blocks) <= C_.unwrap(),
          "counters scratch too small for n_blocks");
      RuntimeCheck(
          static_cast<int64_t>(n_blocks) * split_k * M * 64 <= P_.unwrap(),
          "partials scratch too small for (n_blocks, split_k, M)");
    }

    const rowwise_out_fuse_tc::Params params{
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .z = static_cast<const __nv_bfloat16*>(gate.data_ptr()),
        .norm_w = nullptr,
        .w = static_cast<const uint8_t*>(w.data_ptr()),
        .s = static_cast<const float*>(s.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .partials = static_cast<float*>(partials.data_ptr()),
        .counters = static_cast<int32_t*>(counters.data_ptr()),
        .z_stride_m = gate_stride_m,
        .z_stride_h = gate_stride_h,
        .eps = 0.0f,
        .M = M,
        .N = N,
        .K = K,
        .gate_head_dim = static_cast<uint32_t>(gate_head_dim),
        .split_k = split_k,
    };

    const auto dev = device.unwrap();
    const dim3 grid(n_blocks, split_k);
    LaunchKernel(grid, 128, dev).enable_pdl(kUsePDL)(
        rowwise_out_fuse_tc::rowwise_fp8_out_fuse_tc_kernel<false, kUsePDL, false, false>,
        params);
  }
};

}  // namespace sglang
