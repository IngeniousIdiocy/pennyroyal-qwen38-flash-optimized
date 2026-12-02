#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cstdint>

namespace sglang {

struct HcCombineNormParams {
  const __nv_bfloat16* __restrict__ block_output;     // [M, H]
  const __nv_bfloat16* __restrict__ residual;         // [M, HC * H]
  const __nv_bfloat16* __restrict__ normed_residual;  // [M, HC * H]
  const __nv_bfloat16* __restrict__ inject_weight;    // [HC, HC * H]
  const __nv_bfloat16* __restrict__ next_norm_weight; // [HC * H]
  __nv_bfloat16* __restrict__ out_residual;           // [M, HC * H]
  __nv_bfloat16* __restrict__ out_normed;             // [M, HC * H]
  float* __restrict__ partials;                       // [M, 8, HC]
  float eps;
};

// Stage 1: identical fast 32-CTA gate dot per token (reuses exact hc_combine_gate_kernel pattern)
template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL>
__global__ __launch_bounds__(32) void hc_cn_gate_kernel(
    const HcCombineNormParams __grid_constant__ params) {
  using namespace device;
  constexpr int64_t kRowSize = kHcCount * kHiddenSize;  // 10240
  constexpr uint32_t kSplit = 8;
  constexpr uint32_t kRefThreads = 256;
  constexpr uint32_t kVecsPerThread = (kRowSize / 8) / kRefThreads;  // 5

  const uint32_t m = blockIdx.x;
  const uint32_t split = blockIdx.y / kHcCount;
  const uint32_t c = blockIdx.y % kHcCount;
  const uint32_t ref_tid = split * 32 + threadIdx.x;

  const __nv_bfloat16* n_ptr = params.normed_residual + static_cast<int64_t>(m) * kRowSize;
  const __nv_bfloat16* wc_ptr = params.inject_weight + static_cast<int64_t>(c) * kRowSize;

  PDLWaitPrimary<kUsePDL>();

  float sum = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < kVecsPerThread; ++j) {
    const uint32_t idx = (ref_tid + j * kRefThreads) * 8;
    const uint4 nv = __ldg(reinterpret_cast<const uint4*>(n_ptr + idx));
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wc_ptr + idx));
    const __nv_bfloat162* n2 = reinterpret_cast<const __nv_bfloat162*>(&nv);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 nf = __bfloat1622float2(n2[i]);
      float2 wf = __bfloat1622float2(w2[i]);
      sum = fmaf(nf.x, wf.x, sum);
      sum = fmaf(nf.y, wf.y, sum);
    }
  }
  sum = warp::reduce_sum(sum);
  if (threadIdx.x == 0) {
    params.partials[(static_cast<int64_t>(m) * kSplit + split) * kHcCount + c] = sum;
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Stage 2: Fused hc_combine_apply + grouped_gemma_rmsnorm!
// Grid: dim3(M, HC) = 4*M CTAs (matches grouped_gemma_rmsnorm!), Block: 160 threads (5 warps).
// Each thread owns 16 contiguous bf16 elements (2 uint4 = 32B) of branch c (160 * 16 = 2560 exact!).
// Computes new_r = r + a_c * y, writes out_residual, computes per-branch variance in registers,
// normalizes with (1 + next_norm_weight), and writes out_normed — ZERO extra kernel, ZERO re-read!
template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL>
__global__ __launch_bounds__(160) void hc_cn_apply_norm_kernel(
    const HcCombineNormParams __grid_constant__ params) {
  using namespace device;
  static_assert(kHiddenSize == 2560 && kHcCount == 4);
  constexpr int64_t kRowSize = kHcCount * kHiddenSize;  // 10240
  constexpr uint32_t kSplit = 8;

  const uint32_t m = blockIdx.x;
  const uint32_t c = blockIdx.y;  // 0..3
  const uint32_t tid = threadIdx.x;  // 0..159
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  PDLWaitPrimary<kUsePDL>();

  float total = 0.0f;
#pragma unroll
  for (uint32_t s = 0; s < kSplit; ++s) {
    total += params.partials[(static_cast<int64_t>(m) * kSplit + s) * kHcCount + c];
  }
  const float a = 2.0f / (1.0f + __expf(-total * 0.25f));

  const int64_t branch_off = c * kHiddenSize + static_cast<int64_t>(tid) * 16;
  const __nv_bfloat16* r_ptr = params.residual + static_cast<int64_t>(m) * kRowSize + branch_off;
  const __nv_bfloat16* y_ptr = params.block_output + static_cast<int64_t>(m) * kHiddenSize + static_cast<int64_t>(tid) * 16;
  const __nv_bfloat16* nw_ptr = params.next_norm_weight + branch_off;
  __nv_bfloat16* out_r_ptr = params.out_residual + static_cast<int64_t>(m) * kRowSize + branch_off;
  __nv_bfloat16* out_n_ptr = params.out_normed + static_cast<int64_t>(m) * kRowSize + branch_off;

  const uint4 r0 = *reinterpret_cast<const uint4*>(r_ptr);
  const uint4 r1 = *reinterpret_cast<const uint4*>(r_ptr + 8);
  const uint4 y0 = *reinterpret_cast<const uint4*>(y_ptr);
  const uint4 y1 = *reinterpret_cast<const uint4*>(y_ptr + 8);
  const uint4 nw0 = __ldg(reinterpret_cast<const uint4*>(nw_ptr));
  const uint4 nw1 = __ldg(reinterpret_cast<const uint4*>(nw_ptr + 8));

  const __nv_bfloat162* r0_2 = reinterpret_cast<const __nv_bfloat162*>(&r0);
  const __nv_bfloat162* r1_2 = reinterpret_cast<const __nv_bfloat162*>(&r1);
  const __nv_bfloat162* y0_2 = reinterpret_cast<const __nv_bfloat162*>(&y0);
  const __nv_bfloat162* y1_2 = reinterpret_cast<const __nv_bfloat162*>(&y1);

  float vals[16];
  uint4 out_r0, out_r1;
  __nv_bfloat162* or0_2 = reinterpret_cast<__nv_bfloat162*>(&out_r0);
  __nv_bfloat162* or1_2 = reinterpret_cast<__nv_bfloat162*>(&out_r1);

  float sq_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 rf = __bfloat1622float2(r0_2[i]);
    float2 yf = __bfloat1622float2(y0_2[i]);
    float vx = fmaf(a, yf.x, rf.x);
    float vy = fmaf(a, yf.y, rf.y);
    // Round to bf16 to match exact residual stored & read by standalone norm!
    __nv_bfloat162 b2 = __floats2bfloat162_rn(vx, vy);
    or0_2[i] = b2;
    float2 bf = __bfloat1622float2(b2);
    vals[2 * i] = bf.x;
    vals[2 * i + 1] = bf.y;
    sq_sum = fmaf(bf.x, bf.x, sq_sum);
    sq_sum = fmaf(bf.y, bf.y, sq_sum);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 rf = __bfloat1622float2(r1_2[i]);
    float2 yf = __bfloat1622float2(y1_2[i]);
    float vx = fmaf(a, yf.x, rf.x);
    float vy = fmaf(a, yf.y, rf.y);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(vx, vy);
    or1_2[i] = b2;
    float2 bf = __bfloat1622float2(b2);
    vals[8 + 2 * i] = bf.x;
    vals[8 + 2 * i + 1] = bf.y;
    sq_sum = fmaf(bf.x, bf.x, sq_sum);
    sq_sum = fmaf(bf.y, bf.y, sq_sum);
  }

  *reinterpret_cast<uint4*>(out_r_ptr) = out_r0;
  *reinterpret_cast<uint4*>(out_r_ptr + 8) = out_r1;

  // Per-branch variance reduction across 5 warps
  sq_sum = warp::reduce_sum(sq_sum);
  __shared__ float smem[5];
  if (lane == 0) smem[warp_id] = sq_sum;
  __syncthreads();
  const float mean_sq = (smem[0] + smem[1] + smem[2] + smem[3] + smem[4]) * (1.0f / static_cast<float>(kHiddenSize));
  const float inv_rms = rsqrtf(mean_sq + params.eps);

  const __nv_bfloat162* nw0_2 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
  const __nv_bfloat162* nw1_2 = reinterpret_cast<const __nv_bfloat162*>(&nw1);
  uint4 out_n0, out_n1;
  __nv_bfloat162* on0_2 = reinterpret_cast<__nv_bfloat162*>(&out_n0);
  __nv_bfloat162* on1_2 = reinterpret_cast<__nv_bfloat162*>(&out_n1);

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 wf = __bfloat1622float2(nw0_2[i]);
    float nx = vals[2 * i] * inv_rms * (1.0f + wf.x);
    float ny = vals[2 * i + 1] * inv_rms * (1.0f + wf.y);
    on0_2[i] = __floats2bfloat162_rn(nx, ny);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 wf = __bfloat1622float2(nw1_2[i]);
    float nx = vals[8 + 2 * i] * inv_rms * (1.0f + wf.x);
    float ny = vals[8 + 2 * i + 1] * inv_rms * (1.0f + wf.y);
    on1_2[i] = __floats2bfloat162_rn(nx, ny);
  }

  *reinterpret_cast<uint4*>(out_n_ptr) = out_n0;
  *reinterpret_cast<uint4*>(out_n_ptr + 8) = out_n1;

  PDLTriggerSecondary<kUsePDL>();
}

// Single-kernel combine+norm when alpha[M, 4] was precomputed inside hc_mix_single_v7_fp8_kernel!
// Eliminates hc_cn_gate_kernel completely (95+ launches/step)!
template <int kHc, int kHiddenSize, bool kUsePDL>
__global__ __launch_bounds__(160) void hc_cn_apply_norm_precomputed_kernel(
    const __nv_bfloat16* __restrict__ block_output,
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ alpha,
    const __nv_bfloat16* __restrict__ next_norm_weight,
    __nv_bfloat16* __restrict__ out_residual,
    __nv_bfloat16* __restrict__ out_normed,
    float eps) {
  using namespace device;
  const uint32_t m = blockIdx.x;
  const uint32_t b = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;

  // Hoist only immutable static norm weights before PDLWaitPrimary.
  const uint32_t col = tid * 16;
  const int64_t r_off = static_cast<int64_t>(m) * (kHc * kHiddenSize) + b * kHiddenSize + col;
  const int64_t y_off = static_cast<int64_t>(m) * kHiddenSize + col;

  const uint4 nw0 = __ldg(reinterpret_cast<const uint4*>(next_norm_weight + b * kHiddenSize + col));
  const uint4 nw1 = __ldg(reinterpret_cast<const uint4*>(next_norm_weight + b * kHiddenSize + col + 8));

  PDLWaitPrimary<kUsePDL>();

  // Coherent global loads (no __ldg read-only cache) on all dynamic activation buffers.
  const float a = alpha[m * kHc + b];
  const uint4 r0 = *reinterpret_cast<const uint4*>(residual + r_off);
  const uint4 r1 = *reinterpret_cast<const uint4*>(residual + r_off + 8);
  const uint4 y0 = *reinterpret_cast<const uint4*>(block_output + y_off);
  const uint4 y1 = *reinterpret_cast<const uint4*>(block_output + y_off + 8);

  const __nv_bfloat162* r0_2 = reinterpret_cast<const __nv_bfloat162*>(&r0);
  const __nv_bfloat162* r1_2 = reinterpret_cast<const __nv_bfloat162*>(&r1);
  const __nv_bfloat162* y0_2 = reinterpret_cast<const __nv_bfloat162*>(&y0);
  const __nv_bfloat162* y1_2 = reinterpret_cast<const __nv_bfloat162*>(&y1);

  float vals[16];
  uint4 out_r0, out_r1;
  __nv_bfloat162* or0_2 = reinterpret_cast<__nv_bfloat162*>(&out_r0);
  __nv_bfloat162* or1_2 = reinterpret_cast<__nv_bfloat162*>(&out_r1);

  float sq_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 rf = __bfloat1622float2(r0_2[i]);
    float2 yf = __bfloat1622float2(y0_2[i]);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(fmaf(a, yf.x, rf.x), fmaf(a, yf.y, rf.y));
    or0_2[i] = b2;
    float2 bf = __bfloat1622float2(b2);
    vals[2 * i] = bf.x;
    vals[2 * i + 1] = bf.y;
    sq_sum = fmaf(bf.x, bf.x, fmaf(bf.y, bf.y, sq_sum));
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 rf = __bfloat1622float2(r1_2[i]);
    float2 yf = __bfloat1622float2(y1_2[i]);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(fmaf(a, yf.x, rf.x), fmaf(a, yf.y, rf.y));
    or1_2[i] = b2;
    float2 bf = __bfloat1622float2(b2);
    vals[8 + 2 * i] = bf.x;
    vals[8 + 2 * i + 1] = bf.y;
    sq_sum = fmaf(bf.x, bf.x, fmaf(bf.y, bf.y, sq_sum));
  }

  *reinterpret_cast<uint4*>(out_residual + r_off) = out_r0;
  *reinterpret_cast<uint4*>(out_residual + r_off + 8) = out_r1;

  sq_sum = warp::reduce_sum(sq_sum);
  __shared__ float smem[5];
  if (lane == 0) smem[warp_id] = sq_sum;
  __syncthreads();
  const float inv_rms = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3] + smem[4]) * (1.0f / static_cast<float>(kHiddenSize)) + eps);

  const __nv_bfloat162* nw0_2 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
  const __nv_bfloat162* nw1_2 = reinterpret_cast<const __nv_bfloat162*>(&nw1);
  uint4 out_n0, out_n1;
  __nv_bfloat162* on0_2 = reinterpret_cast<__nv_bfloat162*>(&out_n0);
  __nv_bfloat162* on1_2 = reinterpret_cast<__nv_bfloat162*>(&out_n1);

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 wf = __bfloat1622float2(nw0_2[i]);
    on0_2[i] = __floats2bfloat162_rn(vals[2 * i] * inv_rms * (1.0f + wf.x), vals[2 * i + 1] * inv_rms * (1.0f + wf.y));
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 wf = __bfloat1622float2(nw1_2[i]);
    on1_2[i] = __floats2bfloat162_rn(vals[8 + 2 * i] * inv_rms * (1.0f + wf.x), vals[8 + 2 * i + 1] * inv_rms * (1.0f + wf.y));
  }

  *reinterpret_cast<uint4*>(out_normed + r_off) = out_n0;
  *reinterpret_cast<uint4*>(out_normed + r_off + 8) = out_n1;

  PDLTriggerSecondary<kUsePDL>();
}

// Single-launch fused HC combine + per-branch Gemma RMSNorm for large-M prefill (M > 32).
// Grid: M CTAs (one per token), Block: 256 threads = 8 warps = 4 branches x 2 warps (64 threads/branch).
// Each thread owns 5 contiguous-warp-striped uint4 vectors (40 bf16 elems) inside its branch
// (64 * 40 = 2560 exact): Phase 1 reads normed_residual once to compute the 4 gate scalars;
// Phase 2 updates residual, stores out_residual, and accumulates per-branch sum-of-squares on the
// bf16-rounded residual in registers; Phase 3 reduces each branch across its 2 warps and writes
// out_normed without re-reading out_residual from HBM.
template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL>
__global__ __launch_bounds__(256) void hc_combine_norm_prefill_kernel(
    const __nv_bfloat16* __restrict__ block_output,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ normed_residual,
    const __nv_bfloat16* __restrict__ inject_weight,
    const __nv_bfloat16* __restrict__ next_norm_weight,
    __nv_bfloat16* __restrict__ out_residual,
    __nv_bfloat16* __restrict__ out_normed,
    float eps) {
  using namespace device;
  static_assert(kHcCount == 4 && kHiddenSize == 2560);
  constexpr int64_t kRowSize = kHcCount * kHiddenSize;  // 10240
  constexpr uint32_t kNumWarps = 8;
  constexpr uint32_t kThreadsPerBranch = 64;
  constexpr uint32_t kVecsPerThread = (kHiddenSize / 8) / kThreadsPerBranch;  // 5

  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint32_t branch = tid >> 6;        // 0..3
  const uint32_t local_tid = tid & 63;     // 0..63
  const int64_t row_off = static_cast<int64_t>(m) * kRowSize;
  const int64_t y_row_off = static_cast<int64_t>(m) * kHiddenSize;

  PDLWaitPrimary<kUsePDL>();

  // Phase 1: gate values a_c = 2 * sigmoid(dot(normed_residual[m, :], inject_weight[c, :]) / 4).
  uint4 n_vec[kVecsPerThread];
#pragma unroll
  for (uint32_t j = 0; j < kVecsPerThread; ++j) {
    const uint32_t col_in_row = branch * kHiddenSize + (local_tid + j * kThreadsPerBranch) * 8;
    n_vec[j] = *reinterpret_cast<const uint4*>(normed_residual + row_off + col_in_row);
  }

  __shared__ float gate_smem[kHcCount][kNumWarps];
#pragma unroll
  for (int c = 0; c < kHcCount; ++c) {
    const __nv_bfloat16* wc_ptr = inject_weight + static_cast<int64_t>(c) * kRowSize;
    float sum = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kVecsPerThread; ++j) {
      const uint32_t col_in_row = branch * kHiddenSize + (local_tid + j * kThreadsPerBranch) * 8;
      const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wc_ptr + col_in_row));
      const __nv_bfloat162* n2 = reinterpret_cast<const __nv_bfloat162*>(&n_vec[j]);
      const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 nf = __bfloat1622float2(n2[i]);
        float2 wf = __bfloat1622float2(w2[i]);
        sum = fmaf(nf.x, wf.x, sum);
        sum = fmaf(nf.y, wf.y, sum);
      }
    }
    sum = warp::reduce_sum(sum);
    if (lane == 0) {
      gate_smem[c][warp_id] = sum;
    }
  }
  __syncthreads();

  __shared__ float a_shared[kHcCount];
  if (tid < kHcCount) {
    float total = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kNumWarps; ++w) {
      total += gate_smem[tid][w];
    }
    a_shared[tid] = 2.0f / (1.0f + __expf(-total * 0.25f));
  }
  __syncthreads();

  // Phase 2: combine residual + a_branch * block_output, store out_residual, accumulate sq_sum.
  const float a = a_shared[branch];
  uint4 r_rounded[kVecsPerThread];
  float sq_sum = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < kVecsPerThread; ++j) {
    const uint32_t col_in_branch = (local_tid + j * kThreadsPerBranch) * 8;
    const uint32_t col_in_row = branch * kHiddenSize + col_in_branch;
    const uint4 rv = *reinterpret_cast<const uint4*>(residual + row_off + col_in_row);
    const uint4 yv = *reinterpret_cast<const uint4*>(block_output + y_row_off + col_in_branch);
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&yv);
    uint4 out_r;
    __nv_bfloat162* or2 = reinterpret_cast<__nv_bfloat162*>(&out_r);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 rf = __bfloat1622float2(r2[i]);
      float2 yf = __bfloat1622float2(y2[i]);
      __nv_bfloat162 b2 = __floats2bfloat162_rn(fmaf(a, yf.x, rf.x), fmaf(a, yf.y, rf.y));
      or2[i] = b2;
      float2 bf = __bfloat1622float2(b2);
      sq_sum = fmaf(bf.x, bf.x, fmaf(bf.y, bf.y, sq_sum));
    }
    *reinterpret_cast<uint4*>(out_residual + row_off + col_in_row) = out_r;
    r_rounded[j] = out_r;
  }

  // Phase 3: per-branch RMSNorm across each branch's 2 warps, store out_normed.
  sq_sum = warp::reduce_sum(sq_sum);
  __shared__ float sq_smem[kNumWarps];
  if (lane == 0) {
    sq_smem[warp_id] = sq_sum;
  }
  __syncthreads();

  const float branch_sq = sq_smem[branch * 2] + sq_smem[branch * 2 + 1];
  const float inv_rms = rsqrtf(branch_sq * (1.0f / static_cast<float>(kHiddenSize)) + eps);

#pragma unroll
  for (uint32_t j = 0; j < kVecsPerThread; ++j) {
    const uint32_t col_in_row = branch * kHiddenSize + (local_tid + j * kThreadsPerBranch) * 8;
    const uint4 nw = __ldg(reinterpret_cast<const uint4*>(next_norm_weight + col_in_row));
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_rounded[j]);
    const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nw);
    uint4 out_n;
    __nv_bfloat162* on2 = reinterpret_cast<__nv_bfloat162*>(&out_n);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 bf = __bfloat1622float2(r2[i]);
      float2 wf = __bfloat1622float2(nw2[i]);
      on2[i] = __floats2bfloat162_rn(bf.x * inv_rms * (1.0f + wf.x), bf.y * inv_rms * (1.0f + wf.y));
    }
    *reinterpret_cast<uint4*>(out_normed + row_off + col_in_row) = out_n;
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct HcCombineNormKernel {
  static void run(
      const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView normed_residual,
      const tvm::ffi::TensorView inject_weight,
      const tvm::ffi::TensorView next_norm_weight,
      const tvm::ffi::TensorView out_residual,
      const tvm::ffi::TensorView out_normed,
      const tvm::ffi::TensorView partials,
      double eps) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M_, 2560}).with_dtype<bf16_t>().with_device(device).verify(block_output);
    TensorMatcher({M_, 10240}).with_dtype<bf16_t>().with_device(device)
        .verify(residual).verify(normed_residual).verify(out_residual).verify(out_normed);
    TensorMatcher({4, 10240}).with_dtype<bf16_t>().with_device(device).verify(inject_weight);
    TensorMatcher({10240}).with_dtype<bf16_t>().with_device(device).verify(next_norm_weight);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const HcCombineNormParams params{
        .block_output = static_cast<const __nv_bfloat16*>(block_output.data_ptr()),
        .residual = static_cast<const __nv_bfloat16*>(residual.data_ptr()),
        .normed_residual = static_cast<const __nv_bfloat16*>(normed_residual.data_ptr()),
        .inject_weight = static_cast<const __nv_bfloat16*>(inject_weight.data_ptr()),
        .next_norm_weight = static_cast<const __nv_bfloat16*>(next_norm_weight.data_ptr()),
        .out_residual = static_cast<__nv_bfloat16*>(out_residual.data_ptr()),
        .out_normed = static_cast<__nv_bfloat16*>(out_normed.data_ptr()),
        .partials = static_cast<float*>(partials.data_ptr()),
        .eps = static_cast<float>(eps),
    };
    const auto dev = device.unwrap();
    LaunchKernel(dim3(M, 32, 1), 32, dev).enable_pdl(kUsePDL)(
        hc_cn_gate_kernel<4, 2560, kUsePDL>, params);
    LaunchKernel(dim3(M, 4, 1), 160, dev).enable_pdl(kUsePDL)(
        hc_cn_apply_norm_kernel<4, 2560, kUsePDL>, params);
  }

  static void run_precomputed(
      const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView alpha,
      const tvm::ffi::TensorView next_norm_weight,
      const tvm::ffi::TensorView out_residual,
      const tvm::ffi::TensorView out_normed,
      double eps) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M_, 2560}).with_dtype<bf16_t>().with_device(device).verify(block_output);
    TensorMatcher({M_, 10240}).with_dtype<bf16_t>().with_device(device)
        .verify(residual).verify(out_residual).verify(out_normed);
    TensorMatcher({M_, 4}).with_dtype<fp32_t>().with_device(device).verify(alpha);
    TensorMatcher({10240}).with_dtype<bf16_t>().with_device(device).verify(next_norm_weight);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    LaunchKernel(dim3(M, 4, 1), 160, device.unwrap()).enable_pdl(kUsePDL)(
        hc_cn_apply_norm_precomputed_kernel<4, 2560, kUsePDL>,
        static_cast<const __nv_bfloat16*>(block_output.data_ptr()),
        static_cast<const __nv_bfloat16*>(residual.data_ptr()),
        static_cast<const float*>(alpha.data_ptr()),
        static_cast<const __nv_bfloat16*>(next_norm_weight.data_ptr()),
        static_cast<__nv_bfloat16*>(out_residual.data_ptr()),
        static_cast<__nv_bfloat16*>(out_normed.data_ptr()),
        static_cast<float>(eps));
  }

  static void run_large_m(
      const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView normed_residual,
      const tvm::ffi::TensorView inject_weight,
      const tvm::ffi::TensorView next_norm_weight,
      const tvm::ffi::TensorView out_residual,
      const tvm::ffi::TensorView out_normed,
      double eps) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M_, 2560}).with_dtype<bf16_t>().with_device(device).verify(block_output);
    TensorMatcher({M_, 10240}).with_dtype<bf16_t>().with_device(device)
        .verify(residual).verify(normed_residual).verify(out_residual).verify(out_normed);
    TensorMatcher({4, 10240}).with_dtype<bf16_t>().with_device(device).verify(inject_weight);
    TensorMatcher({10240}).with_dtype<bf16_t>().with_device(device).verify(next_norm_weight);

    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    if (M == 0) {
      return;
    }
    LaunchKernel(M, 256, device.unwrap()).enable_pdl(kUsePDL)(
        hc_combine_norm_prefill_kernel<4, 2560, kUsePDL>,
        static_cast<const __nv_bfloat16*>(block_output.data_ptr()),
        static_cast<const __nv_bfloat16*>(residual.data_ptr()),
        static_cast<const __nv_bfloat16*>(normed_residual.data_ptr()),
        static_cast<const __nv_bfloat16*>(inject_weight.data_ptr()),
        static_cast<const __nv_bfloat16*>(next_norm_weight.data_ptr()),
        static_cast<__nv_bfloat16*>(out_residual.data_ptr()),
        static_cast<__nv_bfloat16*>(out_normed.data_ptr()),
        static_cast<float>(eps));
  }
};

}  // namespace sglang
