// Radix-select fast top-k, adapted from sgl-kernel's AOT topk.cu (itself
// adapted from tilelang's topk_selector). Ported to the JIT layer so that
// kTopK = 512 support ships with the sglang python package instead of
// requiring an sgl-kernel wheel release.
//
// Semantics match the AOT fast_topk_v2 op: for each row b, select the
// kTopK largest scores in [row_starts[b], row_starts[b] + lengths[b]) and
// write their indices relative to row_starts[b]. Output order within a row
// is unspecified (atomic collection order), matching the AOT kernel.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang {

namespace fast_topk_detail {

constexpr uint32_t kThreadsPerBlock = 1024;
// Each radix pass needs at most ~kTopK candidates in the threshold bin, so
// 4K entries per round (2 rounds = 8K entries = 32KB) is sufficient.
constexpr size_t kSmemBytes = 8 * 1024 * sizeof(uint32_t);  // 32KB

struct FastTopKParams {
  const float* __restrict__ input;         // [B, input_stride]
  const int32_t* __restrict__ row_starts;  // [B]
  int32_t* __restrict__ indices;           // [B, kTopK]
  const int32_t* __restrict__ lengths;     // [B]
  int64_t input_stride;
};

SGL_DEVICE auto convert_to_uint8(float x) -> uint8_t {
  const __half h = __float2half_rn(x);
  const uint16_t bits = __half_as_ushort(h);
  const uint16_t key = (bits & 0x8000) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits | 0x8000);
  return static_cast<uint8_t>(key >> 8);
}

SGL_DEVICE auto convert_to_uint32(float x) -> uint32_t {
  const uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// When length <= kTopK, write the indices directly.
template <int kTopK>
SGL_DEVICE void naive_topk(const float* __restrict__ score, int32_t* __restrict__ indice, int32_t length) {
  const auto tid = threadIdx.x;
  for (int i = tid; i < kTopK; i += kThreadsPerBlock) {
    indice[i] = (i < length) ? i : -1;
  }
}

// Radix-select top-k. Assumes length > kTopK (checked by the caller).
template <int kTopK>
SGL_DEVICE void radix_select_topk(const float* __restrict__ input, int* __restrict__ index, int row_start, int length) {
  int topk = kTopK;
  constexpr auto BLOCK_SIZE = kThreadsPerBlock;
  constexpr auto RADIX = 256;
  constexpr auto SMEM_INPUT_SIZE = kSmemBytes / (2 * sizeof(int));

  alignas(128) __shared__ int s_histogram_buf[2][RADIX + 128];
  alignas(128) __shared__ int s_counter;
  alignas(128) __shared__ int s_threshold_bin_id;
  // Exact-fallback path: refined radix digit selected in each previous
  // round (digit p of convert_to_uint32, bits [24 - 8p, 32 - 8p)).
  alignas(128) __shared__ int s_prefix_bins[4];
  alignas(128) __shared__ int s_num_input[2];

  auto& s_histogram = s_histogram_buf[0];
  // allocate for two rounds
  extern __shared__ int s_input_idx[][SMEM_INPUT_SIZE];

  const int tx = threadIdx.x;

  // stage 1: 8bit coarse histogram
  if (tx < RADIX + 1) s_histogram[tx] = 0;
  __syncthreads();

  for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
    const auto bin = convert_to_uint8(input[idx + row_start]);
    ::atomicAdd(&s_histogram[bin], 1);
  }
  __syncthreads();

  const auto run_cumsum = [&] {
#pragma unroll 8
    for (int i = 0; i < 8; ++i) {
      static_assert(1 << 8 == RADIX);
      if (tx < RADIX) {
        const auto j = 1 << i;
        const auto k = i & 1;
        auto value = s_histogram_buf[k][tx];
        if (tx < RADIX - j) {
          value += s_histogram_buf[k][tx + j];
        }
        s_histogram_buf[k ^ 1][tx] = value;
      }
      __syncthreads();
    }
  };

  run_cumsum();
  if (tx < RADIX && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) {
    s_threshold_bin_id = tx;
    s_num_input[0] = 0;
    s_counter = 0;
  }
  __syncthreads();

  const auto coarse_threshold_bin = s_threshold_bin_id;
  topk -= s_histogram[coarse_threshold_bin + 1];

  if (topk == 0) {
    for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
      const auto bin = static_cast<int>(convert_to_uint8(input[idx + row_start]));
      if (bin > coarse_threshold_bin) {
        const auto pos = ::atomicAdd(&s_counter, 1);
        index[pos] = idx;
      }
    }
    __syncthreads();
    return;
  } else {
    __syncthreads();
    if (tx < RADIX + 1) {
      s_histogram[tx] = 0;
    }
    __syncthreads();

    for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
      const auto raw_input = input[idx + row_start];
      const auto bin = static_cast<int>(convert_to_uint8(raw_input));
      if (bin > coarse_threshold_bin) {
        const auto pos = ::atomicAdd(&s_counter, 1);
        index[pos] = idx;
      } else if (bin == coarse_threshold_bin) {
        const auto pos = ::atomicAdd(&s_num_input[0], 1);
        // fuse the histogram computation here
        if (pos < int(SMEM_INPUT_SIZE)) {
          s_input_idx[0][pos] = idx;
          const auto bin = convert_to_uint32(raw_input);
          const auto sub_bin = (bin >> 24) & 0xFF;
          ::atomicAdd(&s_histogram[sub_bin], 1);
        }
      }
    }
    __syncthreads();
  }

  // The staging buffer is a capacity bound, not a correctness bound: a
  // concentrated row can place far more than SMEM_INPUT_SIZE candidates in
  // the threshold bin (sgl-project/sglang#36807). Overflowing candidates
  // were dropped above *together with* their fused histogram contributions,
  // so the staged subset no longer represents the threshold-bin population.
  // Detect the overflow and refine from a full-row rescan instead; the fast
  // path below is unchanged.
  const bool overflow = s_num_input[0] > int(SMEM_INPUT_SIZE);
  if (overflow) {
    if (tx < RADIX + 1) {
      s_histogram[tx] = 0;
    }
    __syncthreads();
    for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
      const auto raw = input[idx + row_start];
      if (static_cast<int>(convert_to_uint8(raw)) == coarse_threshold_bin) {
        ::atomicAdd(&s_histogram[(convert_to_uint32(raw) >> 24) & 0xFF], 1);
      }
    }
    __syncthreads();
  }

  // stage 2: refine with 8bit radix passes
#pragma unroll 4
  for (int round = 0; round < 4; ++round) {
    __shared__ int s_last_remain;
    const auto r_idx = round % 2;

    // clip here to prevent overflow
    const auto _raw_num_input = s_num_input[r_idx];
    const auto num_input = (_raw_num_input < int(SMEM_INPUT_SIZE)) ? _raw_num_input : int(SMEM_INPUT_SIZE);

    run_cumsum();
    if (tx < RADIX && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) {
      s_threshold_bin_id = tx;
      s_prefix_bins[round] = tx;
      s_num_input[r_idx ^ 1] = 0;
      s_last_remain = topk - s_histogram[tx + 1];
    }
    __syncthreads();

    const auto threshold_bin = s_threshold_bin_id;
    topk -= s_histogram[threshold_bin + 1];

    // Overflow fallback: rescan the full row; a candidate qualifies iff its
    // coarse fp16 bin and its refined radix digits so far all match.
    const int scan_len = overflow ? length : num_input;
    if (topk == 0) {
      for (int i = tx; i < scan_len; i += BLOCK_SIZE) {
        int idx;
        if (overflow) {
          idx = i;
          const auto raw = input[idx + row_start];
          if (static_cast<int>(convert_to_uint8(raw)) != coarse_threshold_bin) continue;
          const auto key = convert_to_uint32(raw);
          bool ok = true;
          for (int p = 0; p < round; ++p) {
            if (((key >> (24 - 8 * p)) & 0xFF) != s_prefix_bins[p]) {
              ok = false;
              break;
            }
          }
          if (!ok) continue;
        } else {
          idx = s_input_idx[r_idx][i];
        }
        const auto offset = 24 - round * 8;
        const auto bin = (convert_to_uint32(input[idx + row_start]) >> offset) & 0xFF;
        if (bin > threshold_bin) {
          const auto pos = ::atomicAdd(&s_counter, 1);
          index[pos] = idx;
        }
      }
      __syncthreads();
      break;
    } else {
      __syncthreads();
      if (tx < RADIX + 1) {
        s_histogram[tx] = 0;
      }
      __syncthreads();
      for (int i = tx; i < scan_len; i += BLOCK_SIZE) {
        int idx;
        float raw_input;
        if (overflow) {
          idx = i;
          raw_input = input[idx + row_start];
          if (static_cast<int>(convert_to_uint8(raw_input)) != coarse_threshold_bin) continue;
          const auto key = convert_to_uint32(raw_input);
          bool ok = true;
          for (int p = 0; p < round; ++p) {
            if (((key >> (24 - 8 * p)) & 0xFF) != s_prefix_bins[p]) {
              ok = false;
              break;
            }
          }
          if (!ok) continue;
        } else {
          idx = s_input_idx[r_idx][i];
          raw_input = input[idx + row_start];
        }
        const auto offset = 24 - round * 8;
        const auto bin = (convert_to_uint32(raw_input) >> offset) & 0xFF;
        if (bin > threshold_bin) {
          const auto pos = ::atomicAdd(&s_counter, 1);
          index[pos] = idx;
        } else if (bin == threshold_bin) {
          if (round == 3) {
            const auto pos = ::atomicAdd(&s_last_remain, -1);
            if (pos > 0) {
              index[kTopK - pos] = idx;
            }
          } else if (overflow) {
            // Next round rescans the full row: only the fused histogram
            // contribution is needed, no staging.
            const auto key = convert_to_uint32(raw_input);
            const auto sub_bin = (key >> (offset - 8)) & 0xFF;
            ::atomicAdd(&s_histogram[sub_bin], 1);
          } else {
            const auto pos = ::atomicAdd(&s_num_input[r_idx ^ 1], 1);
            if (pos < int(SMEM_INPUT_SIZE)) {
              // fuse the histogram computation here
              s_input_idx[r_idx ^ 1][pos] = idx;
              const auto bin = convert_to_uint32(raw_input);
              const auto sub_bin = (bin >> (offset - 8)) & 0xFF;
              ::atomicAdd(&s_histogram[sub_bin], 1);
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

template <int kTopK, bool kUsePDL>
__global__ __launch_bounds__(fast_topk_detail::kThreadsPerBlock) void fast_topk_kernel(
    const fast_topk_detail::FastTopKParams __grid_constant__ params) {
  using namespace fast_topk_detail;
  device::PDLWaitPrimary<kUsePDL>();

  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const auto row_start = params.row_starts == nullptr ? 0 : params.row_starts[bid];
  const auto length = params.lengths[bid];
  const auto indice = params.indices + bid * kTopK;
  const auto score = params.input + bid * params.input_stride;
  if (length <= kTopK) {
    naive_topk<kTopK>(score, indice, length);
  } else {
    radix_select_topk<kTopK>(score, indice, row_start, length);
  }

  device::PDLTriggerSecondary<kUsePDL>();
}


// ============================================================================
// SM120 Multi-CTA Split-K exact fast_topk (v14: warp-aggregated hist +
// Stage-2 min/max key tracking + O(1) tie fast-path + adaptive-shift overflow)
//   Stage 1 (grid=(B,S), blk=256, 16KB SMEM): warp-aggregated 12-bit FP16
//           histogram (4096 bins), float4 loads, 128x atomic reduction on runs.
//   Stage 2 (grid=(B,S), blk=256, 6KB SMEM): 1-pass 16-bins/thread scan of
//           global_hist[b], float4 scan buffering >tbin & ==tbin in SMEM,
//           tracks exact global [min_key, max_key] of ==tbin in meta[b, 6..7],
//           always captures >= rem tie indices even on overflow (!cands_fit).
//   Stage 3 (grid=(B,1), blk=256): zeros global_hist[b] & meta[b, 0..7];
//           O(1) tie fast-path when min_key == max_key (zero scans!),
//           warp-shuffle bitonic for n_cand <= 256, SMEM adaptive-shift for
//           n_cand <= 4096, and adaptive-shift float4 warp-hist global refine
//           starting at top_bit = 31 - __clz(max_key ^ min_key) on overflow.
// ============================================================================
constexpr uint32_t kSplitKThreads = 256;
constexpr uint32_t kSplitKBins = 4096;
constexpr uint32_t kSplitKMaxCand = 16384;
constexpr uint32_t kSplitKSmemCap = 4096;
constexpr uint32_t kCollectEqBuf = 1024;
constexpr uint32_t kSplitKMetaStride = 8;

struct FastTopKSplitKParams {
  const float* __restrict__ input;         // [B, input_stride]
  const int32_t* __restrict__ row_starts;  // [B]
  int32_t* __restrict__ indices;           // [B, kTopK]
  const int32_t* __restrict__ lengths;     // [B]
  uint32_t* __restrict__ global_hist;      // [B, 4096], kept zero between calls
  uint32_t* __restrict__ meta;             // [B, 8], kept zero between calls
  int32_t* __restrict__ cand_idx;          // [B, kSplitKMaxCand]
  int64_t input_stride;
  uint32_t num_splits;
};

SGL_DEVICE uint32_t convert_to_uint12_fp16(float x) {
  // Top 12 bits of order-preserving FP32 uint32 key (sign + 8-bit exp + 3-bit mantissa):
  // - Strictly monotonic in float x (0..4095), zero FP16 conversion overhead
  // - Separates 0.0f (bin 0x800) from EVERY positive normal float down to 1.17e-38!
  // - Guarantees max_key ^ min_key < (1u << 20) inside any single bin (<= 20 active bits).
  return convert_to_uint32(x) >> 20;
}

SGL_DEVICE void warp_hist_add_n(uint32_t* s_hist, uint32_t bin, uint32_t per_lane) {
  const uint32_t active = __activemask();
  const uint32_t mask = __match_any_sync(active, bin);
  const uint32_t leader = __ffs(mask) - 1u;
  if ((threadIdx.x & 31u) == leader) {
    ::atomicAdd(&s_hist[bin], __popc(mask) * per_lane);
  }
}

SGL_DEVICE void warp_hist_add_masked(uint32_t* s_hist, uint32_t bin, bool valid) {
  const uint32_t active = __activemask();
  const uint32_t tagged = valid ? bin : 0xFFFFFFFFu;
  const uint32_t mask = __match_any_sync(active, tagged);
  const uint32_t leader = __ffs(mask) - 1u;
  if (valid && ((threadIdx.x & 31u) == leader)) {
    ::atomicAdd(&s_hist[bin], __popc(mask));
  }
}

template <int kTopK>
SGL_DEVICE void naive_topk_256(int32_t* dst, int32_t length) {
  for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(kTopK); i += kSplitKThreads) {
    dst[i] = (static_cast<int32_t>(i) < length) ? static_cast<int32_t>(i) : -1;
  }
}

template <int kTopK, bool kUsePDL>
__global__ __launch_bounds__(kSplitKThreads) void fast_topk_splitk_hist_kernel(
    const FastTopKSplitKParams __grid_constant__ params) {
  const uint32_t b = blockIdx.x;
  const uint32_t s = blockIdx.y;
  const uint32_t S = params.num_splits;
  const uint32_t tid = threadIdx.x;

  device::PDLWaitPrimary<kUsePDL>();

  const int32_t length = params.lengths[b];
  if (length <= kTopK) {
    if (s == 0) {
      naive_topk_256<kTopK>(params.indices + static_cast<int64_t>(b) * kTopK, length);
    }
    device::PDLTriggerSecondary<kUsePDL>();
    return;
  }

  __shared__ uint32_t s_hist[kSplitKBins];
  uint4* s_hist4 = reinterpret_cast<uint4*>(s_hist);
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    s_hist4[i * kSplitKThreads + tid] = make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  const int32_t row_start = params.row_starts == nullptr ? 0 : params.row_starts[b];
  const float* __restrict__ row = params.input + static_cast<int64_t>(b) * params.input_stride + row_start;

  const uint32_t chunk = (static_cast<uint32_t>(length) + S - 1u) / S;
  const uint32_t seg_start = min(s * chunk, static_cast<uint32_t>(length));
  const uint32_t seg_end = min(seg_start + chunk, static_cast<uint32_t>(length));

  const uint32_t addr_mod = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(row + seg_start) >> 2) & 3u);
  const uint32_t align_pad = (4u - addr_mod) & 3u;
  const uint32_t vec_start = min(seg_start + align_pad, seg_end);
  const uint32_t vec_end = vec_start + ((seg_end - vec_start) & ~3u);

  for (uint32_t p = seg_start + tid; p < vec_start; p += kSplitKThreads) {
    warp_hist_add_n(s_hist, convert_to_uint12_fp16(row[p]), 1u);
  }
  const uint32_t n_vec = (vec_end - vec_start) >> 2;
  const float4* __restrict__ row4 = reinterpret_cast<const float4*>(row + vec_start);
  for (uint32_t vi = tid; vi < n_vec; vi += kSplitKThreads) {
    const float4 v = row4[vi];
    const uint32_t b0 = convert_to_uint12_fp16(v.x);
    const uint32_t b1 = convert_to_uint12_fp16(v.y);
    const uint32_t b2 = convert_to_uint12_fp16(v.z);
    const uint32_t b3 = convert_to_uint12_fp16(v.w);
    const uint32_t active = __activemask();
    if (__all_sync(active, (b0 == b1) && (b0 == b2) && (b0 == b3))) {
      warp_hist_add_n(s_hist, b0, 4u);
    } else {
      ::atomicAdd(&s_hist[b0], 1u);
      ::atomicAdd(&s_hist[b1], 1u);
      ::atomicAdd(&s_hist[b2], 1u);
      ::atomicAdd(&s_hist[b3], 1u);
    }
  }
  for (uint32_t p = vec_end + tid; p < seg_end; p += kSplitKThreads) {
    warp_hist_add_n(s_hist, convert_to_uint12_fp16(row[p]), 1u);
  }
  __syncthreads();

  uint32_t* __restrict__ ghist = params.global_hist + static_cast<int64_t>(b) * kSplitKBins;
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t base = (i * kSplitKThreads + tid) * 4u;
    const uint4 hv = s_hist4[i * kSplitKThreads + tid];
    if (hv.x) ::atomicAdd(&ghist[base + 0u], hv.x);
    if (hv.y) ::atomicAdd(&ghist[base + 1u], hv.y);
    if (hv.z) ::atomicAdd(&ghist[base + 2u], hv.z);
    if (hv.w) ::atomicAdd(&ghist[base + 3u], hv.w);
  }
  device::PDLTriggerSecondary<kUsePDL>();
}

template <int kTopK, bool kUsePDL>
__global__ __launch_bounds__(kSplitKThreads) void fast_topk_splitk_collect_kernel(
    const FastTopKSplitKParams __grid_constant__ params) {
  const uint32_t b = blockIdx.x;
  const uint32_t s = blockIdx.y;
  const uint32_t S = params.num_splits;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;

  device::PDLWaitPrimary<kUsePDL>();

  const int32_t length = params.lengths[b];
  if (length <= kTopK) {
    device::PDLTriggerSecondary<kUsePDL>();
    return;
  }

  __shared__ uint32_t s_warp_sums[8];
  __shared__ uint32_t s_wmin[8];
  __shared__ uint32_t s_wmax[8];
  __shared__ uint32_t s_whas[8];
  __shared__ uint32_t s_thresh_bin;
  __shared__ uint32_t s_gt_total;
  __shared__ uint32_t s_eq_cnt;
  __shared__ uint32_t s_loc_gt_cnt;
  __shared__ uint32_t s_loc_eq_cnt;
  __shared__ uint32_t s_glob_gt_base;
  __shared__ uint32_t s_glob_eq_base;
  __shared__ int32_t s_gt_buf[kTopK];
  __shared__ int32_t s_eq_buf[kCollectEqBuf];

  // Single-pass descending prefix scan over 4096 bins: each thread handles 16 bins (4 uint4)
  const uint4* __restrict__ ghist4 =
      reinterpret_cast<const uint4*>(params.global_hist + static_cast<int64_t>(b) * kSplitKBins);
  const uint32_t grp = 255u - tid;  // 255 down to 0
  const uint4 q0 = ghist4[grp * 4u + 0u];
  const uint4 q1 = ghist4[grp * 4u + 1u];
  const uint4 q2 = ghist4[grp * 4u + 2u];
  const uint4 q3 = ghist4[grp * 4u + 3u];
  const uint32_t s3 = q3.w + q3.z + q3.y + q3.x;
  const uint32_t s2 = q2.w + q2.z + q2.y + q2.x;
  const uint32_t s1 = q1.w + q1.z + q1.y + q1.x;
  const uint32_t s0 = q0.w + q0.z + q0.y + q0.x;
  const uint32_t tot16 = s3 + s2 + s1 + s0;

  uint32_t wv = tot16;
#pragma unroll
  for (uint32_t off = 1; off < 32; off <<= 1) {
    uint32_t n = __shfl_up_sync(0xffffffffu, wv, off);
    if (lane >= off) wv += n;
  }
  if (lane == 31) s_warp_sums[warp] = wv;
  if (tid == 0) {
    s_loc_gt_cnt = 0u;
    s_loc_eq_cnt = 0u;
  }
  __syncthreads();

  uint32_t wbase = 0u;
#pragma unroll
  for (uint32_t w = 0; w < 8; ++w) {
    if (w < warp) wbase += s_warp_sums[w];
  }
  const uint32_t excl16 = (wv + wbase) - tot16;
  const uint32_t incl16 = excl16 + tot16;
  if (incl16 >= static_cast<uint32_t>(kTopK) && excl16 < static_cast<uint32_t>(kTopK)) {
    uint32_t acc = excl16;
    uint32_t base4;
    uint4 qsel;
    if (acc + s3 >= static_cast<uint32_t>(kTopK)) {
      base4 = grp * 16u + 12u;
      qsel = q3;
    } else if ((acc += s3) + s2 >= static_cast<uint32_t>(kTopK)) {
      base4 = grp * 16u + 8u;
      qsel = q2;
    } else if ((acc += s2) + s1 >= static_cast<uint32_t>(kTopK)) {
      base4 = grp * 16u + 4u;
      qsel = q1;
    } else {
      acc += s1;
      base4 = grp * 16u + 0u;
      qsel = q0;
    }
    if (acc + qsel.w >= static_cast<uint32_t>(kTopK)) {
      s_thresh_bin = base4 + 3u;
      s_gt_total = acc;
      s_eq_cnt = qsel.w;
    } else if ((acc += qsel.w) + qsel.z >= static_cast<uint32_t>(kTopK)) {
      s_thresh_bin = base4 + 2u;
      s_gt_total = acc;
      s_eq_cnt = qsel.z;
    } else if ((acc += qsel.z) + qsel.y >= static_cast<uint32_t>(kTopK)) {
      s_thresh_bin = base4 + 1u;
      s_gt_total = acc;
      s_eq_cnt = qsel.y;
    } else {
      acc += qsel.y;
      s_thresh_bin = base4 + 0u;
      s_gt_total = acc;
      s_eq_cnt = qsel.x;
    }
  }
  __syncthreads();

  const uint32_t tbin = s_thresh_bin;
  const uint32_t gt_total = s_gt_total;
  const uint32_t rem_u = (gt_total < static_cast<uint32_t>(kTopK)) ? (static_cast<uint32_t>(kTopK) - gt_total) : 0u;
  const bool need_cands = (rem_u > 0u);
  const bool cands_fit = (s_eq_cnt <= kSplitKMaxCand);

  uint32_t* __restrict__ meta_row = params.meta + b * kSplitKMetaStride;
  if (s == 0 && tid == 0) {
    meta_row[2] = tbin;
    meta_row[3] = gt_total;
    meta_row[4] = cands_fit ? 1u : 0u;
    meta_row[5] = s_eq_cnt;
  }

  const int32_t row_start = params.row_starts == nullptr ? 0 : params.row_starts[b];
  const float* __restrict__ row = params.input + static_cast<int64_t>(b) * params.input_stride + row_start;
  int32_t* __restrict__ out_indices = params.indices + static_cast<int64_t>(b) * kTopK;
  int32_t* __restrict__ cand_ptr = params.cand_idx + static_cast<int64_t>(b) * kSplitKMaxCand;
  uint32_t* __restrict__ out_cnt_ptr = meta_row + 0;
  uint32_t* __restrict__ cand_cnt_ptr = meta_row + 1;

  const uint32_t chunk = (static_cast<uint32_t>(length) + S - 1u) / S;
  const uint32_t seg_start = min(s * chunk, static_cast<uint32_t>(length));
  const uint32_t seg_end = min(seg_start + chunk, static_cast<uint32_t>(length));

  uint32_t t_min_key = 0xFFFFFFFFu;
  uint32_t t_max_key = 0u;
  bool t_has_eq = false;

  // Push hits into CTA-local SMEM buffers (zero global atomics in inner loop!)
  // On overflow (!cands_fit), still collect up to rem_u fallback indices for O(1)
  // tie-resolution if min_key == max_key, while tracking exact [min_key, max_key].
  auto push_hit = [&](uint32_t idx, uint32_t bin, float val) {
    if (bin > tbin) {
      const uint32_t pos = ::atomicAdd(&s_loc_gt_cnt, 1u);
      if (pos < static_cast<uint32_t>(kTopK)) {
        s_gt_buf[pos] = static_cast<int32_t>(idx);
      }
    } else if (need_cands && bin == tbin) {
      const uint32_t ck = convert_to_uint32(val);
      t_min_key = min(t_min_key, ck);
      t_max_key = max(t_max_key, ck);
      t_has_eq = true;
      if (cands_fit) {
        const uint32_t pos = ::atomicAdd(&s_loc_eq_cnt, 1u);
        if (pos < kCollectEqBuf) {
          s_eq_buf[pos] = static_cast<int32_t>(idx);
        } else {
          const uint32_t gpos = ::atomicAdd(cand_cnt_ptr, 1u);
          if (gpos < kSplitKMaxCand) {
            cand_ptr[gpos] = static_cast<int32_t>(idx);
          }
        }
      } else if (s_loc_eq_cnt < rem_u) {
        const uint32_t pos = ::atomicAdd(&s_loc_eq_cnt, 1u);
        if (pos < rem_u) {
          if (pos < kCollectEqBuf) {
            s_eq_buf[pos] = static_cast<int32_t>(idx);
          } else {
            const uint32_t gpos = ::atomicAdd(cand_cnt_ptr, 1u);
            if (gpos < kSplitKMaxCand) {
              cand_ptr[gpos] = static_cast<int32_t>(idx);
            }
          }
        }
      }
    }
  };

  const uint32_t addr_mod = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(row + seg_start) >> 2) & 3u);
  const uint32_t align_pad = (4u - addr_mod) & 3u;
  const uint32_t vec_start = min(seg_start + align_pad, seg_end);
  const uint32_t vec_end = vec_start + ((seg_end - vec_start) & ~3u);

  for (uint32_t p = seg_start + tid; p < vec_start; p += kSplitKThreads) {
    const float v = row[p];
    const uint32_t bin = convert_to_uint12_fp16(v);
    if (bin >= tbin) push_hit(p, bin, v);
  }
  const uint32_t n_vec = (vec_end - vec_start) >> 2;
  const float4* __restrict__ row4 = reinterpret_cast<const float4*>(row + vec_start);
  for (uint32_t vi = tid; vi < n_vec; vi += kSplitKThreads) {
    const float4 v = row4[vi];
    const uint32_t b0 = convert_to_uint12_fp16(v.x);
    const uint32_t b1 = convert_to_uint12_fp16(v.y);
    const uint32_t b2 = convert_to_uint12_fp16(v.z);
    const uint32_t b3 = convert_to_uint12_fp16(v.w);
    const uint32_t base_p = vec_start + (vi << 2);
    if (b0 >= tbin) push_hit(base_p + 0u, b0, v.x);
    if (b1 >= tbin) push_hit(base_p + 1u, b1, v.y);
    if (b2 >= tbin) push_hit(base_p + 2u, b2, v.z);
    if (b3 >= tbin) push_hit(base_p + 3u, b3, v.w);
  }
  for (uint32_t p = vec_end + tid; p < seg_end; p += kSplitKThreads) {
    const float v = row[p];
    const uint32_t bin = convert_to_uint12_fp16(v);
    if (bin >= tbin) push_hit(p, bin, v);
  }

  // Warp + CTA reduce exact [min_key, max_key] of ==tbin elements
  uint32_t w_has = __any_sync(0xffffffffu, t_has_eq) ? 1u : 0u;
  uint32_t w_min = t_min_key;
  uint32_t w_max = t_max_key;
#pragma unroll
  for (uint32_t off = 16; off > 0; off >>= 1) {
    w_min = min(w_min, __shfl_xor_sync(0xffffffffu, w_min, off));
    w_max = max(w_max, __shfl_xor_sync(0xffffffffu, w_max, off));
  }
  if (lane == 0) {
    s_whas[warp] = w_has;
    s_wmin[warp] = w_min;
    s_wmax[warp] = w_max;
  }
  __syncthreads();

  // Flush CTA-local SMEM buffers with at most ONE global atomicAdd each
  const uint32_t eq_cap = cands_fit ? kCollectEqBuf : min(rem_u, kCollectEqBuf);
  const uint32_t loc_gt = min(s_loc_gt_cnt, static_cast<uint32_t>(kTopK));
  const uint32_t loc_eq = min(s_loc_eq_cnt, eq_cap);
  if (tid == 0) {
    if (loc_gt > 0u) s_glob_gt_base = ::atomicAdd(out_cnt_ptr, loc_gt);
    if (loc_eq > 0u) {
      if (cands_fit || (*cand_cnt_ptr < rem_u)) {
        s_glob_eq_base = ::atomicAdd(cand_cnt_ptr, loc_eq);
      } else {
        s_glob_eq_base = kSplitKMaxCand;
      }
    }
    uint32_t b_has = 0u;
    uint32_t b_min = 0xFFFFFFFFu;
    uint32_t b_max = 0u;
#pragma unroll
    for (uint32_t w = 0; w < 8; ++w) {
      if (s_whas[w]) {
        b_has = 1u;
        b_min = min(b_min, s_wmin[w]);
        b_max = max(b_max, s_wmax[w]);
      }
    }
    if (b_has) {
      // meta_row[6] stores ~min_key so zero-init is identity for atomicMax!
      ::atomicMax(&meta_row[6], ~b_min);
      ::atomicMax(&meta_row[7], b_max);
    }
  }
  __syncthreads();

  if (loc_gt > 0u) {
    const uint32_t gbase = s_glob_gt_base;
    for (uint32_t i = tid; i < loc_gt; i += kSplitKThreads) {
      out_indices[gbase + i] = s_gt_buf[i];
    }
  }
  if (loc_eq > 0u) {
    const uint32_t gbase = s_glob_eq_base;
    if (gbase < kSplitKMaxCand) {
      for (uint32_t i = tid; i < loc_eq; i += kSplitKThreads) {
        if (gbase + i < kSplitKMaxCand) {
          cand_ptr[gbase + i] = s_eq_buf[i];
        }
      }
    }
  }
  device::PDLTriggerSecondary<kUsePDL>();
}

SGL_DEVICE void bitonic_warp_step(uint32_t& my_k, int32_t& my_v, uint32_t tid, uint32_t k, uint32_t j) {
  const uint32_t ok = __shfl_xor_sync(0xffffffffu, my_k, static_cast<int>(j));
  const int32_t ov = __shfl_xor_sync(0xffffffffu, my_v, static_cast<int>(j));
  const bool want_max = (((tid & k) == 0u) == ((tid & j) == 0u));
  const bool take_other = want_max ? ((ok > my_k) || (ok == my_k && ov > my_v))
                                   : ((ok < my_k) || (ok == my_k && ov < my_v));
  if (take_other) {
    my_k = ok;
    my_v = ov;
  }
}

template <int kTopK, bool kUsePDL>
__global__ __launch_bounds__(kSplitKThreads) void fast_topk_splitk_refine_kernel(
    const FastTopKSplitKParams __grid_constant__ params) {
  const uint32_t b = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;

  device::PDLWaitPrimary<kUsePDL>();

  const int32_t length = params.lengths[b];
  if (length <= kTopK) {
    device::PDLTriggerSecondary<kUsePDL>();
    return;
  }

  // Read meta BEFORE zeroing it for next call
  uint32_t* __restrict__ meta_row = params.meta + b * kSplitKMetaStride;
  const uint32_t n_cand = meta_row[1];
  const uint32_t thresh_bin12 = meta_row[2];
  const uint32_t gt_total = meta_row[3];
  const bool cands_fit = (meta_row[4] != 0u);
  const uint32_t key_min = ~meta_row[6];
  const uint32_t key_max = meta_row[7];
  __syncthreads();

  // Zero global_hist[b] (4096 u32 = 1024 uint4 = 4 uint4/thread) and meta_row[0..7]
  uint4* __restrict__ ghist4 = reinterpret_cast<uint4*>(params.global_hist + static_cast<int64_t>(b) * kSplitKBins);
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    ghist4[i * kSplitKThreads + tid] = make_uint4(0u, 0u, 0u, 0u);
  }
  if (tid < kSplitKMetaStride) {
    meta_row[tid] = 0u;
  }

  int32_t rem = kTopK - static_cast<int32_t>(gt_total);
  if (rem <= 0) {
    device::PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const int32_t row_start = params.row_starts == nullptr ? 0 : params.row_starts[b];
  const float* __restrict__ row = params.input + static_cast<int64_t>(b) * params.input_stride + row_start;
  int32_t* __restrict__ out_indices = params.indices + static_cast<int64_t>(b) * kTopK;
  const int32_t* __restrict__ cand_ptr = params.cand_idx + static_cast<int64_t>(b) * kSplitKMaxCand;

  // Ultra-fast path 0: ALL ==tbin candidates have the exact same FP32 value (e.g. ReLU 0.0)!
  // Stage 2 already captured >= rem valid ==tbin indices in cand_ptr[0..rem-1], even on overflow!
  const uint32_t global_diff = key_max ^ key_min;
  if (global_diff == 0u) {
    for (uint32_t i = tid; i < static_cast<uint32_t>(rem); i += kSplitKThreads) {
      out_indices[gt_total + i] = cand_ptr[i];
    }
    device::PDLTriggerSecondary<kUsePDL>();
    return;
  }

  // Ultra-fast path 1: n_cand <= 32 -> single warp, pure __shfl_xor_sync, ZERO syncthreads!
  if (cands_fit && n_cand <= 32u) {
    if (tid < 32u) {
      uint32_t my_k = 0u;
      int32_t my_v = -1;
      if (tid < n_cand) {
        const int32_t cidx = cand_ptr[tid];
        my_k = convert_to_uint32(row[cidx]);
        my_v = cidx;
      }
#pragma unroll
      for (uint32_t k = 2u; k <= 32u; k <<= 1) {
#pragma unroll
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
          bitonic_warp_step(my_k, my_v, tid, k, j);
        }
      }
      if (tid < static_cast<uint32_t>(rem)) {
        out_indices[gt_total + tid] = my_v;
      }
    }
    device::PDLTriggerSecondary<kUsePDL>();
    return;
  }

  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_warp_sums[8];
  __shared__ uint32_t s_thresh_bin;
  __shared__ uint32_t s_gt_cnt;
  __shared__ uint32_t s_out_pos;
  __shared__ uint32_t s_next_cnt;
  __shared__ int32_t s_buf[2][kSplitKSmemCap];  // 32 KB SMEM

  // Ultra-fast path 2: n_cand <= 256 -> hybrid warp-shuffle + SMEM bitonic sort (only 6 syncthreads!)
  if (cands_fit && n_cand <= 256u) {
    uint32_t* s_bk = reinterpret_cast<uint32_t*>(s_buf[0]);
    int32_t* s_bv = s_buf[1];
    uint32_t my_k = 0u;
    int32_t my_v = -1;
    if (tid < n_cand) {
      const int32_t cidx = cand_ptr[tid];
      my_k = convert_to_uint32(row[cidx]);
      my_v = cidx;
    }
#pragma unroll
    for (uint32_t k = 2u; k <= 32u; k <<= 1) {
#pragma unroll
      for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
        bitonic_warp_step(my_k, my_v, tid, k, j);
      }
    }
    const uint32_t P = (n_cand <= 64u) ? 64u : ((n_cand <= 128u) ? 128u : 256u);
    for (uint32_t k = 64u; k <= P; k <<= 1) {
      for (uint32_t j = k >> 1; j >= 32u; j >>= 1) {
        s_bk[tid] = my_k;
        s_bv[tid] = my_v;
        __syncthreads();
        if (tid < P) {
          const uint32_t partner = tid ^ j;
          const uint32_t ok = s_bk[partner];
          const int32_t ov = s_bv[partner];
          const bool want_max = (((tid & k) == 0u) == ((tid & j) == 0u));
          if (want_max ? ((ok > my_k) || (ok == my_k && ov > my_v))
                       : ((ok < my_k) || (ok == my_k && ov < my_v))) {
            my_k = ok;
            my_v = ov;
          }
        }
        __syncthreads();
      }
#pragma unroll
      for (uint32_t j = 16u; j > 0u; j >>= 1) {
        bitonic_warp_step(my_k, my_v, tid, k, j);
      }
    }
    if (tid < static_cast<uint32_t>(rem)) {
      out_indices[gt_total + tid] = my_v;
    }
    device::PDLTriggerSecondary<kUsePDL>();
    return;
  }

  // Adaptive-shift exact FP32 radix refine with SMEM key caching (n_cand <= 4096)
  uint32_t out_base = gt_total;
  bool use_global_scan = (!cands_fit) || (n_cand > kSplitKSmemCap);
  uint32_t cur_cnt = n_cand;

  if (!use_global_scan) {
    uint32_t* s_keys = reinterpret_cast<uint32_t*>(s_buf[0]);
    int32_t* s_idxs = s_buf[1];
    for (uint32_t i = tid; i < n_cand; i += kSplitKThreads) {
      const int32_t cidx = cand_ptr[i];
      s_keys[i] = convert_to_uint32(row[cidx]);
      s_idxs[i] = cidx;
    }
    __syncthreads();

    int top_bit = 31 - __clz(global_diff);
    while (rem > 0) {
      if (cur_cnt <= 32u) {
        if (tid < 32u) {
          uint32_t my_k = (tid < cur_cnt) ? s_keys[tid] : 0u;
          int32_t my_v = (tid < cur_cnt) ? s_idxs[tid] : -1;
#pragma unroll
          for (uint32_t k = 2u; k <= 32u; k <<= 1) {
#pragma unroll
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
              bitonic_warp_step(my_k, my_v, tid, k, j);
            }
          }
          if (tid < static_cast<uint32_t>(rem)) {
            out_indices[out_base + tid] = my_v;
          }
        }
        device::PDLTriggerSecondary<kUsePDL>();
        return;
      }

      const int shift = max(0, top_bit - 7);
      s_hist[tid] = 0u;
      if (tid == 0) {
        s_out_pos = 0u;
        s_next_cnt = 0u;
      }
      __syncthreads();

      for (uint32_t i = tid; i < cur_cnt; i += kSplitKThreads) {
        warp_hist_add_n(s_hist, (s_keys[i] >> shift) & 0xFFu, 1u);
      }
      __syncthreads();

      const uint32_t rev_val = s_hist[255u - tid];
      uint32_t wv = rev_val;
#pragma unroll
      for (uint32_t off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xffffffffu, wv, off);
        if (lane >= off) wv += n;
      }
      if (lane == 31) s_warp_sums[warp] = wv;
      __syncthreads();
      uint32_t wbase = 0u;
#pragma unroll
      for (uint32_t w = 0; w < 8; ++w) {
        if (w < warp) wbase += s_warp_sums[w];
      }
      const uint32_t incl = wv + wbase;
      const uint32_t excl = incl - rev_val;
      if (incl >= static_cast<uint32_t>(rem) && excl < static_cast<uint32_t>(rem)) {
        s_thresh_bin = 255u - tid;
        s_gt_cnt = excl;
      }
      __syncthreads();

      const uint32_t tbin = s_thresh_bin;
      const uint32_t gt_c = s_gt_cnt;

      int32_t* tmp_cand = params.cand_idx + static_cast<int64_t>(b) * kSplitKMaxCand;
      for (uint32_t i = tid; i < cur_cnt; i += kSplitKThreads) {
        const uint32_t key = s_keys[i];
        const int32_t idx = s_idxs[i];
        const uint32_t sb = (key >> shift) & 0xFFu;
        if (sb > tbin) {
          const uint32_t p = ::atomicAdd(&s_out_pos, 1u);
          if (out_base + p < kTopK) out_indices[out_base + p] = idx;
        } else if (sb == tbin) {
          if (shift == 0) {
            if (s_next_cnt < static_cast<uint32_t>(rem)) {
              const uint32_t p = ::atomicAdd(&s_next_cnt, 1u);
              if (out_base + gt_c + p < kTopK) out_indices[out_base + gt_c + p] = idx;
            }
          } else {
            const uint32_t p = ::atomicAdd(&s_next_cnt, 1u);
            if (p < kSplitKSmemCap) tmp_cand[p] = idx;
          }
        }
      }
      __syncthreads();

      out_base += gt_c;
      rem -= static_cast<int32_t>(gt_c);
      if (shift == 0 || rem <= 0) break;

      const uint32_t next_cnt = min(s_next_cnt, kSplitKSmemCap);
      for (uint32_t i = tid; i < next_cnt; i += kSplitKThreads) {
        const int32_t idx = tmp_cand[i];
        s_idxs[i] = idx;
        s_keys[i] = convert_to_uint32(row[idx]);
      }
      __syncthreads();
      cur_cnt = next_cnt;
      top_bit = shift - 1;
    }
    device::PDLTriggerSecondary<kUsePDL>();
    return;
  }

  // Overflow fallback (!cands_fit || n_cand > kSplitKSmemCap, global_diff != 0):
  // Adaptive-shift exact FP32 radix refine starting at top_bit = 31 - __clz(global_diff),
  // skipping all identical upper bits (1-2 passes instead of 4), with float4 loads and
  // warp-aggregated SMEM histograms (no 256-way atomic serialization!).
  int top_bit = 31 - __clz(global_diff);
  uint32_t prefix_mask = (top_bit == 31) ? 0u : (~0u << (top_bit + 1));
  uint32_t cur_prefix = key_min & prefix_mask;
  int r_idx = 0;

  const uint32_t addr_mod = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(row) >> 2) & 3u);
  const uint32_t align_pad = (4u - addr_mod) & 3u;
  const uint32_t vec_start = min(align_pad, static_cast<uint32_t>(length));
  const uint32_t vec_end = vec_start + ((static_cast<uint32_t>(length) - vec_start) & ~3u);
  const uint32_t n_vec = (vec_end - vec_start) >> 2;
  const float4* __restrict__ row4 = reinterpret_cast<const float4*>(row + vec_start);

  while (rem > 0) {
    const int shift = max(0, top_bit - 7);
    s_hist[tid] = 0u;
    if (tid == 0) {
      s_out_pos = 0u;
      s_next_cnt = 0u;
    }
    __syncthreads();

    if (use_global_scan) {
      auto hist_one = [&](float rv) {
        bool ok = false;
        uint32_t sb = 0u;
        if (convert_to_uint12_fp16(rv) == thresh_bin12) {
          const uint32_t key = convert_to_uint32(rv);
          if ((key & prefix_mask) == cur_prefix) {
            ok = true;
            sb = (key >> shift) & 0xFFu;
          }
        }
        warp_hist_add_masked(s_hist, sb, ok);
      };
      for (uint32_t p = tid; p < vec_start; p += kSplitKThreads) {
        hist_one(row[p]);
      }
      for (uint32_t vi = tid; vi < n_vec; vi += kSplitKThreads) {
        const float4 v = row4[vi];
        hist_one(v.x);
        hist_one(v.y);
        hist_one(v.z);
        hist_one(v.w);
      }
      for (uint32_t p = vec_end + tid; p < static_cast<uint32_t>(length); p += kSplitKThreads) {
        hist_one(row[p]);
      }
    } else {
      for (uint32_t i = tid; i < cur_cnt; i += kSplitKThreads) {
        const int32_t idx = s_buf[r_idx][i];
        const uint32_t key = convert_to_uint32(row[idx]);
        warp_hist_add_n(s_hist, (key >> shift) & 0xFFu, 1u);
      }
    }
    __syncthreads();

    const uint32_t rev_val = s_hist[255u - tid];
    uint32_t wv = rev_val;
#pragma unroll
    for (uint32_t off = 1; off < 32; off <<= 1) {
      uint32_t n = __shfl_up_sync(0xffffffffu, wv, off);
      if (lane >= off) wv += n;
    }
    if (lane == 31) s_warp_sums[warp] = wv;
    __syncthreads();
    uint32_t wbase = 0u;
#pragma unroll
    for (uint32_t w = 0; w < 8; ++w) {
      if (w < warp) wbase += s_warp_sums[w];
    }
    const uint32_t incl = wv + wbase;
    const uint32_t excl = incl - rev_val;
    if (incl >= static_cast<uint32_t>(rem) && excl < static_cast<uint32_t>(rem)) {
      s_thresh_bin = 255u - tid;
      s_gt_cnt = excl;
    }
    __syncthreads();

    const uint32_t tbin = s_thresh_bin;
    const uint32_t gt_c = s_gt_cnt;
    const uint32_t eq_c = s_hist[tbin];
    const bool next_fits_smem = (eq_c <= kSplitKSmemCap);
    const uint32_t need_eq = (static_cast<uint32_t>(rem) > gt_c) ? (static_cast<uint32_t>(rem) - gt_c) : 0u;

    const bool skip_emit = (gt_c == 0u) && (shift > 0) && (!next_fits_smem);
    if (!skip_emit && use_global_scan) {
      auto emit_one = [&](uint32_t idx, float rv) {
        if (convert_to_uint12_fp16(rv) == thresh_bin12) {
          const uint32_t key = convert_to_uint32(rv);
          if ((key & prefix_mask) == cur_prefix) {
            const uint32_t sb = (key >> shift) & 0xFFu;
            if (sb > tbin) {
              const uint32_t p = ::atomicAdd(&s_out_pos, 1u);
              if (out_base + p < kTopK) out_indices[out_base + p] = static_cast<int32_t>(idx);
            } else if (sb == tbin) {
              if (shift == 0) {
                if (s_next_cnt < need_eq) {
                  const uint32_t p = ::atomicAdd(&s_next_cnt, 1u);
                  if (out_base + gt_c + p < kTopK) out_indices[out_base + gt_c + p] = static_cast<int32_t>(idx);
                }
              } else if (next_fits_smem) {
                const uint32_t p = ::atomicAdd(&s_next_cnt, 1u);
                if (p < kSplitKSmemCap) s_buf[r_idx ^ 1][p] = static_cast<int32_t>(idx);
              }
            }
          }
        }
      };
      for (uint32_t p = tid; p < vec_start; p += kSplitKThreads) {
        emit_one(p, row[p]);
      }
      for (uint32_t vi = tid; vi < n_vec; vi += kSplitKThreads) {
        const float4 v = row4[vi];
        const uint32_t base_p = vec_start + (vi << 2);
        emit_one(base_p + 0u, v.x);
        emit_one(base_p + 1u, v.y);
        emit_one(base_p + 2u, v.z);
        emit_one(base_p + 3u, v.w);
      }
      for (uint32_t p = vec_end + tid; p < static_cast<uint32_t>(length); p += kSplitKThreads) {
        emit_one(p, row[p]);
      }
    } else if (!skip_emit) {
      for (uint32_t i = tid; i < cur_cnt; i += kSplitKThreads) {
        const int32_t idx = s_buf[r_idx][i];
        const uint32_t key = convert_to_uint32(row[idx]);
        const uint32_t sb = (key >> shift) & 0xFFu;
        if (sb > tbin) {
          const uint32_t p = ::atomicAdd(&s_out_pos, 1u);
          if (out_base + p < kTopK) out_indices[out_base + p] = idx;
        } else if (sb == tbin) {
          if (shift == 0) {
            if (s_next_cnt < need_eq) {
              const uint32_t p = ::atomicAdd(&s_next_cnt, 1u);
              if (out_base + gt_c + p < kTopK) out_indices[out_base + gt_c + p] = idx;
            }
          } else if (next_fits_smem) {
            const uint32_t p = ::atomicAdd(&s_next_cnt, 1u);
            if (p < kSplitKSmemCap) s_buf[r_idx ^ 1][p] = idx;
          }
        }
      }
    }
    __syncthreads();

    out_base += gt_c;
    rem -= static_cast<int32_t>(gt_c);
    if (shift == 0 || rem <= 0) break;

    prefix_mask |= (0xFFu << shift);
    cur_prefix |= (tbin << shift);
    top_bit = shift - 1;
    if (next_fits_smem) {
      use_global_scan = false;
      cur_cnt = min(s_next_cnt, kSplitKSmemCap);
      r_idx ^= 1;
    } else {
      use_global_scan = true;
    }
    __syncthreads();
  }
  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace fast_topk_detail

/**
 * \brief Per-row top-k selection over ragged rows of a fp32 score matrix.
 *
 * Row b selects the kTopK largest values in
 * score[b, row_starts[b] : row_starts[b] + lengths[b]) and writes their
 * indices (relative to row_starts[b]) into indices[b]. Unfilled slots are
 * -1 when lengths[b] < kTopK.
 */
template <int kTopK, bool kUsePDL>
struct FastTopKKernel {
  static constexpr auto kernel = fast_topk_detail::fast_topk_kernel<kTopK, kUsePDL>;

  static void
  run(const tvm::ffi::TensorView score,
      const tvm::ffi::TensorView row_starts,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView lengths) {
    using namespace host;
    auto B = SymbolicSize{"batch"};
    auto L = SymbolicSize{"length"};
    auto S = SymbolicSize{"input_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({B, L})  // score
        .with_strides({S, 1})
        .with_dtype<fp32_t>()
        .with_device(device)
        .verify(score);
    TensorMatcher({B})  // row_starts
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(row_starts);
    TensorMatcher({B, kTopK})  // indices
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(indices);
    TensorMatcher({B})  // lengths
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(lengths);

    const auto params = fast_topk_detail::FastTopKParams{
        .input = static_cast<const float*>(score.data_ptr()),
        .row_starts = static_cast<const int32_t*>(row_starts.data_ptr()),
        .indices = static_cast<int32_t*>(indices.data_ptr()),
        .lengths = static_cast<const int32_t*>(lengths.data_ptr()),
        .input_stride = S.unwrap(),
    };

    const auto num_rows = static_cast<uint32_t>(B.unwrap());
    LaunchKernel(num_rows, fast_topk_detail::kThreadsPerBlock, device.unwrap(), fast_topk_detail::kSmemBytes)
        .enable_pdl(kUsePDL)(kernel, params);
  }

  static void run_splitk(
      const tvm::ffi::TensorView score,
      const tvm::ffi::TensorView row_starts,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView lengths,
      const tvm::ffi::TensorView global_hist,
      const tvm::ffi::TensorView counters,
      const tvm::ffi::TensorView cand_idx,
      int64_t num_splits) {
    using namespace host;
    const uint32_t B = static_cast<uint32_t>(score.size(0));
    const auto dev = score.device();
    const fast_topk_detail::FastTopKSplitKParams params{
        .input = static_cast<const float*>(score.data_ptr()),
        .row_starts = static_cast<const int32_t*>(row_starts.data_ptr()),
        .indices = static_cast<int32_t*>(indices.data_ptr()),
        .lengths = static_cast<const int32_t*>(lengths.data_ptr()),
        .global_hist = static_cast<uint32_t*>(global_hist.data_ptr()),
        .meta = static_cast<uint32_t*>(counters.data_ptr()),
        .cand_idx = static_cast<int32_t*>(cand_idx.data_ptr()),
        .input_stride = score.stride(0),
        .num_splits = static_cast<uint32_t>(num_splits),
    };
    const uint32_t S = static_cast<uint32_t>(num_splits);
    LaunchKernel(dim3(B, S), fast_topk_detail::kSplitKThreads, dev).enable_pdl(kUsePDL)(
        fast_topk_detail::fast_topk_splitk_hist_kernel<kTopK, kUsePDL>, params);
    LaunchKernel(dim3(B, S), fast_topk_detail::kSplitKThreads, dev).enable_pdl(kUsePDL)(
        fast_topk_detail::fast_topk_splitk_collect_kernel<kTopK, kUsePDL>, params);
    LaunchKernel(dim3(B), fast_topk_detail::kSplitKThreads, dev).enable_pdl(kUsePDL)(
        fast_topk_detail::fast_topk_splitk_refine_kernel<kTopK, kUsePDL>, params);
  }
};

}  // namespace sglang
