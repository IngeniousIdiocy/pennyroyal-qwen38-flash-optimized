#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

struct AlignSmallMParams {
  const int32_t* __restrict__ topk_ids;  // [M, topk]
  int32_t* __restrict__ sorted_ids;      // [M * topk * block_size]
  int32_t* __restrict__ expert_ids;      // [M * topk]
  int32_t* __restrict__ num_post;        // [1]
  uint32_t numel;                        // M * topk <= 64
  uint32_t block_size;                   // >= M
};

// Fast single-CTA alignment for small M decode / MTP verify (M <= block_size, M * topk <= 64).
// Since each token selects distinct experts and M <= block_size, each distinct expert appears
// at most M <= block_size times and thus occupies exactly ONE block of size block_size!
template <bool kUsePDL>
__global__ __launch_bounds__(64) void align_small_m_kernel(
    const AlignSmallMParams __grid_constant__ params) {
  using namespace device;
  const uint32_t tid = threadIdx.x;  // 0..63
  const uint32_t numel = params.numel;
  const uint32_t bs = params.block_size;

  PDLWaitPrimary<kUsePDL>();

  __shared__ int32_t s_exp[64];
  __shared__ int32_t s_se[64];
  __shared__ int32_t s_st[64];
  __shared__ uint16_t s_blk[64];
  __shared__ uint16_t s_slot[64];
  __shared__ uint32_t s_num_blocks;

  int32_t my_e = (tid < numel) ? params.topk_ids[tid] : INT32_MAX;
  s_exp[tid] = my_e;
  __syncthreads();

  if (tid < numel) {
    uint32_t rank = 0;
    for (uint32_t j = 0; j < numel; ++j) {
      int32_t other = s_exp[j];
      if (other < my_e || (other == my_e && j < tid)) {
        ++rank;
      }
    }
    s_se[rank] = my_e;
    s_st[rank] = static_cast<int32_t>(tid);
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t cur_blk = 0;
    uint32_t cur_slot = 0;
    int32_t prev_e = -1;
    bool has_valid = false;
    for (uint32_t i = 0; i < numel; ++i) {
      int32_t e = s_se[i];
      if (e < 0) {
        s_blk[i] = UINT16_MAX;
        s_slot[i] = 0;
        continue;
      }
      if (!has_valid) {
        prev_e = e;
        cur_blk = 0;
        cur_slot = 0;
        has_valid = true;
      } else if (e != prev_e || cur_slot >= bs) {
        ++cur_blk;
        cur_slot = 0;
        prev_e = e;
      }
      s_blk[i] = static_cast<uint16_t>(cur_blk);
      s_slot[i] = static_cast<uint16_t>(cur_slot);
      if (cur_slot == 0) {
        params.expert_ids[cur_blk] = e;
      }
      ++cur_slot;
    }
    uint32_t total_blks = has_valid ? (cur_blk + 1) : 0;
    s_num_blocks = total_blks;
    params.num_post[0] = static_cast<int32_t>(total_blks * bs);
  }
  __syncthreads();

  const uint32_t total_slots = s_num_blocks * bs;
  const int32_t pad_val = static_cast<int32_t>(numel);
  for (uint32_t p = tid; p < total_slots; p += 64) {
    params.sorted_ids[p] = pad_val;
  }
  __syncthreads();

  if (tid < numel && s_blk[tid] != UINT16_MAX) {
    params.sorted_ids[static_cast<uint32_t>(s_blk[tid]) * bs + s_slot[tid]] = s_st[tid];
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct AlignSmallMKernel {
  static void run(
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView num_post,
      int64_t block_size) {
    using namespace host;
    auto M_ = SymbolicSize{"M"};
    auto K_ = SymbolicSize{"topk"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, K_}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    const uint32_t M = static_cast<uint32_t>(M_.unwrap());
    const uint32_t K = static_cast<uint32_t>(K_.unwrap());
    const uint32_t numel = M * K;
    RuntimeCheck(numel > 0 && numel <= 64, "align_small_m requires 1 <= M * topk <= 64");
    RuntimeCheck(M <= static_cast<uint32_t>(block_size), "align_small_m requires M <= block_size");

    const AlignSmallMParams params{
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .sorted_ids = static_cast<int32_t*>(sorted_ids.data_ptr()),
        .expert_ids = static_cast<int32_t*>(expert_ids.data_ptr()),
        .num_post = static_cast<int32_t*>(num_post.data_ptr()),
        .numel = numel,
        .block_size = static_cast<uint32_t>(block_size),
    };
    LaunchKernel(dim3(1), 64, device.unwrap()).enable_pdl(kUsePDL)(
        align_small_m_kernel<kUsePDL>, params);
  }
};

}  // namespace sglang
