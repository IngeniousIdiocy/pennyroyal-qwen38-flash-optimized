#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

struct QsaCompactKvParams {
  const uint8_t* __restrict__ k_buf;
  const uint8_t* __restrict__ v_buf;
  const int32_t* __restrict__ req_to_token;
  const int32_t* __restrict__ req_indices;
  const int32_t* __restrict__ indices;
  const int32_t* __restrict__ seq_lens;
  const int32_t* __restrict__ cu_k;
  int32_t* __restrict__ valid_counts;
  uint8_t* __restrict__ out_k;
  uint8_t* __restrict__ out_v;
  uint32_t batch;
  uint32_t topk;
  uint32_t heads;
  uint32_t dim;
  uint32_t req_stride;
  uint32_t idx_stride;
  uint32_t blocks_per_head;
};

template <int kElemBytes, bool kUsePDL>
__global__ __launch_bounds__(256) void qsa_valid_counts_compact_kv_sm120_kernel(
    const QsaCompactKvParams __grid_constant__ params) {
  using namespace device;
  const uint32_t b = blockIdx.x;
  const uint32_t by = blockIdx.y;
  const uint32_t tid = threadIdx.x;

  PDLWaitPrimary<kUsePDL>();

  const int32_t length = params.seq_lens[b];
  const int32_t* idx_row = params.indices + static_cast<int64_t>(b) * params.idx_stride;

  if (by == params.heads * params.blocks_per_head) {
    int32_t cnt = 0;
    for (uint32_t c = tid; c < params.topk; c += 256) {
      int32_t pos = idx_row[c];
      if (pos >= 0 && pos < length) cnt += 1;
    }
    cnt = warp::reduce_sum(cnt);
    __shared__ int32_t smem_c[8];
    if ((tid & 31) == 0) smem_c[tid >> 5] = cnt;
    __syncthreads();
    if (tid == 0) {
      int32_t total = smem_c[0] + smem_c[1] + smem_c[2] + smem_c[3] +
                      smem_c[4] + smem_c[5] + smem_c[6] + smem_c[7];
      params.valid_counts[b] = total;
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const uint32_t head = by / params.blocks_per_head;
  const uint32_t blk = by - head * params.blocks_per_head;
  const uint32_t pack_start = static_cast<uint32_t>(params.cu_k[b]);
  const uint32_t max_valid = static_cast<uint32_t>(params.cu_k[b + 1]) - pack_start;
  const int32_t req = params.req_indices[b];
  const int32_t* req_row = params.req_to_token + static_cast<int64_t>(req) * params.req_stride;

  const uint32_t tok_in_cta = tid >> 4;
  const uint32_t vec_lane = tid & 15;
  const uint32_t col = blk * 16 + tok_in_cta;

  if (col < params.topk && col < max_valid) {
    const int32_t pos = idx_row[col];
    if (pos >= 0 && pos < length) {
      const int32_t slot = req_row[pos];
      const uint32_t row_bytes = params.dim * kElemBytes;
      const uint32_t vecs_per_row = row_bytes >> 4;
      const int64_t src_base = (static_cast<int64_t>(slot) * params.heads + head) * row_bytes;
      const int64_t dst_base = (static_cast<int64_t>(pack_start + col) * params.heads + head) * row_bytes;
      for (uint32_t v = vec_lane; v < vecs_per_row; v += 16) {
        const uint4 kv = *(reinterpret_cast<const uint4*>(params.k_buf + src_base) + v);
        const uint4 vv = *(reinterpret_cast<const uint4*>(params.v_buf + src_base) + v);
        *(reinterpret_cast<uint4*>(params.out_k + dst_base) + v) = kv;
        *(reinterpret_cast<uint4*>(params.out_v + dst_base) + v) = vv;
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct QsaCompactKvSm120Kernel {
  static void run(
      const tvm::ffi::TensorView k_buf,
      const tvm::ffi::TensorView v_buf,
      const tvm::ffi::TensorView req_to_token,
      const tvm::ffi::TensorView req_indices,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::TensorView cu_k,
      const tvm::ffi::TensorView valid_counts,
      const tvm::ffi::TensorView out_k,
      const tvm::ffi::TensorView out_v,
      int64_t batch,
      int64_t topk,
      int64_t elem_bytes) {
    using namespace host;
    auto dev = k_buf.device();
    const uint32_t heads = static_cast<uint32_t>(k_buf.size(1));
    const uint32_t dim = static_cast<uint32_t>(k_buf.size(2));
    const uint32_t req_stride = static_cast<uint32_t>(req_to_token.stride(0));
    const uint32_t idx_stride = static_cast<uint32_t>(indices.stride(0));
    const uint32_t blocks_per_head = static_cast<uint32_t>((topk + 15) / 16);
    RuntimeCheck((dim * elem_bytes) % 16 == 0, "head_dim * elem_bytes must be multiple of 16");
    RuntimeCheck(elem_bytes == 1 || elem_bytes == 2, "elem_bytes must be 1 or 2");

    const QsaCompactKvParams params{
        static_cast<const uint8_t*>(k_buf.data_ptr()),
        static_cast<const uint8_t*>(v_buf.data_ptr()),
        static_cast<const int32_t*>(req_to_token.data_ptr()),
        static_cast<const int32_t*>(req_indices.data_ptr()),
        static_cast<const int32_t*>(indices.data_ptr()),
        static_cast<const int32_t*>(seq_lens.data_ptr()),
        static_cast<const int32_t*>(cu_k.data_ptr()),
        static_cast<int32_t*>(valid_counts.data_ptr()),
        static_cast<uint8_t*>(out_k.data_ptr()),
        static_cast<uint8_t*>(out_v.data_ptr()),
        static_cast<uint32_t>(batch),
        static_cast<uint32_t>(topk),
        heads,
        dim,
        req_stride,
        idx_stride,
        blocks_per_head,
    };
    const dim3 grid(static_cast<uint32_t>(batch), heads * blocks_per_head + 1);
    if (elem_bytes == 1) {
      LaunchKernel(grid, 256, dev).enable_pdl(kUsePDL)(
          qsa_valid_counts_compact_kv_sm120_kernel<1, kUsePDL>, params);
    } else {
      LaunchKernel(grid, 256, dev).enable_pdl(kUsePDL)(
          qsa_valid_counts_compact_kv_sm120_kernel<2, kUsePDL>, params);
    }
  }
};

}  // namespace sglang
