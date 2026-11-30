#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cassert>
#include <cstdint>

namespace sglang {

struct StoreKVCacheFp8Params {
  const __nv_bfloat16* __restrict__ k;
  const __nv_bfloat16* __restrict__ v;
  uint8_t* __restrict__ k_cache;
  uint8_t* __restrict__ v_cache;
  const void* __restrict__ indices;
  const float* __restrict__ k_scale_ptr;  // non-null when scaling from GPU tensor
  const float* __restrict__ v_scale_ptr;  // non-null when scaling from GPU tensor
  float inv_k_scale;                      // used when k_scale_ptr == nullptr
  float inv_v_scale;                      // used when v_scale_ptr == nullptr
  int64_t k_stride;                       // element stride along dim 0
  int64_t v_stride;                       // element stride along dim 0
  int64_t k_cache_stride;                 // element stride along dim 0
  int64_t v_cache_stride;                 // element stride along dim 0
  int64_t indices_stride;                 // element stride along dim 0
  uint32_t batch_size;
  uint32_t k_row_dim;
  uint32_t v_row_dim;
  int64_t size_limit;
  int64_t reserved_skip_index;
};

template <bool kApplyScale>
SGL_DEVICE uint16_t cvt_bf16x2_to_fp8x2(const __nv_bfloat162 v, const float inv_scale) {
  float2 f = __bfloat1622float2(v);
  if constexpr (kApplyScale) {
    f.x *= inv_scale;
    f.y *= inv_scale;
  }
  return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f, __NV_SATFINITE, __NV_E4M3));
}

template <bool kApplyScale>
SGL_DEVICE uint32_t cvt_bf16x4_to_fp8x4(const uint2 vec, const float inv_scale) {
  const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&vec);
  const uint16_t p0 = cvt_bf16x2_to_fp8x2<kApplyScale>(bv[0], inv_scale);
  const uint16_t p1 = cvt_bf16x2_to_fp8x2<kApplyScale>(bv[1], inv_scale);
  return static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
}

template <bool kApplyScale>
SGL_DEVICE uint2 cvt_bf16x8_to_fp8x8(const uint4 vec, const float inv_scale) {
  const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&vec);
  const uint16_t p0 = cvt_bf16x2_to_fp8x2<kApplyScale>(bv[0], inv_scale);
  const uint16_t p1 = cvt_bf16x2_to_fp8x2<kApplyScale>(bv[1], inv_scale);
  const uint16_t p2 = cvt_bf16x2_to_fp8x2<kApplyScale>(bv[2], inv_scale);
  const uint16_t p3 = cvt_bf16x2_to_fp8x2<kApplyScale>(bv[3], inv_scale);
  uint2 out;
  out.x = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
  out.y = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
  return out;
}

template <int kVecElems, bool kApplyScale>
SGL_DEVICE void convert_and_store_single_row(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst,
    const uint32_t vec_start,
    const uint32_t vec_end,
    const float inv_scale) {
  for (uint32_t v = vec_start + threadIdx.x; v < vec_end; v += blockDim.x) {
    const uint32_t elem_off = v * kVecElems;
    if constexpr (kVecElems == 8) {
      const uint4 x = *reinterpret_cast<const uint4*>(src + elem_off);
      *reinterpret_cast<uint2*>(dst + elem_off) = cvt_bf16x8_to_fp8x8<kApplyScale>(x, inv_scale);
    } else if constexpr (kVecElems == 4) {
      const uint2 x = *reinterpret_cast<const uint2*>(src + elem_off);
      *reinterpret_cast<uint32_t*>(dst + elem_off) =
          cvt_bf16x4_to_fp8x4<kApplyScale>(x, inv_scale);
    } else {
      const __nv_bfloat162 x = *reinterpret_cast<const __nv_bfloat162*>(src + elem_off);
      *reinterpret_cast<uint16_t*>(dst + elem_off) =
          cvt_bf16x2_to_fp8x2<kApplyScale>(x, inv_scale);
    }
  }
}

// Fused BF16 -> Optional Scale -> FP8 E4M3fn -> Scatter KV Cache Store.
// Grid:  dim3(batch_size)   (1 CTA per token)
// Block: 64, 128, or 256 threads depending on row_dim / kVecElems.
// For Qwen3.8 (row_dim=512, kVecElems=8): 64 threads = 1 vector iteration/thread,
// interleaved K/V loads before stores for maximum memory-level parallelism.
template <int kVecElems, bool kApplyScale, bool kUsePDL, typename IndexT>
__global__ void kvcache_fp8_store_kernel(
    const StoreKVCacheFp8Params __grid_constant__ params) {
  using namespace device;
  const uint32_t item_id = blockIdx.x;
  if (item_id >= params.batch_size) return;

  const auto* index_ptr =
      static_cast<const IndexT*>(params.indices) + static_cast<int64_t>(item_id) * params.indices_stride;

  PDLWaitPrimary<kUsePDL>();

  const int64_t index = static_cast<int64_t>(*index_ptr);
  // Match kvcache.cuh bounds check semantics (fail fast on stale/OOB slot id).
  assert(index >= 0 && index < params.size_limit);

  if (index != params.reserved_skip_index) {
    float inv_k_scale = 1.0f;
    float inv_v_scale = 1.0f;
    if constexpr (kApplyScale) {
      inv_k_scale =
          (params.k_scale_ptr != nullptr) ? (1.0f / __ldg(params.k_scale_ptr)) : params.inv_k_scale;
      inv_v_scale =
          (params.v_scale_ptr != nullptr) ? (1.0f / __ldg(params.v_scale_ptr)) : params.inv_v_scale;
    }

    const __nv_bfloat16* __restrict__ k_src =
        params.k + static_cast<int64_t>(item_id) * params.k_stride;
    const __nv_bfloat16* __restrict__ v_src =
        params.v + static_cast<int64_t>(item_id) * params.v_stride;
    uint8_t* __restrict__ k_dst = params.k_cache + index * params.k_cache_stride;
    uint8_t* __restrict__ v_dst = params.v_cache + index * params.v_cache_stride;

    const uint32_t k_vecs = params.k_row_dim / kVecElems;
    const uint32_t v_vecs = params.v_row_dim / kVecElems;
    const uint32_t common_vecs = (k_vecs < v_vecs) ? k_vecs : v_vecs;

    // Interleave K and V loads before either store (matching kvcache.cuh).
    for (uint32_t v = threadIdx.x; v < common_vecs; v += blockDim.x) {
      const uint32_t elem_off = v * kVecElems;
      if constexpr (kVecElems == 8) {
        const uint4 k_in = *reinterpret_cast<const uint4*>(k_src + elem_off);
        const uint4 v_in = *reinterpret_cast<const uint4*>(v_src + elem_off);
        const uint2 k_out = cvt_bf16x8_to_fp8x8<kApplyScale>(k_in, inv_k_scale);
        const uint2 v_out = cvt_bf16x8_to_fp8x8<kApplyScale>(v_in, inv_v_scale);
        *reinterpret_cast<uint2*>(k_dst + elem_off) = k_out;
        *reinterpret_cast<uint2*>(v_dst + elem_off) = v_out;
      } else if constexpr (kVecElems == 4) {
        const uint2 k_in = *reinterpret_cast<const uint2*>(k_src + elem_off);
        const uint2 v_in = *reinterpret_cast<const uint2*>(v_src + elem_off);
        const uint32_t k_out = cvt_bf16x4_to_fp8x4<kApplyScale>(k_in, inv_k_scale);
        const uint32_t v_out = cvt_bf16x4_to_fp8x4<kApplyScale>(v_in, inv_v_scale);
        *reinterpret_cast<uint32_t*>(k_dst + elem_off) = k_out;
        *reinterpret_cast<uint32_t*>(v_dst + elem_off) = v_out;
      } else {
        const __nv_bfloat162 k_in = *reinterpret_cast<const __nv_bfloat162*>(k_src + elem_off);
        const __nv_bfloat162 v_in = *reinterpret_cast<const __nv_bfloat162*>(v_src + elem_off);
        const uint16_t k_out = cvt_bf16x2_to_fp8x2<kApplyScale>(k_in, inv_k_scale);
        const uint16_t v_out = cvt_bf16x2_to_fp8x2<kApplyScale>(v_in, inv_v_scale);
        *reinterpret_cast<uint16_t*>(k_dst + elem_off) = k_out;
        *reinterpret_cast<uint16_t*>(v_dst + elem_off) = v_out;
      }
    }

    if (k_vecs > common_vecs) {
      convert_and_store_single_row<kVecElems, kApplyScale>(
          k_src, k_dst, common_vecs, k_vecs, inv_k_scale);
    } else if (v_vecs > common_vecs) {
      convert_and_store_single_row<kVecElems, kApplyScale>(
          v_src, v_dst, common_vecs, v_vecs, inv_v_scale);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct StoreKVCacheFp8Sm120Kernel {
  static bool is_aligned(const void* ptr, const std::size_t align) {
    return (reinterpret_cast<std::uintptr_t>(ptr) & (align - 1)) == 0;
  }

  template <int kVecElems, bool kApplyScale, typename IndexT>
  static void launch_typed(const StoreKVCacheFp8Params& params, const DLDevice dev) {
    using namespace host;
    const uint32_t max_vecs =
        ((params.k_row_dim > params.v_row_dim) ? params.k_row_dim : params.v_row_dim) / kVecElems;
    const uint32_t block_threads = (max_vecs <= 64) ? 64u : (max_vecs <= 128) ? 128u : 256u;
    LaunchKernel(dim3(params.batch_size), block_threads, dev).enable_pdl(kUsePDL)(
        kvcache_fp8_store_kernel<kVecElems, kApplyScale, kUsePDL, IndexT>, params);
  }

  template <bool kApplyScale, typename IndexT>
  static void dispatch_vec(const StoreKVCacheFp8Params& params, const DLDevice dev) {
    using namespace host;
    const bool can_vec8 =
        (params.k_row_dim % 8 == 0) && (params.v_row_dim % 8 == 0) &&
        (params.k_stride % 8 == 0) && (params.v_stride % 8 == 0) &&
        (params.k_cache_stride % 8 == 0) && (params.v_cache_stride % 8 == 0) &&
        is_aligned(params.k, 16) && is_aligned(params.v, 16) &&
        is_aligned(params.k_cache, 8) && is_aligned(params.v_cache, 8);
    if (can_vec8) {
      launch_typed<8, kApplyScale, IndexT>(params, dev);
      return;
    }
    const bool can_vec4 =
        (params.k_row_dim % 4 == 0) && (params.v_row_dim % 4 == 0) &&
        (params.k_stride % 4 == 0) && (params.v_stride % 4 == 0) &&
        (params.k_cache_stride % 4 == 0) && (params.v_cache_stride % 4 == 0) &&
        is_aligned(params.k, 8) && is_aligned(params.v, 8) &&
        is_aligned(params.k_cache, 4) && is_aligned(params.v_cache, 4);
    if (can_vec4) {
      launch_typed<4, kApplyScale, IndexT>(params, dev);
      return;
    }
    const bool can_vec2 =
        (params.k_row_dim % 2 == 0) && (params.v_row_dim % 2 == 0) &&
        (params.k_stride % 2 == 0) && (params.v_stride % 2 == 0) &&
        (params.k_cache_stride % 2 == 0) && (params.v_cache_stride % 2 == 0) &&
        is_aligned(params.k, 4) && is_aligned(params.v, 4) &&
        is_aligned(params.k_cache, 2) && is_aligned(params.v_cache, 2);
    RuntimeCheck(
        can_vec2,
        "kvcache_fp8_store requires even row_dim/strides and 4B BF16 / 2B FP8 alignment");
    launch_typed<2, kApplyScale, IndexT>(params, dev);
  }

  static void dispatch_all(
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView v,
      const tvm::ffi::TensorView k_cache,
      const tvm::ffi::TensorView v_cache,
      const tvm::ffi::TensorView indices,
      const float* k_scale_ptr,
      const float* v_scale_ptr,
      const float inv_k_scale,
      const float inv_v_scale,
      const bool apply_scale,
      const int64_t size_limit,
      const int64_t reserved_skip_index) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto DK = SymbolicSize{"k_row_dim"};
    auto DV = SymbolicSize{"v_row_dim"};
    auto KS = SymbolicSize{"k_stride"};
    auto VS = SymbolicSize{"v_stride"};
    auto SK = SymbolicSize{"k_cache_stride"};
    auto SV = SymbolicSize{"v_cache_stride"};
    auto I = SymbolicSize{"indices_stride"};
    auto cache_dtype = SymbolicDType{};
    auto index_dtype = SymbolicDType{};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({B, DK})
        .with_strides({KS, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(k);
    TensorMatcher({B, DV})
        .with_strides({VS, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(v);
    TensorMatcher({-1, DK})
        .with_strides({SK, 1})
        .with_dtype<fp8_e4m3_t, uint8_t>(cache_dtype)
        .with_device(device)
        .verify(k_cache);
    TensorMatcher({-1, DV})
        .with_strides({SV, 1})
        .with_dtype(cache_dtype)
        .with_device(device)
        .verify(v_cache);
    TensorMatcher({B})
        .with_strides({I})
        .with_dtype<int32_t, int64_t>(index_dtype)
        .with_device(device)
        .verify(indices);

    const uint32_t batch_size = static_cast<uint32_t>(B.unwrap());
    if (batch_size == 0) return;

    const uint32_t k_row_dim = static_cast<uint32_t>(DK.unwrap());
    const uint32_t v_row_dim = static_cast<uint32_t>(DV.unwrap());
    RuntimeCheck(k_row_dim > 0 && k_row_dim % 4 == 0, "k_row_dim must be a positive multiple of 4");
    RuntimeCheck(v_row_dim > 0 && v_row_dim % 4 == 0, "v_row_dim must be a positive multiple of 4");

    const StoreKVCacheFp8Params params{
        .k = static_cast<const __nv_bfloat16*>(k.data_ptr()),
        .v = static_cast<const __nv_bfloat16*>(v.data_ptr()),
        .k_cache = static_cast<uint8_t*>(k_cache.data_ptr()),
        .v_cache = static_cast<uint8_t*>(v_cache.data_ptr()),
        .indices = indices.data_ptr(),
        .k_scale_ptr = k_scale_ptr,
        .v_scale_ptr = v_scale_ptr,
        .inv_k_scale = inv_k_scale,
        .inv_v_scale = inv_v_scale,
        .k_stride = KS.unwrap(),
        .v_stride = VS.unwrap(),
        .k_cache_stride = SK.unwrap(),
        .v_cache_stride = SV.unwrap(),
        .indices_stride = I.unwrap(),
        .batch_size = batch_size,
        .k_row_dim = k_row_dim,
        .v_row_dim = v_row_dim,
        .size_limit = size_limit,
        .reserved_skip_index = reserved_skip_index,
    };

    const auto dev = device.unwrap();
    const bool use_int32 = index_dtype.is_type<int32_t>();
    if (apply_scale) {
      if (use_int32) {
        dispatch_vec<true, int32_t>(params, dev);
      } else {
        dispatch_vec<true, int64_t>(params, dev);
      }
    } else {
      if (use_int32) {
        dispatch_vec<false, int32_t>(params, dev);
      } else {
        dispatch_vec<false, int64_t>(params, dev);
      }
    }
  }

  // Entry point for unscaled or Python-float scalar scales.
  static void run(
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView v,
      const tvm::ffi::TensorView k_cache,
      const tvm::ffi::TensorView v_cache,
      const tvm::ffi::TensorView indices,
      const double inv_k_scale,
      const double inv_v_scale,
      const int64_t apply_scale,
      const int64_t size_limit,
      const int64_t reserved_skip_index) {
    dispatch_all(
        k,
        v,
        k_cache,
        v_cache,
        indices,
        nullptr,
        nullptr,
        static_cast<float>(inv_k_scale),
        static_cast<float>(inv_v_scale),
        apply_scale != 0,
        size_limit,
        reserved_skip_index);
  }

  // Entry point for CUDA-graph-safe 1-element GPU float32 scale tensors.
  // tensor_scale_mask bit 0: use k_scale_t[0]; bit 1: use v_scale_t[0].
  static void run_tensor_scale(
      const tvm::ffi::TensorView k,
      const tvm::ffi::TensorView v,
      const tvm::ffi::TensorView k_cache,
      const tvm::ffi::TensorView v_cache,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView k_scale_t,
      const tvm::ffi::TensorView v_scale_t,
      const double inv_k_scale,
      const double inv_v_scale,
      const int64_t tensor_scale_mask,
      const int64_t size_limit,
      const int64_t reserved_skip_index) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    const float* k_scale_ptr = nullptr;
    const float* v_scale_ptr = nullptr;
    if (tensor_scale_mask & 1) {
      TensorMatcher({1}).with_dtype<fp32_t>().with_device(device).verify(k_scale_t);
      k_scale_ptr = static_cast<const float*>(k_scale_t.data_ptr());
    }
    if (tensor_scale_mask & 2) {
      TensorMatcher({1}).with_dtype<fp32_t>().with_device(device).verify(v_scale_t);
      v_scale_ptr = static_cast<const float*>(v_scale_t.data_ptr());
    }
    dispatch_all(
        k,
        v,
        k_cache,
        v_cache,
        indices,
        k_scale_ptr,
        v_scale_ptr,
        static_cast<float>(inv_k_scale),
        static_cast<float>(inv_v_scale),
        true,
        size_limit,
        reserved_skip_index);
  }
};

}  // namespace sglang
