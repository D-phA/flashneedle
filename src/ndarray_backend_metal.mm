// apple metal backend for needle, same python api as the cuda backend (device=ndl.metal()).
// all kernels are our own msl (ndarray_backend_metal_kernels.h); links only Metal + Foundation, no mps.
//
// arrays are shared-memory MTLBuffers, so host copies are memcpys.
// one serial compute encoder, committed in batches; default hazard tracking orders dependent
// dispatches, and command buffers retain their buffers so python can free arrays in flight.
// to_numpy / synchronize / host index checks wait for submitted work.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "attention_common.h"
#include "ndarray_backend_metal_kernels.h"

namespace needle {
namespace metal {

#include "metal_runtime.h"
#include "metal_ndarray_ops.h"   // private half: fill, compact, elementwise, reductions, row lookup
#include "metal_gemm.h"
#include "metal_attention.h"
#include "metal_kv_cache.h"
#include "metal_packed.h"
#include "metal_layernorm.h"

}  // namespace metal
}  // namespace needle

PYBIND11_MODULE(ndarray_backend_metal, m) {
  namespace py = pybind11;
  using namespace needle::metal;

  m.attr("__device_name__") = "metal";
  m.attr("__tile_size__") = 4;

  py::class_<MetalArray>(m, "Array")
      .def(py::init<size_t>(), py::return_value_policy::take_ownership)
      .def_readonly("size", &MetalArray::size)
      .def("ptr", &MetalArray::ptr_as_int);

  m.def("to_numpy", [](const MetalArray& a, std::vector<py::ssize_t> shape,
                       std::vector<py::ssize_t> strides, size_t offset) {
    Context::Get().Synchronize();
    for (auto& stride : strides) stride *= py::ssize_t(ELEM_SIZE);
    scalar_t* host = static_cast<scalar_t*>(std::malloc(std::max(a.size, size_t(1)) * ELEM_SIZE));
    if (!host) throw std::bad_alloc();
    std::memcpy(host, a.ptr, a.size * ELEM_SIZE);
    py::capsule owner(host, [](void* p) { std::free(p); });
    return py::array_t<scalar_t>(shape, strides, host + offset, owner);
  });
  // `out` is freshly allocated, so no in-flight kernel can touch it
  m.def("from_numpy", [](py::array_t<scalar_t, py::array::c_style | py::array::forcecast> a,
                         MetalArray* out) {
    if (size_t(a.size()) < out->size) throw std::invalid_argument("from_numpy size mismatch");
    std::memcpy(out->ptr, a.data(), out->size * ELEM_SIZE);
  });

#include "metal_ndarray_bindings.inc"   // private half: needle's basic ops

  m.def("matmul", Matmul);
  m.def("batched_matmul", BatchedMatmul);
  m.def("matmul_view", MatmulView);
  m.def("matmul_kernel", []() { return std::string(MetalMatmulKernel()); });
  m.def("synchronize", []() { Context::Get().Synchronize(); });
  m.def("device_name", []() { return std::string(Context::Get().device().name.UTF8String); });
  // bytes this process has allocated on the metal device
  m.def("allocated_bytes", []() { return size_t(Context::Get().device().currentAllocatedSize); });
  m.def("flash_attention_forward", FlashAttentionForward);
  m.def("flash_attention_backward", FlashAttentionBackward);

  py::class_<MetalPackedAttention, std::shared_ptr<MetalPackedAttention>>(m, "PackedAttention")
      .def_readonly("nbytes", &MetalPackedAttention::nbytes)
      .def_readonly("kernel", &MetalPackedAttention::kernel);
  m.def("packed_attention_forward", PackedAttentionForward);
  m.def("packed_attention_backward", PackedAttentionBackward);
  m.def("layer_norm_inference", LayerNormInference);
  // NEEDLE_LAYER_NORM_KERNEL=row (default); metal's simdgroup-per-row kernel handles any d
  m.def("layer_norm_inference_row", LayerNormInference);

  py::class_<MetalKVCache>(m, "NativeKVCache")
      .def(py::init<int, int, int, int, int, int, std::string, bool>())
      .def(py::init<int, int, int, int, int, int, std::string, bool, std::string, int>())
      .def("append", &MetalKVCache::append)
      .def("attend", &MetalKVCache::attend)
      .def("validate_append", &MetalKVCache::validate_append)
      .def("validate_kernel", &MetalKVCache::validate_kernel)
      .def("reset", &MetalKVCache::reset)
      .def("close", &MetalKVCache::close)
      .def("set_workspace_reuse", &MetalKVCache::set_workspace_reuse)
      .def_readonly("query_workspace_bytes", &MetalKVCache::query_workspace_bytes)
      .def_readonly("last_attention_path", &MetalKVCache::last_attention_path)
      .def_readonly("lengths", &MetalKVCache::lengths)
      .def_readonly("page_table", &MetalKVCache::table)
      .def_readonly("free_pages", &MetalKVCache::free_pages)
      .def_readonly("storage_bytes", &MetalKVCache::storage_bytes)
      .def_readonly("metadata_bytes", &MetalKVCache::metadata_bytes);
}
