// the metal kernels, joined into one string and compiled at run time by ndarray_backend_metal.mm
// with precise math, so -inf masks, nan propagation and 1e-5 tolerances match cpu/cuda.
// param structs must stay byte-compatible with the c++ copies in metal_runtime.h (all 4-byte fields)
#pragma once

namespace needle {
namespace metal {

static const char* kMetalSource =
#include "metal_kernels_common.h"
#include "metal_kernels_ndarray.h"   // private half: basic NDArray kernels
#include "metal_kernels_gemm.h"
#include "metal_kernels_attention.h"
#include "metal_kernels_kv_cache.h"
#include "metal_kernels_packed.h"
#include "metal_kernels_layernorm.h"
;

}  // namespace metal
}  // namespace needle
