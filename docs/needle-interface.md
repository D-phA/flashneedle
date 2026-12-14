# What the private needle provides

`link.py` copies a private needle checkout and this repo into `build/linked/` on the private side. Neither side contains a file of the other.
This page describes the seam without showing any coursework.

## Python

| Private side | Connects to |
|---|---|
| `needle.autograd`: tensors, operations with gradients, `no_grad()`, `is_grad_enabled()` | used everywhere |
| `NDArray` inherits `ViewGemm` and has `make`, `compact`, `is_compact`, `shape`, `strides`, `_offset`, `_handle` | `backend_ndarray/gemm.py` |
| `LayerNorm1d.forward` first tries `layer_norm_inference(self, x)` and uses its own operations if that returns `None` | `nn/inference.py` |
| `Transformer` inherits `CachedTransformer` and has `_forward_cached_body`, which runs the layers over the new tokens | `nn/cached.py` |
| the attention layer calls `shared_layer_norm_inference`, `grouped_projections`, `cache.append`, `cache.attend`, `linear_inference` | `nn/inference.py`, `kv_cache.py` |
| `MultiHeadAttention` calls `ops.flash_attention` when `attention_backend="flash"` | `ops/ops_attention.py` |
| `needle/__init__.py`, `ops/__init__.py` and `data/datasets/__init__.py` export the added names | |

## CUDA

The private backend file includes the kernels from `src/` inside its namespace and ends its module definition with
`#include "bindings_cuda.inc"`. It provides:

- `CudaArray` (a pointer and a size), allocated through `DeviceAllocate` and `DeviceRelease` from `cuda_runtime.cuh`;
- `CheckCuda`, strided indexing, and the warp reduction used by LayerNorm;
- the basic elementwise, copy and reduction kernels, launched on `NeedleStream()` so that a decode step can be captured;
- the general matrix multiplies that `matmul_skinny.cuh` and `matmul_wide.cuh` fall back to, with their argument checks.

## Metal

`ndarray_backend_metal.mm` includes three private files for needle's basic array operations:
`metal_ndarray_ops.h` (host side), `metal_ndarray_bindings.inc` and `metal_kernels_ndarray.h` (shader source).
