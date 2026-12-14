"""fused flash attention: saves only out + lse (linear memory), first-order grads."""
import math
import numpy as np

from ..autograd import TensorTupleOp
from ..backend_selection import BACKEND
from .. import _attention_reference as reference
from .._attention_precision import PackedInputs


def _check_view(x):
    if any(s < 0 for s in x.strides):
        raise ValueError("flash_attention requires nonnegative strides; compact a reversed view explicitly")
    last = x._offset + sum((n - 1) * s for n, s in zip(x.shape, x.strides))
    if x._offset < 0 or last >= x._handle.size:
        raise ValueError("attention view exceeds allocation")


def _contract(q, k, v):
    if any(len(x.shape) != 4 for x in (q, k, v)):
        raise ValueError("flash_attention expects rank-4 [B, H, T, D] inputs")
    if any(str(x.dtype) != "float32" for x in (q, k, v)):
        raise TypeError("flash_attention currently requires explicit float32 inputs")
    if any(n <= 0 for x in (q, k, v) for n in x.shape):
        raise ValueError("flash_attention dimensions must be positive")
    b, hq, tq, d = q.shape
    bk, hkv, tk, dk = k.shape
    if b != bk or d != dk or v.shape != k.shape or hq % hkv:
        raise ValueError("flash_attention needs equal batches/head dimensions, matching K/V, and Hq divisible by Hkv")
    if BACKEND == "nd":
        if q.device != k.device or q.device != v.device:
            raise ValueError("flash_attention inputs must be on the same device")
        for x in (q, k, v):
            _check_view(x)
    return (b, hq, hkv, tq, tk, d)


def _metadata(q, k, v, causal, scale):
    dims = _contract(q, k, v)
    return (dims, q.strides, k.strides, v.strides,
            q._offset, k._offset, v._offset, causal, scale)


class _FlashAttention(TensorTupleOp):
    def __init__(self, causal, scale, precision="float32", kernel="simt"):
        self.causal, self.scale = causal, scale
        self.precision, self.kernel = precision, kernel

    def compute(self, q, k, v):
        dims = _contract(q, k, v)
        if self.causal and dims[3] > dims[4]:
            raise ValueError("causal flash_attention currently requires Tq <= Tk (bottom-right alignment)")
        if BACKEND == "np":
            return reference.forward(q, k, v, self.causal, self.scale)
        from ..backend_ndarray import NDArray
        if q.device.name == "cpu_numpy":
            data = tuple(x.numpy() for x in (q, k, v))
            saved = None if self.precision == "float32" else PackedInputs(data, self.precision)
            result = reference.forward(*(data if saved is None else saved.unpack()), self.causal, self.scale)
            out, lse = (NDArray(x, device=q.device) for x in result)
            if saved is not None:
                lse._attention_state = saved
            return out, lse
        if not hasattr(q.device, "flash_attention_forward"):
            raise RuntimeError("Rebuild the backend to enable flash_attention")
        out = NDArray.make(q.shape, device=q.device)
        lse = NDArray.make(q.shape[:-1], device=q.device)
        if self.precision != "float32":
            lse._attention_state = q.device.packed_attention_forward(
                q._handle, k._handle, v._handle, out._handle, lse._handle,
                *_metadata(q, k, v, self.causal, self.scale), self.precision, self.kernel)
            return out, lse
        q.device.flash_attention_forward(q._handle, k._handle, v._handle,
                                         out._handle, lse._handle,
                                         *_metadata(q, k, v, self.causal, self.scale))
        return out, lse

    def gradient(self, out_grad, node):
        # lse lives in the tuple node, not on the Op, so reused/lazy calls stay independent
        grads = _FlashAttentionBackward(self.causal, self.scale, self.precision, self.kernel)(
            *node.inputs, node[0], node[1], out_grad[0])
        return tuple(grads[i] for i in range(3))


class _FlashAttentionBackward(TensorTupleOp):
    def __init__(self, causal, scale, precision="float32", kernel="simt"):
        self.causal, self.scale = causal, scale
        self.precision, self.kernel = precision, kernel

    def compute(self, q, k, v, out, lse, dout):
        if dout.shape != q.shape or str(dout.dtype) != "float32":
            raise ValueError("attention output gradient must match output shape and float32 dtype")
        if BACKEND == "np":
            return (*reference.backward(q, k, v, out, lse, dout, self.causal, self.scale),
                    (out * dout).sum(axis=-1))
        from ..backend_ndarray import NDArray
        if dout.device != q.device:
            raise ValueError("attention output gradient must be on the input device")
        _check_view(dout)
        if q.device.name == "cpu_numpy":
            data = (q.numpy(), k.numpy(), v.numpy()) if self.precision == "float32" else lse._attention_state.unpack()
            result = reference.backward(*data, *(x.numpy() for x in (out, lse, dout)),
                                        self.causal, self.scale)
            return tuple(NDArray(x, device=q.device) for x in
                         (*result, (out.numpy() * dout.numpy()).sum(axis=-1)))
        grads = [NDArray.make(x.shape, device=q.device) for x in (q, k, v)]
        # delta as a 4th output keeps it alive (no early cudaFree while 2nd kernel reads it)
        grads.append(NDArray.make(q.shape[:-1], device=q.device))
        if self.precision != "float32":
            q.device.packed_attention_backward(
                lse._attention_state, out._handle, lse._handle, dout._handle,
                *(x._handle for x in grads), dout.strides, dout._offset)
            return tuple(grads)
        q.device.flash_attention_backward(
            q._handle, k._handle, v._handle, out._handle, lse._handle, dout._handle,
            *(x._handle for x in grads), dout.strides, dout._offset,
            *_metadata(q, k, v, self.causal, self.scale))
        return tuple(grads)

    def gradient(self, out_grad, node):
        raise NotImplementedError("flash_attention supports first-order gradients only")


def flash_attention(q, k, v, *, causal=True, scale=None, precision="float32", kernel="simt"):
    """O = softmax(scale * Q K^T + mask) V, never materializes P.

    q: [B, Hq, Tq, D], k/v: [B, Hkv, Tk, D], fp32; Hq % Hkv == 0 (gqa).
    bottom-right causal: key j visible to query i if j <= i + Tk - Tq (Tq <= Tk).
    cuda: 1 <= D <= 256. no dropout / explicit mask / higher-order grads.
    nonnegative strided/offset views read directly on native cpu/cuda.

    precision: q/k/v storage (float32 | float16 | bfloat16). inputs, out, dO,
    grads, accumulators, lse stay fp32; backward differentiates at the rounded
    inputs (usual mixed-precision surrogate). packing cost counts toward the op.

    kernel (16-bit only, default "simt"): "wmma" = cuda tensor cores or metal
    simdgroup_matrix (8x8 operands, fp32 accum), D <= 128, rounds P to 16-bit
    before P V; "sm100" = cuda/b200 only. backward unchanged.
    """
    if precision not in {"float32", "float16", "bfloat16"}:
        raise ValueError("attention precision must be float32, float16, or bfloat16")
    if kernel not in {"simt", "wmma", "sm100"}:
        raise ValueError("attention kernel must be simt, wmma, or sm100")
    matrix_devices = {"cuda", "metal"} if kernel == "wmma" else {"cuda"}
    if kernel != "simt" and (precision == "float32" or q.device.name not in matrix_devices):
        raise ValueError(
            "matrix-unit attention needs explicit float16/bfloat16 precision and CUDA "
            "(kernel='wmma' Tensor Cores, kernel='sm100') or Metal (kernel='wmma' simdgroup matrices)")
    if BACKEND == "np" and precision != "float32":
        raise NotImplementedError("packed attention requires NEEDLE_BACKEND=nd")
    dims = _contract(*(x.realize_cached_data() for x in (q, k, v)))
    scale = 1.0 / math.sqrt(dims[-1]) if scale is None else float(scale)
    if not math.isfinite(scale) or abs(scale) > float(np.finfo(np.float32).max):
        raise ValueError("attention scale must be finite and representable in float32")
    # strides live on the cached NDArray, so views get checked in compute
    return _FlashAttention(bool(causal), scale, precision, kernel)(q, k, v)[0]
