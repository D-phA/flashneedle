"""no-grad gpu fast paths: fused layernorm, linear epilogue, grouped q/k/v projections.

every function checks that its kernel applies and otherwise returns None or runs the separate ops,
so needle's own modules stay the fallback and the training path."""
import math
import os

from needle import ops
from needle.autograd import Tensor, is_grad_enabled


def layer_norm_inference(layer, x):
    """one-launch layernorm, or None when it does not apply (training, cpu, odd shapes)."""
    mode = os.environ.get("NEEDLE_LAYER_NORM", "shared")
    if mode not in {"baseline", "fused", "shared"}:
        raise ValueError("NEEDLE_LAYER_NORM must be baseline, fused or shared")
    if (mode in {"fused", "shared"} and not is_grad_enabled() and getattr(x.device, "name", None) in ("cuda", "metal")
            and 1 <= len(x.shape) <= 8 and x.shape[-1] == layer.dim
            and 1 <= layer.dim <= (8192 if mode == "shared" else 1024) and math.isfinite(layer.eps)
            # kernels take eps as fp32: must fit in [min fp32 subnormal, fp32 max]
            and 1.401298464324817e-45 <= layer.eps <= 3.4028234663852886e38
            and layer.weight.shape == layer.bias.shape == (layer.dim,)
            and layer.weight.device == layer.bias.device == x.device):
        from needle.backend_ndarray import NDArray
        array, weight, bias = (a.realize_cached_data() for a in (x, layer.weight, layer.bias))
        entry = "layer_norm_inference" + _layer_norm_kernel_suffix()
        if not hasattr(x.device, entry):
            raise RuntimeError(f"rebuild the CUDA/Metal backend for {entry}")
        out = NDArray.make(x.shape, device=x.device)
        getattr(x.device, entry)(array._handle, weight._handle, bias._handle,
            out._handle, array.shape, array.strides, array._offset,
            weight._offset, bias._offset, weight.strides[0], bias.strides[0], layer.eps)
        return Tensor.make_const(out, requires_grad=False)
    return None


def _layer_norm_kernel_suffix():
    """kernel name suffix: row (default) = one cta per row, warp = one warp per row."""
    kernel = os.environ.get("NEEDLE_LAYER_NORM_KERNEL", "row")
    if kernel not in {"warp", "row"}:
        raise ValueError("NEEDLE_LAYER_NORM_KERNEL must be warp or row")
    return "_row" if kernel == "row" else ""


def shared_layer_norm_inference(x, layers):
    """3 layernorms on the same x (q/k/v), stats computed once.

    each layer keeps its own affine + output. no-grad cuda only; else (training,
    cpu, mismatched eps/shapes) just calls each layer.
    """
    if (os.environ.get("NEEDLE_LAYER_NORM", "shared") != "shared"
            or is_grad_enabled() or getattr(x.device, "name", None) != "cuda"
            or len(layers) != 3 or not 1 <= len(x.shape) <= 8):
        return tuple(layer(x) for layer in layers)
    dim, eps = x.shape[-1], layers[0].eps
    if (not 1 <= dim <= 8192 or not math.isfinite(eps)
            or not 1.401298464324817e-45 <= eps <= 3.4028234663852886e38
            or any(layer.dim != dim or layer.eps != eps
                   or layer.weight.shape != (dim,) or layer.bias.shape != (dim,)
                   or layer.weight.device != x.device or layer.bias.device != x.device for layer in layers)):
        return tuple(layer(x) for layer in layers)
    from needle.backend_ndarray import NDArray
    entry = "layer_norm_shared" + _layer_norm_kernel_suffix()
    if not hasattr(x.device, entry):
        raise RuntimeError(f"rebuild CUDA backend for {entry}")
    array = x.realize_cached_data()
    affines = [value.realize_cached_data() for layer in layers for value in (layer.weight, layer.bias)]
    outputs = [NDArray.make(x.shape, device=x.device) for _ in layers]
    getattr(x.device, entry)(array._handle, *(value._handle for value in affines),
        *(out._handle for out in outputs), array.shape, array.strides, array._offset,
        [value._offset for value in affines], [value.strides[0] for value in affines], eps)
    return tuple(Tensor.make_const(out, requires_grad=False) for out in outputs)


def linear_epilogue_mode():
    """fused = bias/relu/residual done in the gemm store; unfused = separate kernels;
    decode (default) = fuse only for <= DECODE_EPILOGUE_ROWS rows (fused store is slower on big prompt gemms).
    """
    mode = os.environ.get("NEEDLE_LINEAR_EPILOGUE", "decode")
    if mode not in {"unfused", "fused", "decode"}:
        raise ValueError("NEEDLE_LINEAR_EPILOGUE must be decode (default), fused or unfused")
    return mode


DECODE_EPILOGUE_ROWS = 8   # skinny gemm range (M <= 8); bigger calls use separate kernels


_EPILOGUE_GEMM_MODES = {"skinny2": 0, "wide": 1, "wide-forced": 2, "stream": 3}


def _fused_linear(linear, x, relu, residual):
    """fused gemm, or None if layout/mode doesn't fit."""
    device = x.device
    if getattr(device, "name", None) != "cuda" or len(x.shape) != 2:
        return None
    large = _EPILOGUE_GEMM_MODES.get(os.environ.get("NEEDLE_CUDA_MATMUL", "wide"))
    rows, k = x.shape
    n = linear.out_features
    if large is None or rows < 1 or k < 1 or n < 1 or k != linear.in_features:
        return None
    weight = linear.weight.realize_cached_data()
    if weight.shape != (k, n) or weight.device != device:
        return None
    bias = None
    if linear.bias is not None:
        bias = linear.bias.realize_cached_data()
        if bias.shape != (1, n) or bias.device != device or (n > 1 and bias.strides[1] != 1):
            return None
    res = None
    if residual is not None:
        res = residual.realize_cached_data()
        if res.shape != (rows, n) or res.device != device or not res.is_compact():
            return None
    if not hasattr(device, "matmul_epilogue"):
        raise RuntimeError("rebuild CUDA backend for the fused Linear epilogue")
    from needle.backend_ndarray import NDArray
    a, ad = x.realize_cached_data()._gemm_operand()
    b, bd = weight._gemm_operand()
    out = NDArray.make((rows, n), device=device)
    device.matmul_epilogue(a._handle, b._handle, out._handle, 1, rows, k, n, a._offset, b._offset,
        *ad, *bd, large, None if bias is None else bias._handle, 0 if bias is None else bias._offset,
        None if res is None else res._handle, 0 if res is None else res._offset, bool(relu))
    return Tensor.make_const(out, requires_grad=False)


def linear_inference(linear, x, *, relu=False, residual=None):
    """`residual + relu(linear(x))` (relu/residual optional), 2-D x.

    no-grad cuda + epilogue mode on -> one gemm, bitwise same as the separate ops.
    otherwise just runs the separate ops.
    """
    mode = linear_epilogue_mode()
    if (mode == "fused" or (mode == "decode" and len(x.shape) == 2 and x.shape[0] <= DECODE_EPILOGUE_ROWS)) \
            and not is_grad_enabled():
        out = _fused_linear(linear, x, relu, residual)
        if out is not None:
            return out
    y = linear(x)
    if relu:
        y = ops.relu(y)
    return y if residual is None else residual + y


def qkv_mode():
    """q/k/v projection launch mode at decode sizes (<= 8 rows).

    grouped: one launch, batch-of-3 plan. grouped-same: one launch, each proj keeps its own
    plan (bitwise same as separate). separate: 3 launches. auto (default): grouped at 1 row,
    grouped-same at 2-8 (faster of the two on b200).
    """
    mode = os.environ.get("NEEDLE_CUDA_QKV", "auto")
    if mode not in {"auto", "separate", "grouped", "grouped-same"}:
        raise ValueError("NEEDLE_CUDA_QKV must be auto (default), separate, grouped or grouped-same")
    return mode


_GROUPED_GEMM_MODES = {"skinny2": 0, "wide": 1, "wide-forced": 2}


def grouped_projections(xs, linears):
    """`linear(x)` for each (x, linear) pair in one launch, or None.

    needs: no grad, cuda, 3 same-shape 2-D inputs with 1..DECODE_EPILOGUE_ROWS rows, 3 bias-free
    same-shape linears, untransposed operands sharing one A / one B row stride.
    None -> caller runs the layers separately.
    """
    mode = qkv_mode()
    if mode == "separate" or is_grad_enabled() or len(xs) != 3 or len(linears) != 3:
        return None
    large = _GROUPED_GEMM_MODES.get(os.environ.get("NEEDLE_CUDA_MATMUL", "wide"))
    device = xs[0].device
    shape = xs[0].shape
    if large is None or getattr(device, "name", None) != "cuda" or len(shape) != 2:
        return None
    rows, k = shape
    n = linears[0].out_features
    if not 1 <= rows <= DECODE_EPILOGUE_ROWS or k < 1 or n < 1:
        return None
    a_ops, b_ops = [], []
    for x, linear in zip(xs, linears):
        if (x.shape != shape or x.device != device or linear.bias is not None
                or linear.in_features != k or linear.out_features != n):
            return None
        weight = linear.weight.realize_cached_data()
        if weight.shape != (k, n) or weight.device != device:
            return None
        a, (a_transposed, a_leading, _) = x.realize_cached_data()._gemm_operand()
        b, (b_transposed, b_leading, _) = weight._gemm_operand()
        if a_transposed or b_transposed:
            return None
        a_ops.append((a, a_leading))
        b_ops.append((b, b_leading))
    if len({leading for _, leading in a_ops}) != 1 or len({leading for _, leading in b_ops}) != 1:
        return None
    if not hasattr(device, "matmul_grouped3"):
        raise RuntimeError("rebuild CUDA backend for the grouped Q/K/V GEMM")
    from needle.backend_ndarray import NDArray
    outs = [NDArray.make((rows, n), device=device) for _ in range(3)]
    device.matmul_grouped3(*(a._handle for a, _ in a_ops), *(b._handle for b, _ in b_ops),
        *(out._handle for out in outs), [a._offset for a, _ in a_ops], [b._offset for b, _ in b_ops],
        rows, k, n, a_ops[0][1], b_ops[0][1], mode == "grouped-same" or (mode == "auto" and rows > 1), large)
    return tuple(Tensor.make_const(out, requires_grad=False) for out in outs)
