"""Independent rounding/dense-gradient oracle for explicit attention precision."""

import gc
import weakref
import numpy as np
import ml_dtypes
import pytest
import needle as ndl
from needle import ops, nn, autograd
from needle.backend_ndarray import NDArray
from test_flash_attention import dense_reference, SHAPES


def rounded(x, precision):
    dtype = np.float16 if precision == "float16" else ml_dtypes.bfloat16
    return np.asarray(x).astype(dtype).astype(np.float32)


@pytest.fixture(
    params=[
        ("float16", "simt"),
        ("bfloat16", "simt"),
        ("float16", "wmma"),
        ("bfloat16", "wmma"),
        ("float16", "sm100"),
        ("bfloat16", "sm100"),
    ]
)
def mode(request, device):
    precision, kernel = request.param
    if kernel != "simt":
        if device.name == "metal" and kernel == "wmma":
            return dict(precision=precision, kernel=kernel)  # simdgroup-matrix kernel
        if device.name != "cuda":
            pytest.skip("Tensor Cores require CUDA")
        if precision == "bfloat16" and device.compute_capability()[0] < 8:
            pytest.skip("BF16 Tensor Cores require SM80+")
    if kernel == "sm100" and (
        device.compute_capability() != (10, 0) or not device.__sm100_enabled__
    ):
        pytest.skip("SM100a candidate requires B200 and an SM100a backend build")
    return dict(precision=precision, kernel=kernel)


@pytest.mark.parametrize(
    "shape",
    SHAPES[:7]
    + [(1, 4, 2, 65, 81, 64), (1, 2, 1, 129, 145, 128), (1, 2, 1, 257, 273, 64)],
)
@pytest.mark.parametrize("causal", [False, True])
def test_precision_outputs_and_gradients(device, mode, shape, causal):
    b, hq, hkv, tq, tk, d = shape
    rng = np.random.default_rng(102)
    data = [
        rng.normal(size=s).astype(np.float32)
        for s in [(b, hq, tq, d), (b, hkv, tk, d), (b, hkv, tk, d)]
    ]
    grad = rng.normal(size=data[0].shape).astype(np.float32)
    expected = dense_reference(
        *(rounded(x, mode["precision"]) for x in data), grad, causal
    )
    tensors = [ndl.Tensor(x, device=device) for x in data]
    y = ops.flash_attention(*tensors, causal=causal, **mode)
    with ndl.no_grad():
        y.backward(ndl.Tensor(grad, device=device))
    # SIMT has no probability rounding. Tensor Core PV adds a declared 16-bit
    # rounding step; both absolute and norm-relative errors must pass.
    tol = (
        (0.02 if mode["precision"] == "bfloat16" else 0.003)
        if mode["kernel"] != "simt"
        else 5e-5
    )
    for actual, ref in zip([y] + [x.grad for x in tensors], expected):
        a = actual.numpy()
        assert actual.dtype == "float32"
        np.testing.assert_allclose(a, ref, rtol=tol, atol=tol)
        assert np.linalg.norm(a - ref) <= tol * max(1.0, np.linalg.norm(ref))
    saved = y.inputs[0].realize_cached_data()[1]._attention_state
    assert saved.nbytes == 2 * sum(x.size for x in data)
    assert saved.kernel == mode["kernel"]


@pytest.mark.parametrize("precision", ["float16", "bfloat16"])
def test_storage_rounding_ties_subnormals_and_extremes(device, precision):
    # With one key, output equals V: isolates storage conversion from softmax.
    values = np.array(
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            1 + 2**-11,
            1 + 3 * 2**-11,
            1 + 2**-8,
            1 + 3 * 2**-8,
            2**-24,
            2**-25,
            3 * 2**-25,
            2**-14,
            65504.0,
            -65504.0,
            1e-38,
            1e-40,
        ],
        dtype=np.float32,
    )
    z = ndl.Tensor(np.zeros((1, 1, 1, len(values)), dtype=np.float32), device=device)
    v = ndl.Tensor(values.reshape(z.shape), device=device)
    y = ops.flash_attention(z, z, v, precision=precision)
    expected = rounded(values, precision).reshape(z.shape)
    if device.name == "metal":
        # Apple GPUs flush FP32 subnormals to zero in arithmetic (x * 1.0 -> 0), so the
        # attention output of a subnormal BF16 value is 0 there. Storage rounding is exact.
        expected = np.where(np.abs(expected) < np.finfo(np.float32).tiny, 0.0, expected)
    np.testing.assert_array_equal(y.numpy(), expected)


@pytest.mark.parametrize(
    "layout", ["offset", "permuted", "broadcast", "channel_stride"]
)
def test_precision_views_pack_on_device(device, mode, layout, monkeypatch):
    rng = np.random.default_rng(103)

    def make(t):
        shape = (2, 2, t + 2, 14)
        x = NDArray(rng.normal(size=shape).astype(np.float32), device=device)
        if layout == "offset":
            x = x[:, :, 1 : t + 1, :]
        elif layout == "channel_stride":
            x = x[:, :, :t, ::2]
        elif layout == "broadcast":
            x = x[0:1, 0:1, :t, :].broadcast_to((2, 2, t, 14))
        else:
            x = x[:, :, :t, :].permute((1, 0, 2, 3))
        return ndl.Tensor.make_const(x, requires_grad=True)

    q, k, v, g = [make(t) for t in (17, 35, 35, 17)]
    expected = dense_reference(
        *(rounded(x.numpy(), mode["precision"]) for x in (q, k, v)), g.numpy()
    )

    def forbidden(*args, **kw):
        raise AssertionError("packing must not copy to host or compact FP32 views")

    compact = NDArray.compact

    def no_copy(x):
        if not x.is_compact():
            forbidden()
        return compact(x)

    with monkeypatch.context() as m:
        m.setattr(NDArray, "compact", no_copy)
        if device.name != "cpu_numpy":
            m.setattr(NDArray, "numpy", forbidden)
        y = ops.flash_attention(q, k, v, **mode)
        with ndl.no_grad():
            y.backward(g)
    tol = (
        (0.02 if mode["precision"] == "bfloat16" else 0.003)
        if mode["kernel"] != "simt"
        else 5e-5
    )
    for a, r in zip([y, q.grad, k.grad, v.grad], expected):
        np.testing.assert_allclose(a.numpy(), r, rtol=tol, atol=tol)


@pytest.mark.parametrize("lazy", [False, True])
def test_precision_per_call_state_and_surrogate_gradient(device, mode, lazy):
    rng = np.random.default_rng(104)
    data = [rng.normal(size=(1, 2, 5, 7)).astype(np.float32) for _ in range(3)]
    xs = [ndl.Tensor(x, device=device) for x in data]
    old = autograd.LAZY_MODE
    try:
        autograd.LAZY_MODE = lazy
        a = ops.flash_attention(*xs, scale=0.3, **mode)
        b = ops.flash_attention(xs[0], xs[2], xs[1], scale=0.7, **mode)
        loss = (a + b).sum()
        with ndl.no_grad():
            loss.backward()
        r = [rounded(x, mode["precision"]) for x in data]
        ra = dense_reference(*r, np.ones_like(r[0]), scale=0.3)
        rb = dense_reference(r[0], r[2], r[1], np.ones_like(r[0]), scale=0.7)
        tol = 0.025 if mode["precision"] == "bfloat16" else 0.004
        for x, ref in zip(xs, [ra[1] + rb[1], ra[2] + rb[3], ra[3] + rb[2]]):
            np.testing.assert_allclose(x.grad.numpy(), ref, rtol=tol, atol=tol)
        sa = a.inputs[0].realize_cached_data()[1]._attention_state
        sb = b.inputs[0].realize_cached_data()[1]._attention_state
        assert sa is not sb
        with ndl.no_grad():
            y = ops.flash_attention(*xs, **mode)
        assert y.op is None
    finally:
        autograd.LAZY_MODE = old


def test_precision_model_training_step_and_explicit_fallback(device, mode):
    np.random.seed(105)
    model = nn.Transformer(
        8,
        12,
        2,
        num_head=2,
        dim_head=4,
        dropout=0,
        batch_first=True,
        sequence_len=16,
        device=device,
        attention_backend="flash",
        attention_precision=mode["precision"],
        attention_kernel=mode["kernel"],
    )
    x = ndl.Tensor(np.random.normal(size=(2, 5, 8)).astype(np.float32), device=device)
    optimizer = ndl.optim.SGD(model.parameters(), lr=1e-3)
    before = [p.numpy().copy() for p in model.parameters()]
    y = model(x)[0]
    loss = y.sum()
    with ndl.no_grad():
        loss.backward()
    for p in [x] + model.parameters():
        assert np.isfinite(p.grad.numpy()).all() and p.grad.dtype == "float32"
    optimizer.step()
    assert any(np.any(p.numpy() != a) for p, a in zip(model.parameters(), before))
    mha = nn.MultiHeadAttention(
        causal=True,
        attention_backend="flash",
        device=device,
        attention_precision=mode["precision"],
        attention_kernel=mode["kernel"],
    )
    q = ndl.Tensor(np.ones((1, 1, 3, 4), dtype=np.float32), device=device)
    with pytest.raises(ValueError, match="need_weights=False"):
        mha(q, q, q)
    mha.dropout.p = 0.2
    with pytest.raises(ValueError, match="dropout=0"):
        mha(q, q, q, need_weights=False)


def test_precision_bad_contracts(device):
    q = ndl.Tensor(np.ones((1, 1, 3, 4), dtype=np.float32), device=device)
    for kw in [dict(precision="int8"), dict(kernel="unknown"), dict(kernel="wmma")]:
        with pytest.raises(ValueError):
            ops.flash_attention(q, q, q, **kw)
    if device.name not in ("cuda", "metal"):
        with pytest.raises(ValueError, match="CUDA"):
            ops.flash_attention(q, q, q, precision="float16", kernel="wmma")
    if device.name != "cuda":
        with pytest.raises(ValueError, match="CUDA"):
            ops.flash_attention(q, q, q, precision="float16", kernel="sm100")


def test_precision_repeated_first_order_training_releases_graphs(device):
    q = ndl.Tensor(np.ones((1, 1, 3, 4), dtype=np.float32), device=device)
    gc.collect()
    old = gc.isenabled()
    gc.disable()
    try:
        base = autograd.TENSOR_COUNTER
        for _ in range(10):
            q.grad = None
            y = ops.flash_attention(q, q, q, precision="float16")
            lse = y.inputs[0].realize_cached_data()[1]
            ref = weakref.ref(lse)
            loss = y.sum()
            with ndl.no_grad():
                loss.backward()
            del y, lse, loss
            assert ref() is None
            assert autograd.TENSOR_COUNTER - base == 1
    finally:
        if old:
            gc.enable()


@pytest.mark.parametrize("scale", [0.0, -0.2, 1.0])
def test_precision_mask_and_large_logits(device, mode, scale):
    rng = np.random.default_rng(106)
    data = [rng.normal(size=(1, 2, 35, 7)).astype(np.float32) for _ in range(3)]
    data[0] *= 12
    data[1] *= 12
    xs = [ndl.Tensor(x, device=device) for x in data]
    grad = np.zeros_like(data[0])
    grad[:, :, :4] = 1
    y = ops.flash_attention(*xs, scale=scale, **mode)
    with ndl.no_grad():
        y.backward(ndl.Tensor(grad, device=device))
    ref = dense_reference(
        *(rounded(x, mode["precision"]) for x in data), grad, scale=scale
    )
    tol = 0.03 if mode["precision"] == "bfloat16" else 0.005
    for a, r in zip([y] + [x.grad for x in xs], ref):
        np.testing.assert_allclose(a.numpy(), r, atol=tol, rtol=tol)
    for x in xs[1:]:
        np.testing.assert_array_equal(x.grad.numpy()[:, :, 4:], 0)
    for x in data[1:]:
        x[:, :, 4:] += 30
    changed = ops.flash_attention(
        xs[0], *(ndl.Tensor(x, device=device) for x in data[1:]), scale=scale, **mode
    )
    np.testing.assert_array_equal(y.numpy()[:, :, :4], changed.numpy()[:, :, :4])


def test_precision_unsupported_gpu_paths_fail_explicitly(device):
    if device.name == "metal":
        # The simdgroup-matrix kernel mirrors the CUDA WMMA head-dimension limit.
        q = ndl.Tensor(np.ones((1, 1, 1, 129), dtype=np.float32), device=device)
        for precision in ("float16", "bfloat16"):
            with pytest.raises(ValueError, match="D <= 128"):
                ops.flash_attention(q, q, q, precision=precision, kernel="wmma")
        return
    if device.name != "cuda":
        pytest.skip("CUDA dispatch check")
    q = ndl.Tensor(np.ones((1, 1, 1, 129), dtype=np.float32), device=device)
    with pytest.raises(ValueError, match="D <= 128"):
        ops.flash_attention(q, q, q, precision="float16", kernel="wmma")
    q = ndl.Tensor(np.ones((1, 1, 1, 16), dtype=np.float32), device=device)
    if device.compute_capability()[0] < 8:
        with pytest.raises(ValueError, match="precision|SM80"):
            ops.flash_attention(q, q, q, precision="bfloat16", kernel="wmma")
    if not device.__sm100_enabled__:
        with pytest.raises(ValueError, match="sm_100a"):
            ops.flash_attention(q, q, q, precision="float16", kernel="sm100")
