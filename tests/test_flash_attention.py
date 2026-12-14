"""Independent dense FP64 oracle, finite differences, and integration checks."""
import numpy as np
import pytest

import needle as ndl
from needle import ops, nn, autograd
from needle.backend_ndarray import NDArray


def dense_reference(q, k, v, grad=None, causal=True, scale=None):
    q, k, v = [np.asarray(x, dtype=np.float64) for x in (q, k, v)]
    group = q.shape[1] // k.shape[1]
    kr, vr = np.repeat(k, group, axis=1), np.repeat(v, group, axis=1)
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    scores = (q @ kr.swapaxes(-1, -2)) * scale
    tq, tk = q.shape[2], k.shape[2]
    if causal:
        mask = np.arange(tk)[None, :] <= np.arange(tq)[:, None] + tk - tq
        scores = np.where(mask, scores, -np.inf)
    shifted = np.exp(scores - scores.max(axis=-1, keepdims=True))
    p = shifted / shifted.sum(axis=-1, keepdims=True)
    out = p @ vr
    if grad is None:
        return out
    grad = np.asarray(grad, dtype=np.float64)
    dp = grad @ vr.swapaxes(-1, -2)
    ds = p * (dp - (dp * p).sum(axis=-1, keepdims=True))
    dq = (ds @ kr) * scale
    dk = (ds.swapaxes(-1, -2) @ q) * scale
    dv = p.swapaxes(-1, -2) @ grad
    return out, dq, dk.reshape(k.shape[0], k.shape[1], group, *k.shape[2:]).sum(axis=2), dv.reshape(v.shape[0], v.shape[1], group, *v.shape[2:]).sum(axis=2)


SHAPES = [
    (1, 1, 1, 1, 1, 1),
    (2, 4, 2, 7, 35, 5),
    (1, 2, 2, 33, 33, 31),
    (1, 4, 1, 17, 65, 33),
    (1, 2, 1, 1, 129, 64),
    (1, 2, 2, 9, 31, 65),
    (1, 2, 1, 5, 33, 128),
    (1, 1, 1, 3, 17, 129),
    (1, 1, 1, 2, 5, 256),
]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("causal", [False, True])
def test_fused_outputs_and_all_gradients(device, shape, causal):
    b, hq, hkv, tq, tk, d = shape
    rng = np.random.default_rng(43)
    data = [rng.normal(size=s).astype("float32") for s in
            [(b, hq, tq, d), (b, hkv, tk, d), (b, hkv, tk, d)]]
    g = rng.normal(size=data[0].shape).astype("float32")
    inputs = [ndl.Tensor(x, device=device) for x in data]
    expected = dense_reference(*data, g, causal)
    y = ops.flash_attention(*inputs, causal=causal)
    y.backward(ndl.Tensor(g, device=device, requires_grad=False))
    for actual, reference in zip([y] + [x.grad for x in inputs], expected):
        np.testing.assert_allclose(actual.numpy(), reference, rtol=8e-4, atol=2e-5)


@pytest.mark.parametrize("layout", ["offset", "permuted", "broadcast", "channel_stride"])
def test_attention_views_without_compaction(device, layout, monkeypatch):
    rng = np.random.default_rng(44)
    def make(length):
        if layout == "offset":
            raw = ndl.Tensor(rng.normal(size=(2, 2, length+3, 7)).astype("float32"), device=device).realize_cached_data()
            view = raw[:, :, 2:length+2, :]
        elif layout == "permuted":
            raw = ndl.Tensor(rng.normal(size=(2, length, 2, 7)).astype("float32"), device=device).realize_cached_data()
            view = raw.permute((0, 2, 1, 3))
        elif layout == "channel_stride":
            raw = ndl.Tensor(rng.normal(size=(2, 2, length, 14)).astype("float32"), device=device).realize_cached_data()
            view = raw[:, :, :, ::2]
        else:
            raw = ndl.Tensor(rng.normal(size=(1, 1, length, 7)).astype("float32"), device=device).realize_cached_data()
            view = raw.broadcast_to((2, 2, length, 7))
        return ndl.Tensor.make_const(view, requires_grad=True)
    q, k, v, g = [make(n) for n in (5, 35, 35, 5)]
    expected = dense_reference(q.numpy(), k.numpy(), v.numpy(), g.numpy())
    def forbidden(*args, **kwargs):
        raise AssertionError("attention should not compact or copy native inputs to host")
    compact = NDArray.compact
    def no_copy(x):
        if not x.is_compact():
            forbidden()
        return compact(x)
    with monkeypatch.context() as m:
        m.setattr(NDArray, "compact", no_copy)
        if device.name != "cpu_numpy":
            m.setattr(NDArray, "numpy", forbidden)
        y = ops.flash_attention(q, k, v)
        y.backward(g)
    for actual, reference in zip([y, q.grad, k.grad, v.grad], expected):
        np.testing.assert_allclose(actual.numpy(), reference, rtol=5e-4, atol=2e-5)


def test_backward_matches_finite_differences(device):
    rng = np.random.default_rng(45)
    data = [rng.normal(size=s).astype("float32") for s in
            [(1, 2, 2, 3), (1, 1, 3, 3), (1, 1, 3, 3)]]
    g = rng.normal(size=data[0].shape).astype("float32")
    tensors = [ndl.Tensor(x, device=device) for x in data]
    ops.flash_attention(*tensors, scale=0.7).backward(ndl.Tensor(g, device=device))
    # Differentiate an independent FP64 dense computation, not our backward formula.
    for which, tensor in enumerate(tensors):
        finite = np.empty_like(data[which])
        for index in np.ndindex(data[which].shape):
            plus, minus = [[x.astype("float64") for x in data] for _ in range(2)]
            plus[which][index] += 1e-5
            minus[which][index] -= 1e-5
            finite[index] = ((dense_reference(*plus, scale=0.7) - dense_reference(*minus, scale=0.7)) * g).sum() / 2e-5
        np.testing.assert_allclose(tensor.grad.numpy(), finite, rtol=5e-4, atol=2e-5)


def test_future_tokens_cannot_change_prefix_or_receive_gradient(device):
    rng = np.random.default_rng(46)
    data = [rng.normal(size=(1, 2, 35, 7)).astype("float32") for _ in range(3)]
    q, k, v = [ndl.Tensor(x, device=device) for x in data]
    y = ops.flash_attention(q, k, v)
    g = np.zeros_like(data[0]); g[:, :, :4] = 1
    y.backward(ndl.Tensor(g, device=device))
    np.testing.assert_array_equal(k.grad.numpy()[:, :, 4:], 0)
    np.testing.assert_array_equal(v.grad.numpy()[:, :, 4:], 0)
    for x in data[1:]:
        x[:, :, 4:] += 30
    changed = ops.flash_attention(q, *(ndl.Tensor(x, device=device) for x in data[1:]))
    np.testing.assert_array_equal(y.numpy()[:, :, :4], changed.numpy()[:, :, :4])


@pytest.mark.parametrize("lazy", [False, True])
def test_shared_inputs_multiple_calls_and_no_grad(device, lazy):
    rng = np.random.default_rng(47)
    data = [rng.normal(size=(1, 2, 7, 5)).astype("float32") for _ in range(3)]
    q, k, v = [ndl.Tensor(x, device=device) for x in data]
    old = autograd.LAZY_MODE
    try:
        autograd.LAZY_MODE = lazy
        a = ops.flash_attention(q, k, v, scale=0.4)
        b = ops.flash_attention(q, v, k, scale=0.7)
        (a + b).sum().backward()
        ra = dense_reference(*data, np.ones_like(data[0]), scale=0.4)
        rb = dense_reference(data[0], data[2], data[1], np.ones_like(data[0]), scale=0.7)
        for actual, expected in [(q.grad, ra[1]+rb[1]), (k.grad, ra[2]+rb[3]), (v.grad, ra[3]+rb[2])]:
            np.testing.assert_allclose(actual.numpy(), expected, rtol=5e-4, atol=2e-5)
        with ndl.no_grad():
            y = ops.flash_attention(q, k, v, scale=0.4)
        assert y.op is None and not y.requires_grad
        np.testing.assert_allclose(y.numpy(), ra[0], rtol=5e-4, atol=2e-5)
    finally:
        autograd.LAZY_MODE = old


def test_higher_order_gradient_is_explicitly_unsupported(device):
    inputs = [ndl.Tensor(np.ones((1, 1, 2, 3), dtype="float32"), device=device) for _ in range(3)]
    ops.flash_attention(*inputs).sum().backward()
    with pytest.raises(NotImplementedError, match="first-order"):
        inputs[0].grad.sum().backward()


@pytest.mark.parametrize("scale", [0.0, -0.2, 1.0])
def test_scale_and_large_logits(device, scale):
    rng = np.random.default_rng(48)
    data = [rng.normal(size=(1, 1, 7, 9)).astype("float32") for _ in range(3)]
    data[0] *= 12; data[1] *= 12
    inputs = [ndl.Tensor(x, device=device) for x in data]
    expected = dense_reference(*data, np.ones_like(data[0]), scale=scale)
    y = ops.flash_attention(*inputs, scale=scale); y.sum().backward()
    for actual, ref in zip([y]+[x.grad for x in inputs], expected):
        np.testing.assert_allclose(actual.numpy(), ref, rtol=2e-3, atol=3e-4)


def test_bad_contracts_rejected(device):
    def tensor(shape): return ndl.Tensor(np.ones(shape, dtype="float32"), device=device)
    q, k, v = [tensor((1, 2, 3, 5)) for _ in range(3)]
    for bad in [float("inf"), float("nan"), 1e40]:
        with pytest.raises(ValueError, match="scale"):
            ops.flash_attention(q, k, v, scale=bad)
    for bad in [tensor((1, 2, 5)), tensor((2, 2, 3, 5)), tensor((1, 3, 3, 5)), tensor((1, 2, 3, 6))]:
        with pytest.raises(ValueError): ops.flash_attention(bad, k, v)
    with pytest.raises(ValueError, match="Tq <= Tk"):
        ops.flash_attention(tensor((1, 2, 4, 5)), k, v)
    raw = q.realize_cached_data()
    bad_view = NDArray.make(raw.shape, device=device, handle=raw._handle, offset=raw.size)
    with pytest.raises(ValueError, match="allocation"):
        ops.flash_attention(ndl.Tensor.make_const(bad_view), k, v)
    with pytest.raises(ValueError, match="gradient"):
        ops.flash_attention(q, k, v).backward(tensor((1, 2, 2, 5)))


def test_transformer_forward_training_step_and_dense_fallback(device, monkeypatch):
    rng = np.random.default_rng(49)
    dense = nn.Transformer(8, 12, 2, num_head=2, dim_head=4, dropout=0,
                           batch_first=True, sequence_len=16, device=device)
    flash = nn.Transformer(8, 12, 2, num_head=2, dim_head=4, dropout=0,
                           batch_first=True, sequence_len=16, device=device,
                           attention_backend="flash")
    for a, b in zip(dense.parameters(), flash.parameters()): b.data = a.data
    data = rng.normal(size=(2, 5, 8)).astype("float32")
    xd, xf = [ndl.Tensor(data, device=device) for _ in range(2)]
    yd, yf = dense(xd)[0], flash(xf)[0]
    np.testing.assert_allclose(yf.numpy(), yd.numpy(), rtol=8e-4, atol=5e-5)
    yd.sum().backward(); yf.sum().backward()
    for a, b in zip([xd]+dense.parameters(), [xf]+flash.parameters()):
        np.testing.assert_allclose(b.grad.numpy(), a.grad.numpy(), rtol=2e-3, atol=3e-4)
    optd, optf = ndl.optim.SGD(dense.parameters(), lr=1e-3), ndl.optim.SGD(flash.parameters(), lr=1e-3)
    optd.step(); optf.step()
    for a, b in zip(dense.parameters(), flash.parameters()):
        np.testing.assert_allclose(b.numpy(), a.numpy(), rtol=2e-3, atol=3e-5)
    q = ndl.Tensor(rng.normal(size=(1, 2, 5, 4)).astype("float32"), device=device)
    attention = nn.MultiHeadAttention(causal=True, dropout=0.2, device=device, attention_backend="flash")
    calls = []
    original = ops.flash_attention
    def counted(*args, **kwargs):
        calls.append(True); return original(*args, **kwargs)
    monkeypatch.setattr(ops, "flash_attention", counted)
    out, p = attention(q, q, q)  # Requested probabilities: preserve the dense API.
    assert p is not None and not calls
    attention(q, q, q, need_weights=False)  # Training dropout: dense fallback.
    assert not calls
    attention.eval()
    out, p = attention(q, q, q, need_weights=False)
    assert p is None and len(calls) == 1


def test_saved_forward_state_scales_linearly(device):
    q = ndl.Tensor(np.ones((1, 2, 67, 8), dtype="float32"), device=device)
    y = ops.flash_attention(q, q, q)
    # The custom op saves only its output and one LSE per query row.
    saved = y.inputs[0].realize_cached_data()
    assert [x.shape for x in saved] == [(1, 2, 67, 8), (1, 2, 67)]


@pytest.mark.parametrize("backend", ["dense", "flash"])
def test_repeated_first_order_training_releases_graphs(device, backend):
    # Disable Python's cyclic GC to expose accidental graph retention. This is
    # the benchmark's explicit first-order backward mode, not double backward.
    import gc
    rng = np.random.default_rng(50)
    data = [rng.normal(size=(1, 2, 7, 5)).astype("float32") for _ in range(3)]
    inputs = [ndl.Tensor(x, device=device) for x in data]
    grad = ndl.Tensor(np.ones_like(data[0]), device=device, requires_grad=False)
    attention = nn.MultiHeadAttention(causal=True, device=device, attention_backend=backend)
    expected = dense_reference(*data, np.ones_like(data[0]))
    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        live = []
        for _ in range(12):
            for x in inputs:
                x.grad = None
            y = attention(*inputs, need_weights=False)[0]
            with ndl.no_grad():
                y.backward(grad)
            for x, ref in zip(inputs, expected[1:]):
                assert x.grad.op is None and not x.grad.requires_grad
                np.testing.assert_allclose(x.grad.numpy(), ref, rtol=8e-4, atol=2e-5)
            del y
            live.append(autograd.TENSOR_COUNTER)
        assert len(set(live[1:])) == 1, live
    finally:
        if was_enabled:
            gc.enable()
