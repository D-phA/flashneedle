"""Fused Linear epilogue (opt-in NEEDLE_LINEAR_EPILOGUE=fused): bias + relu + residual in the GEMM.

CPU: switch and fallback (exactly the separate ops). CUDA (skips without a GPU): fused equals
GEMM + separate ops bit for bit over decode and prompt shapes, every GEMM mode, split-K, NaNs,
transposed fallback; binding checks; model prompt/decode eager and replayed.
"""
import numpy as np
import pytest

import needle as ndl
from needle import nn
from needle.backend_ndarray import NDArray
from needle.nn.inference import linear_epilogue_mode, linear_inference


def tensor(x, device):
    return ndl.Tensor(x, device=device, requires_grad=False)


def model_outputs(model, device, data, prompt, steps, layout):
    """The cached prompt's outputs, then each decode step's, as one array."""
    batch = data.shape[0]
    state = model.create_cache(batch, layout=layout, precision="float32", page_size=4)
    try:
        with ndl.no_grad():
            pieces = [model.forward_cached(tensor(data[:, :prompt], device), state)[0].numpy()]
            pieces += [model.forward_cached(tensor(data[:, prompt + i:prompt + i + 1], device), state)[0].numpy()
                       for i in range(steps)]
    finally:
        state.close()
    return np.concatenate(pieces, axis=1)


def small_model(device, width=64, layers=2, length=16):
    np.random.seed(9100)
    model = nn.Transformer(width, 4 * width, layers, num_head=4, dim_head=16, batch_first=True,
                           sequence_len=length, device=device, attention_backend="flash",
                           attention_precision="float32")
    model.eval()
    return model


def test_mode_switch(monkeypatch):
    monkeypatch.delenv("NEEDLE_LINEAR_EPILOGUE", raising=False)
    assert linear_epilogue_mode() == "decode"   # the default
    for mode in ("fused", "unfused", "decode"):
        monkeypatch.setenv("NEEDLE_LINEAR_EPILOGUE", mode)
        assert linear_epilogue_mode() == mode
    monkeypatch.setenv("NEEDLE_LINEAR_EPILOGUE", "fuse")
    with pytest.raises(ValueError, match=r"NEEDLE_LINEAR_EPILOGUE must be decode \(default\), fused or unfused"):
        linear_epilogue_mode()


@pytest.mark.parametrize("rows,fused", [(1, True), (8, True), (9, False), (300, False)])
def test_decode_mode_fuses_only_decode_rows(monkeypatch, rows, fused):
    """decode takes the fused path for at most eight rows (the skinny GEMMs) and the separate
    operations above; fused takes it at every size."""
    from needle.nn import inference
    seen = []
    monkeypatch.setattr(inference, "_fused_linear", lambda linear, x, relu, residual: seen.append(x.shape) or None)
    linear = nn.Linear(16, 24, device=ndl.cpu())
    x = tensor(np.ones((rows, 16), dtype="float32"), ndl.cpu())
    with ndl.no_grad():
        for mode, want in [("decode", fused), ("fused", True), ("unfused", False)]:
            seen.clear()
            monkeypatch.setenv("NEEDLE_LINEAR_EPILOGUE", mode)
            inference.linear_inference(linear, x)
            assert bool(seen) == want, (mode, rows)
    seen.clear()
    monkeypatch.setenv("NEEDLE_LINEAR_EPILOGUE", "decode")
    inference.linear_inference(linear, x)      # gradients on: never the fused path
    assert not seen and inference.DECODE_EPILOGUE_ROWS == 8


def test_decode_graph_key_tracks_the_switch():
    """A step captured under one epilogue mode must not replay under the other."""
    from needle import decode_graph
    assert "NEEDLE_LINEAR_EPILOGUE" in decode_graph.KEY_ENVIRONMENT


@pytest.mark.parametrize("relu", [False, True])
@pytest.mark.parametrize("with_residual", [False, True])
def test_cpu_fallback_is_the_separate_operations(monkeypatch, relu, with_residual):
    monkeypatch.setenv("NEEDLE_LINEAR_EPILOGUE", "fused")
    device = ndl.cpu()
    rng = np.random.default_rng(9101)
    linear = nn.Linear(24, 40, device=device)
    x = tensor(rng.normal(size=(5, 24)).astype("float32"), device)
    residual = tensor(rng.normal(size=(5, 40)).astype("float32"), device) if with_residual else None
    with ndl.no_grad():
        got = linear_inference(linear, x, relu=relu, residual=residual).numpy()
        want = linear(x)
        if relu:
            want = ndl.ops.relu(want)
        if residual is not None:
            want = residual + want
    np.testing.assert_array_equal(got, want.numpy())


@pytest.mark.parametrize("mode,branch_calls", [("fused", 1 + 4), ("decode", 4)])
@pytest.mark.parametrize("layout", ["contiguous", "paged"])
def test_cpu_fused_branch_matches_the_original_layer(monkeypatch, layout, mode, branch_calls):
    """On the CPU linear_inference falls back, so this checks the branch's operation order.
    fused takes the branch in the prompt (2 x 12 rows) and every step; decode only in the steps."""
    device = ndl.cpu()
    model = small_model(device)
    data = np.random.default_rng(9102).normal(size=(2, 16, 64)).astype("float32")
    monkeypatch.setenv("NEEDLE_LINEAR_EPILOGUE", "unfused")
    original = model_outputs(model, device, data, 12, 4, layout)
    from needle.nn import inference
    calls = []
    real = inference.linear_inference
    monkeypatch.setattr(inference, "linear_inference", lambda *a, **kw: calls.append(1) or real(*a, **kw))
    monkeypatch.setenv("NEEDLE_LINEAR_EPILOGUE", mode)
    fused = model_outputs(model, device, data, 12, 4, layout)
    assert len(calls) == 2 * 3 * branch_calls   # layers x (out projection, linear1, linear2) x calls
    assert np.abs(original).max() > 0
    np.testing.assert_array_equal(fused, original)


def test_training_mode_keeps_the_original_branch(monkeypatch):
    """The fused branch drops the dropouts, so it runs only in eval mode."""
    monkeypatch.setenv("NEEDLE_LINEAR_EPILOGUE", "fused")
    layer = nn.TransformerLayer(16, 2, 8, 32, device=ndl.cpu())
    layer.train()
    calls = []
    original = layer.dropout1.forward
    layer.dropout1.forward = lambda x: calls.append(1) or original(x)

    class Cache:   # attention.forward_cached is replaced; the cache is never used
        pass

    layer.attention.forward_cached = lambda x, cache, lengths, **kw: x * 0.5
    x = tensor(np.ones((1, 3, 16), dtype="float32"), ndl.cpu())
    layer.forward_cached(x, Cache(), [3], kernel="simt", num_splits=1)
    assert calls == [1]


# ----------------------------------------------------------------- CUDA checks

@pytest.fixture
def cuda(device, monkeypatch):
    if device.name != "cuda":
        pytest.skip("native fused Linear epilogue")
    if not hasattr(device.mod, "matmul_epilogue"):
        pytest.fail("stale CUDA backend: rebuild for the fused Linear epilogue")
    monkeypatch.setenv("NEEDLE_LINEAR_EPILOGUE", "fused")
    return device


def fused_and_separate(monkeypatch, device, linear, x, relu, residual):
    """linear_inference under fused and unfused: both results, as numpy arrays."""
    with ndl.no_grad():
        monkeypatch.setenv("NEEDLE_LINEAR_EPILOGUE", "fused")
        fused = linear_inference(linear, x, relu=relu, residual=residual).numpy()
        monkeypatch.setenv("NEEDLE_LINEAR_EPILOGUE", "unfused")
        separate = linear_inference(linear, x, relu=relu, residual=residual).numpy()
        monkeypatch.setenv("NEEDLE_LINEAR_EPILOGUE", "fused")
    return fused, separate


SHAPES = [   # (M, K, N): decode rows 1-8 (skinny2 and skinny, with and without split-K), prompt rows
    (1, 64, 256), (1, 2048, 8192), (1, 8192, 2048), (1, 37, 33), (2, 64, 100), (3, 1024, 1024),
    (5, 128, 36), (8, 2048, 2048), (9, 64, 64), (64, 48, 130), (130, 96, 200), (1024, 256, 512),
    (2048, 64, 1027)]


@pytest.mark.parametrize("matmul", ["wide", "wide-forced", "skinny2"])
@pytest.mark.parametrize("m,k,n", SHAPES)
def test_cuda_fused_equals_separate(cuda, monkeypatch, matmul, m, k, n):
    monkeypatch.setenv("NEEDLE_CUDA_MATMUL", matmul)
    rng = np.random.default_rng(9110 + m + k + n)
    for bias, relu, with_residual in [(True, True, False), (True, False, True), (False, False, True),
                                      (True, False, False), (False, True, False), (True, True, True)]:
        linear = nn.Linear(k, n, bias=bias, device=cuda)
        x = tensor(rng.normal(size=(m, k)).astype("float32"), cuda)
        residual = tensor(rng.normal(size=(m, n)).astype("float32"), cuda) if with_residual else None
        fused, separate = fused_and_separate(monkeypatch, cuda, linear, x, relu, residual)
        np.testing.assert_array_equal(fused, separate, err_msg=f"bias={bias} relu={relu} residual={with_residual}")


def test_cuda_nan_and_signed_zero(cuda, monkeypatch):
    rng = np.random.default_rng(9111)
    for m in (1, 4, 300):
        linear = nn.Linear(32, 64, device=cuda)
        data = rng.normal(size=(m, 32)).astype("float32")
        data[0, 3] = np.nan
        data[-1, :] = 0.0
        x = tensor(data, cuda)
        residual = tensor(np.where(rng.random((m, 64)) < 0.1, np.nan, -0.0).astype("float32"), cuda)
        for relu, res in [(True, None), (True, residual), (False, residual)]:
            fused, separate = fused_and_separate(monkeypatch, cuda, linear, x, relu, res)
            np.testing.assert_array_equal(np.signbit(fused), np.signbit(separate))
            np.testing.assert_array_equal(fused, separate)


def test_cuda_transposed_input_uses_the_fallback_kernel(cuda, monkeypatch):
    """A column-major input reaches the GEMMs as a transposed A: the plain kernels, then EpilogueKernel."""
    rng = np.random.default_rng(9112)
    for m in (1, 6, 200):
        linear = nn.Linear(48, 80, device=cuda)
        x = tensor(rng.normal(size=(48, m)).astype("float32"), cuda).transpose((1, 0))
        residual = tensor(rng.normal(size=(m, 80)).astype("float32"), cuda)
        fused, separate = fused_and_separate(monkeypatch, cuda, linear, x, True, residual)
        np.testing.assert_array_equal(fused, separate)


def test_cuda_other_modes_and_layouts_fall_back(cuda, monkeypatch):
    """Modes outside the default dispatch, and a non-compact residual, run the separate operations."""
    rng = np.random.default_rng(9113)
    linear = nn.Linear(16, 24, device=cuda)
    x = tensor(rng.normal(size=(4, 16)).astype("float32"), cuda)
    base = tensor(rng.normal(size=(24, 4)).astype("float32"), cuda)
    for matmul, residual in [("custom", None), ("pipeline", None), ("wide", base.transpose((1, 0)))]:
        monkeypatch.setenv("NEEDLE_CUDA_MATMUL", matmul)
        fused, separate = fused_and_separate(monkeypatch, cuda, linear, x, True, residual)
        np.testing.assert_array_equal(fused, separate)


def test_cuda_binding_batched_and_checked(cuda):
    """Batch items, each with its own residual block, and the argument checks."""
    rng = np.random.default_rng(9114)
    batch, m, k, n = 3, 5, 40, 72
    for rows in (m, 300):
        a = rng.normal(size=(batch, rows, k)).astype("float32")
        b = rng.normal(size=(batch, k, n)).astype("float32")
        bias = rng.normal(size=(n,)).astype("float32")
        res = rng.normal(size=(batch, rows, n)).astype("float32")
        A, B, Bias, Res = (NDArray(v, device=cuda) for v in (a, b, bias, res))
        out = NDArray.make((batch, rows, n), device=cuda)
        cuda.matmul_epilogue(A._handle, B._handle, out._handle, batch, rows, k, n, 0, 0,
            False, k, rows * k, False, n, k * n, 1, Bias._handle, 0, Res._handle, 0, True)
        # The batched plan may split K differently from numpy's order, so this one is approximate.
        want = res + np.maximum(np.matmul(a.astype(np.float64), b) + bias, 0)
        np.testing.assert_allclose(out.numpy(), want, rtol=1e-5, atol=1e-4)
    A = NDArray(rng.normal(size=(4, 8)).astype("float32"), device=cuda)
    B = NDArray(rng.normal(size=(8, 16)).astype("float32"), device=cuda)
    out = NDArray.make((4, 16), device=cuda)
    short = NDArray(np.zeros(15, dtype="float32"), device=cuda)
    args = (A._handle, B._handle, out._handle, 1, 4, 8, 16, 0, 0, False, 8, 0, False, 16, 0)
    with pytest.raises(ValueError, match="bias out of bounds"):
        cuda.matmul_epilogue(*args, 1, short._handle, 0, None, 0, False)
    with pytest.raises(ValueError, match="residual out of bounds"):
        cuda.matmul_epilogue(*args, 1, None, 0, short._handle, 0, False)
    with pytest.raises(ValueError, match="must not alias"):
        cuda.matmul_epilogue(*args, 1, None, 0, out._handle, 0, False)
    with pytest.raises(ValueError, match="unknown GEMM mode"):   # 3 is stream
        cuda.matmul_epilogue(*args, 4, None, 0, None, 0, False)


@pytest.mark.parametrize("graph", ["off", "replay"])
@pytest.mark.parametrize("layout", ["contiguous", "paged"])
@pytest.mark.parametrize("mode", ["fused", "decode"])
def test_cuda_model_matches_unfused(cuda, monkeypatch, layout, graph, mode):
    """A 2-layer model's cached prompt and decode: under fused every Linear takes the fused store;
    under decode (the default) only the decode steps' do (3 rows), and the prompt's (36) do not."""
    monkeypatch.setenv("NEEDLE_DECODE_GRAPH", graph)
    model = small_model(cuda)
    data = np.random.default_rng(9115).normal(size=(3, 16, 64)).astype("float32")
    monkeypatch.setenv("NEEDLE_LINEAR_EPILOGUE", mode)
    fused = model_outputs(model, cuda, data, 12, 4, layout)
    monkeypatch.setenv("NEEDLE_LINEAR_EPILOGUE", "unfused")
    separate = model_outputs(model, cuda, data, 12, 4, layout)
    np.testing.assert_array_equal(fused, separate)
