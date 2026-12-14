"""CTA-per-row LayerNorm (NEEDLE_LAYER_NORM_KERNEL=row).

float32 NumPy emulation of the kernel (per-thread sums, warp shuffle tree, cross-warp tree) vs
fp64 and exactly on integer inputs; the launch plan mirror; CUDA checks (skip without a GPU) vs the
warp-per-row kernels, repeatability, shared Q/K/V path, model. Views/bounds live in
test_layernorm_inference.py.
"""
import numpy as np
import pytest

import needle as ndl
from needle import nn
from test_layernorm_inference import oracle

F32 = np.float32


def row_plan(dim):
    threads = min(1024, max(32, ((dim + 3) // 4 + 31) // 32 * 32))
    needed = -(-dim // threads)
    return threads, 1 if needed <= 1 else 2 if needed <= 2 else 4 if needed <= 4 else 8


def warp_tree(values):
    """__shfl_down_sync tree over the last axis (32 lanes); returns lane 0."""
    v = values.astype(F32).copy()
    for delta in (16, 8, 4, 2, 1):
        v[..., :delta] = v[..., :delta] + v[..., delta:2 * delta]
    return v[..., 0]


def block_sum(per_thread):
    rows, threads = per_thread.shape
    partial = warp_tree(per_thread.reshape(rows, threads // 32, 32))
    padded = np.zeros((rows, 32), F32)
    padded[:, :partial.shape[1]] = partial
    return warp_tree(padded)


def emulate_row(x, w, b, eps=1e-5, sums=None):
    rows, dim = x.shape
    threads, vpt = row_plan(dim)
    padded = np.zeros((rows, vpt * threads), F32)
    padded[:, :dim] = x
    v = padded.reshape(rows, vpt, threads)        # column threadIdx.x + i * threads -> [i, t]
    valid = (np.arange(vpt)[:, None] * threads + np.arange(threads)[None, :]) < dim
    total = np.zeros((rows, threads), F32)
    for i in range(vpt):
        total = total + v[:, i, :]
    summed = block_sum(total)
    if sums is not None:
        sums.append(summed)
    mean = summed / F32(dim)
    variance = np.zeros((rows, threads), F32)
    for i in range(vpt):
        centered = v[:, i, :] - mean[:, None]
        variance = np.where(valid[i], variance + centered * centered, variance)
    denominator = np.sqrt(block_sum(variance) / F32(dim) + F32(eps))
    normalized = (x.astype(F32) - mean[:, None]) / denominator[:, None]
    return normalized * w.astype(F32) + b.astype(F32)


DIMS = [1, 17, 64, 100, 1024, 2048, 2049, 4096, 8192]


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("rows", [1, 8])
def test_emulated_decomposition_matches_oracle(dim, rows):
    rng = np.random.default_rng(3100 + dim)
    x = rng.normal(size=(rows, dim)).astype(F32)
    w, b = rng.normal(size=dim).astype(F32), rng.normal(size=dim).astype(F32)
    np.testing.assert_allclose(emulate_row(x, w, b), oracle(x, w, b), rtol=5e-5, atol=5e-5)
    integers = rng.integers(-8, 9, size=(rows, dim)).astype(F32)
    sums = []
    emulate_row(integers, w, b, sums=sums)
    np.testing.assert_array_equal(sums[0], integers.sum(axis=1, dtype=np.float64))


def test_row_plan_arithmetic():
    assert {dim: row_plan(dim) for dim in [1, 17, 64, 100, 1024, 2048, 2049, 4096, 8192]} == {
        1: (32, 1), 17: (32, 1), 64: (32, 2), 100: (32, 4), 1024: (256, 4), 2048: (512, 4),
        2049: (544, 4), 4096: (1024, 4), 8192: (1024, 8)}
    for dim in range(1, 8193):
        threads, vpt = row_plan(dim)
        assert threads % 32 == 0 and 32 <= threads <= 1024 and vpt in (1, 2, 4, 8)
        assert threads * vpt >= dim and (vpt == 1 or threads * (vpt // 2) < dim)


# ----------------------------------------------------------------- CUDA checks

@pytest.fixture
def cuda(device, monkeypatch):
    if device.name != "cuda":
        pytest.skip("native row LayerNorm")
    if not hasattr(device, "layer_norm_inference_row"):
        pytest.fail("stale CUDA backend: rebuild for the row LayerNorm")
    monkeypatch.setenv("NEEDLE_LAYER_NORM_KERNEL", "row")
    return device


def test_cuda_row_plan_binding_matches_mirror(cuda):
    for dim in DIMS + [8191, 513, 33]:
        assert tuple(cuda.layer_norm_row_plan(dim)) == row_plan(dim)


def layer(device, w, b):
    module = nn.LayerNorm1d(w.shape[0], device=device)
    module.weight = nn.Parameter(ndl.Tensor(w, device=device))
    module.bias = nn.Parameter(ndl.Tensor(b, device=device))
    return module


@pytest.mark.parametrize("dim", [1, 17, 1024, 2048, 2049, 8192])
@pytest.mark.parametrize("rows", [1, 8, 33])
@pytest.mark.parametrize("pattern", ["random", "constant", "small_variance"])
def test_cuda_row_matches_emulation_oracle_and_warp(cuda, monkeypatch, dim, rows, pattern):
    rng = np.random.default_rng(3200 + dim + rows)
    x = rng.normal(size=(rows, dim)).astype(F32)
    if pattern == "constant":
        x.fill(3.25)
    if pattern == "small_variance":
        x *= F32(1e-4)
    w, b = rng.normal(size=dim).astype(F32), rng.normal(size=dim).astype(F32)
    module, source = layer(cuda, w, b), ndl.Tensor(x, device=cuda, requires_grad=False)
    monkeypatch.setenv("NEEDLE_LAYER_NORM", "shared")      # LayerNorm1d takes the fused path up to 8192
    with ndl.no_grad():
        got = module(source).numpy()
        again = module(source).numpy()
        monkeypatch.setenv("NEEDLE_LAYER_NORM_KERNEL", "warp")
        warp = module(source).numpy()
    np.testing.assert_array_equal(got, again)
    np.testing.assert_allclose(got, emulate_row(x, w, b), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(got, oracle(x, w, b), rtol=5e-5, atol=5e-5)
    np.testing.assert_allclose(got, warp, rtol=5e-5, atol=5e-5)


@pytest.mark.parametrize("dim", [17, 2048, 8192])
def test_cuda_shared_row_matches_warp_and_is_repeatable(cuda, monkeypatch, dim):
    from needle.nn.inference import shared_layer_norm_inference
    rng = np.random.default_rng(3300 + dim)
    x = ndl.Tensor(rng.normal(size=(8, dim)).astype(F32), device=cuda, requires_grad=False)
    layers = [layer(cuda, rng.normal(size=dim).astype(F32), rng.normal(size=dim).astype(F32)) for _ in range(3)]
    monkeypatch.setenv("NEEDLE_LAYER_NORM", "shared")
    with ndl.no_grad():
        first = [t.numpy() for t in shared_layer_norm_inference(x, layers)]
        second = [t.numpy() for t in shared_layer_norm_inference(x, layers)]
        single = [module(x).numpy() for module in layers]          # row-kernel LayerNorm1d
        monkeypatch.setenv("NEEDLE_LAYER_NORM_KERNEL", "warp")
        warp = [t.numpy() for t in shared_layer_norm_inference(x, layers)]
    for i in range(3):
        np.testing.assert_array_equal(first[i], second[i])
        np.testing.assert_array_equal(first[i], single[i])           # same statistics, same order
        np.testing.assert_allclose(first[i], warp[i], rtol=5e-5, atol=5e-5)


def test_cuda_row_dispatch_and_bad_switch(cuda, monkeypatch):
    module = layer(cuda, np.ones(17, F32), np.zeros(17, F32))
    x = ndl.Tensor(np.ones((3, 17), F32), device=cuda, requires_grad=False)
    monkeypatch.setenv("NEEDLE_LAYER_NORM", "fused")
    calls = []
    original = cuda.mod.layer_norm_inference_row
    monkeypatch.setattr(cuda.mod, "layer_norm_inference_row", lambda *args: calls.append(1) or original(*args))
    with ndl.no_grad():
        module(x)
        assert calls == [1]
        monkeypatch.setenv("NEEDLE_LAYER_NORM_KERNEL", "invalid")
        with pytest.raises(ValueError, match="NEEDLE_LAYER_NORM_KERNEL"):
            module(x)


@pytest.mark.parametrize("layout", ["contiguous", "paged"])
def test_cuda_model_decode_matches_warp_kernels(cuda, monkeypatch, layout):
    """A 2-layer model under the shared LayerNorm path, warp-per-row vs CTA-per-row kernels."""
    np.random.seed(3401)
    batch, width, prompt, steps = 3, 64, 12, 4
    model = nn.Transformer(width, 4 * width, 2, num_head=4, dim_head=16, batch_first=True,
                           sequence_len=prompt + steps, device=cuda, attention_backend="flash",
                           attention_precision="float32")
    model.eval()
    data = np.random.default_rng(3402).normal(size=(batch, prompt + steps, width)).astype(F32)
    tensor = lambda x: ndl.Tensor(x, device=cuda, requires_grad=False)
    outputs = {}
    monkeypatch.setenv("NEEDLE_LAYER_NORM", "shared")
    with ndl.no_grad():
        for kernel in ["warp", "row"]:
            monkeypatch.setenv("NEEDLE_LAYER_NORM_KERNEL", kernel)
            state = model.create_cache(batch, layout=layout, precision="float32", page_size=4)
            try:
                pieces = [model.forward_cached(tensor(data[:, :prompt]), state)[0].numpy()]
                pieces += [model.forward_cached(tensor(data[:, prompt + i:prompt + i + 1]), state)[0].numpy()
                           for i in range(steps)]
            finally:
                state.close()
            outputs[kernel] = np.concatenate(pieces, axis=1)
        monkeypatch.setenv("NEEDLE_LAYER_NORM", "baseline")
        expected = model(tensor(data))[0].numpy()
    np.testing.assert_allclose(outputs["row"], outputs["warp"], rtol=2e-4, atol=2e-4)
    for kernel in outputs:
        np.testing.assert_allclose(outputs[kernel], expected, rtol=2e-4, atol=2e-4)
