"""Grouped Q/K/V decode GEMM (NEEDLE_CUDA_QKV): q, k, v projections in one skinny launch.

The three problems' pointers sit in a table indexed by grid z. grouped = one batched call's plan,
grouped-same = each problem's own plan; auto = grouped at one row, grouped-same at 2-8 rows.
CPU: switch, graph key, fallbacks. CUDA (skips without a GPU): bit-for-bit vs separate/batched
calls at every M <= 8 (offsets, strides, tails, odd widths), integer inputs exact twice in a row
(arrival counters reset), binding arg checks, model decode eager and replayed.
"""
import numpy as np
import pytest

import needle as ndl
from needle import nn
from needle.backend_ndarray import NDArray
from needle.nn import inference
from needle.nn.inference import grouped_projections, qkv_mode

MODES = {"skinny2": 0, "wide": 1, "wide-forced": 2}


def tensor(x, device):
    return ndl.Tensor(x, device=device, requires_grad=False)


def small_model(device, width=64, layers=2, length=16):
    np.random.seed(9120)
    model = nn.Transformer(width, 4 * width, layers, num_head=4, dim_head=16, batch_first=True,
                           sequence_len=length, device=device, attention_backend="flash",
                           attention_precision="float32")
    model.eval()
    return model


def model_outputs(model, device, data, prompt, steps, layout, check=None):
    """The cached prompt's outputs, then each decode step's, as one array."""
    state = model.create_cache(data.shape[0], layout=layout, precision="float32", page_size=4)
    try:
        with ndl.no_grad():
            pieces = [model.forward_cached(tensor(data[:, :prompt], device), state)[0].numpy()]
            pieces += [model.forward_cached(tensor(data[:, prompt + i:prompt + i + 1], device), state)[0].numpy()
                       for i in range(steps)]
        if check:
            check(state)
    finally:
        state.close()
    return np.concatenate(pieces, axis=1)


def test_qkv_mode_switch(monkeypatch):
    monkeypatch.delenv("NEEDLE_CUDA_QKV", raising=False)
    assert qkv_mode() == "auto"    # default
    for mode in ("auto", "separate", "grouped", "grouped-same"):
        monkeypatch.setenv("NEEDLE_CUDA_QKV", mode)
        assert qkv_mode() == mode
    monkeypatch.setenv("NEEDLE_CUDA_QKV", "group")
    with pytest.raises(ValueError, match=r"NEEDLE_CUDA_QKV must be auto \(default\), separate, grouped or grouped-same"):
        qkv_mode()


def test_decode_graph_keys_on_the_switch():
    """A step captured under one Q/K/V mode must not replay under another."""
    from needle.decode_graph import KEY_ENVIRONMENT
    assert "NEEDLE_CUDA_QKV" in KEY_ENVIRONMENT


@pytest.mark.parametrize("mode", ["auto", "separate", "grouped", "grouped-same"])
def test_cpu_falls_back_to_separate_layers(monkeypatch, mode):
    monkeypatch.setenv("NEEDLE_CUDA_QKV", mode)
    device = ndl.cpu()
    linears = [nn.Linear(16, 32, bias=False, device=device) for _ in range(3)]
    xs = [tensor(np.ones((2, 16), dtype="float32"), device) for _ in range(3)]
    with ndl.no_grad():
        assert grouped_projections(xs, linears) is None


def test_gradients_on_fall_back(monkeypatch):
    """Training keeps the separate layers (and their gradients), whatever the switch says."""
    monkeypatch.setenv("NEEDLE_CUDA_QKV", "grouped")
    device = ndl.cpu()
    linears = [nn.Linear(16, 32, bias=False, device=device) for _ in range(3)]
    xs = [tensor(np.ones((2, 16), dtype="float32"), device) for _ in range(3)]
    assert grouped_projections(xs, linears) is None


@pytest.mark.parametrize("mode", ["auto", "grouped", "grouped-same"])
def test_cpu_model_unchanged_and_projections_offered(monkeypatch, mode):
    """The attention layer offers the three normalized inputs to the grouped call and runs the
    separate layers when it declines: on the CPU the outputs are those of separate mode."""
    model = small_model(ndl.cpu(), width=32, layers=1, length=8)
    data = np.random.default_rng(9121).normal(size=(2, 8, 32)).astype("float32")
    monkeypatch.setenv("NEEDLE_CUDA_QKV", "separate")
    expected = model_outputs(model, ndl.cpu(), data, 5, 3, "contiguous")
    offered = []
    original = inference.grouped_projections
    monkeypatch.setattr(inference, "grouped_projections",
                        lambda xs, linears: offered.append(tuple(x.shape for x in xs)) or original(xs, linears))
    monkeypatch.setenv("NEEDLE_CUDA_QKV", mode)
    got = model_outputs(model, ndl.cpu(), data, 5, 3, "contiguous")
    np.testing.assert_array_equal(got, expected)
    assert offered[0] == ((10, 32),) * 3            # the prompt: 2 x 5 rows
    assert offered[1:] == [((2, 32),) * 3] * 3      # each decode step: 2 rows


@pytest.fixture
def cuda(device, monkeypatch):
    if device.name != "cuda":
        pytest.skip("native grouped Q/K/V GEMM")
    if not hasattr(device.mod, "matmul_grouped3"):
        pytest.fail("stale CUDA backend: rebuild for the grouped Q/K/V GEMM")
    monkeypatch.setenv("NEEDLE_CUDA_MATMUL", "wide")
    return device


@pytest.fixture
def pooled(cuda):
    """pin the caching runtime (replay is refused under the direct allocator that native
    validation uses for memcheck), restore the previous one after"""
    before = cuda.mod.runtime_modes()
    cuda.mod.set_runtime("caching", "async")
    yield cuda
    cuda.mod.set_runtime(*before)


def operands(device, rng, m, k, n, pad):
    """Three (m, k) A views and three (k, n) B views with one shape and one row stride each. pad
    adds a row offset and padded columns (offset views; the scalar B path); otherwise compact."""
    def view(rows, cols):
        if not pad:
            values = rng.normal(size=(rows, cols)).astype("float32")
            return NDArray(values, device=device)
        data = rng.normal(size=(rows + 2, cols + 3)).astype("float32")
        return NDArray(data, device=device)[1:1 + rows, 1:1 + cols]
    return [view(m, k) for _ in range(3)], [view(k, n) for _ in range(3)]


def grouped(device, a, b, same, large=1):
    """The three products through matmul_grouped3, as numpy arrays."""
    m, k = a[0].shape
    n = b[0].shape[1]
    outs = [NDArray.make((m, n), device=device) for _ in range(3)]
    device.matmul_grouped3(*(x._handle for x in a), *(x._handle for x in b), *(x._handle for x in outs),
                           [x._offset for x in a], [x._offset for x in b], m, k, n,
                           a[0].strides[0], b[0].strides[0], same, large)
    return [x.numpy() for x in outs]


def assert_bits(x, y, message=""):
    np.testing.assert_array_equal(np.asarray(x).view(np.uint32), np.asarray(y).view(np.uint32), err_msg=message)


# (K, N): one split, several splits, many splits, column tails, odd widths (scalar B path), the
# model's projections (2048 x 2048) and FF-like shapes. Modest sizes: these also run
# under memcheck.
SHAPES = [(1, 1), (17, 129), (64, 256), (513, 130), (2048, 2048), (4096, 1024), (1024, 4096), (4100, 36),
          (1000, 1027)]


@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("k,n", SHAPES)
@pytest.mark.parametrize("pad", [False, True])
@pytest.mark.parametrize("mode", ["wide", "skinny2"])
def test_cuda_grouped_same_equals_separate_calls(cuda, monkeypatch, m, k, n, pad, mode):
    monkeypatch.setenv("NEEDLE_CUDA_MATMUL", mode)
    rng = np.random.default_rng(9122 + m + k + n)
    a, b = operands(cuda, rng, m, k, n, pad)
    separate = [x.batched_matmul(y).numpy() for x, y in zip(a, b)]
    for got, want in zip(grouped(cuda, a, b, True, MODES[mode]), separate):
        assert_bits(got, want, f"m={m} k={k} n={n} pad={pad}")


@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("k,n", SHAPES)
def test_cuda_grouped_equals_one_batched_call(cuda, m, k, n):
    """grouped's plan is a batch of three's: the same bits as the batched call of the stacked
    problems (here, the grouped call's pointers are slices of the stacked buffers)."""
    rng = np.random.default_rng(9123 + m + k + n)
    av = rng.normal(size=(3, m, k)).astype("float32")
    bv = rng.normal(size=(3, k, n)).astype("float32")
    a3, b3 = NDArray(av, device=cuda), NDArray(bv, device=cuda)
    batched = a3.batched_matmul(b3).numpy()
    a = [NDArray.make((m, k), device=cuda, handle=a3._handle, offset=i * m * k) for i in range(3)]
    b = [NDArray.make((k, n), device=cuda, handle=b3._handle, offset=i * k * n) for i in range(3)]
    got = grouped(cuda, a, b, False)
    for i in range(3):
        assert_bits(got[i], batched[i], f"problem {i}")
    # Against float64, at the tolerance the skinny GEMM tests use.
    expected = av.astype("float64") @ bv.astype("float64")
    np.testing.assert_allclose(np.stack(got), expected, rtol=3e-4, atol=5e-5 * np.sqrt(k))


@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("k,n", [(2048, 2048), (4096, 1024), (1024, 4096), (513, 130), (4100, 36), (96, 1027)])
def test_cuda_grouped_integer_inputs_are_exact(cuda, m, k, n):
    """Small integers are exact in FP32 at any summation order: any split, row, column or problem
    the grouped launch missed, repeated or mixed up would show. Twice in a row, so the arrival
    counters must be back at zero."""
    rng = np.random.default_rng(9124 + m)
    ai = [rng.integers(-3, 4, size=(m, k)).astype("float32") for _ in range(3)]
    bi = [rng.integers(-3, 4, size=(k, n)).astype("float32") for _ in range(3)]
    a = [NDArray(x, device=cuda) for x in ai]
    b = [NDArray(x, device=cuda) for x in bi]
    for same in (False, True):
        for _ in range(2):
            for got, x, y in zip(grouped(cuda, a, b, same), ai, bi):
                np.testing.assert_array_equal(got, x.astype("int64") @ y.astype("int64"))


def test_cuda_binding_rejects_bad_arguments(cuda):
    rng = np.random.default_rng(9125)
    # k = n, so an A buffer has an output's size and the aliasing checks are what fail.
    a, b = operands(cuda, rng, 2, 32, 32, False)
    outs = [NDArray.make((2, 32), device=cuda) for _ in range(3)]
    handles = [*(x._handle for x in a), *(x._handle for x in b), *(x._handle for x in outs)]

    def call(*, handles=handles, ao=(0, 0, 0), bo=(0, 0, 0), m=2, k=32, n=32, al=32, bl=32, large=1):
        cuda.matmul_grouped3(*handles, list(ao), list(bo), m, k, n, al, bl, False, large)

    call()   # the valid call
    with pytest.raises(ValueError, match="three A and three B offsets"):
        call(ao=(0, 0))
    with pytest.raises(ValueError, match="1 <= m <= 8"):
        call(m=9)
    with pytest.raises(ValueError, match="1 <= m <= 8"):
        call(k=0)
    with pytest.raises(ValueError, match="unknown GEMM mode"):
        call(large=3)
    with pytest.raises(ValueError):
        call(ao=(0, 0, 1))         # A out of bounds
    with pytest.raises(ValueError):
        call(bl=33)                # B rows out of bounds
    aliased = list(handles)
    aliased[6] = a[0]._handle      # output 0 is input A 0
    with pytest.raises(ValueError, match="must not alias"):
        call(handles=aliased)
    aliased = list(handles)
    aliased[7] = outs[0]._handle   # outputs 0 and 1 are one buffer
    with pytest.raises(ValueError, match="must not alias"):
        call(handles=aliased)


@pytest.mark.parametrize("m", [1, 3, 8])
def test_cuda_grouped_projections_matches_linear_layers(cuda, monkeypatch, m):
    """The library call on Linear layers: grouped-same is the layers' own result bit for bit; rows
    beyond eight, a bias or mismatched shapes decline (None)."""
    rng = np.random.default_rng(9126 + m)
    linears = [nn.Linear(256, 192, bias=False, device=cuda) for _ in range(3)]
    xs = [tensor(rng.normal(size=(m, 256)).astype("float32"), cuda) for _ in range(3)]
    with ndl.no_grad():
        separate = [linear(x).numpy() for x, linear in zip(xs, linears)]
        monkeypatch.setenv("NEEDLE_CUDA_QKV", "grouped-same")
        for got, want in zip(grouped_projections(xs, linears), separate):
            assert_bits(got.numpy(), want)
        monkeypatch.setenv("NEEDLE_CUDA_QKV", "grouped")
        for got, want in zip(grouped_projections(xs, linears), separate):
            np.testing.assert_allclose(got.numpy(), want, rtol=3e-4, atol=5e-5 * 16)
        nine = [tensor(rng.normal(size=(9, 256)).astype("float32"), cuda) for _ in range(3)]
        assert grouped_projections(nine, linears) is None
        assert grouped_projections(xs[:2] + [nine[0]], linears) is None
        biased = linears[:2] + [nn.Linear(256, 192, bias=True, device=cuda)]
        assert grouped_projections(xs, biased) is None
        monkeypatch.setenv("NEEDLE_CUDA_MATMUL", "custom")
        assert grouped_projections(xs, linears) is None


@pytest.mark.parametrize("m", [1, 2, 8])
def test_cuda_auto_takes_grouped_at_one_row_and_same_plans_above(cuda, monkeypatch, m):
    """auto: batch-of-three plan at one row, each projection's own plan at 2-8 rows
    (bit for bit separate)"""
    rng = np.random.default_rng(9128 + m)
    linears = [nn.Linear(2048, 2048, bias=False, device=cuda) for _ in range(3)]
    xs = [tensor(rng.normal(size=(m, 2048)).astype("float32"), cuda) for _ in range(3)]
    got = {}
    with ndl.no_grad():
        for mode in ("auto", "grouped", "grouped-same", "separate"):
            monkeypatch.setenv("NEEDLE_CUDA_QKV", mode)
            out = grouped_projections(xs, linears)
            got[mode] = [x.numpy() for x in out] if out is not None else [l(x).numpy() for x, l in zip(xs, linears)]
    same_as = "grouped" if m == 1 else "separate"
    for x, y in zip(got["auto"], got[same_as]):
        assert_bits(x, y, f"m={m}: auto must equal {same_as}")
    for x, y in zip(got["grouped-same"], got["separate"]):
        assert_bits(x, y)


@pytest.mark.parametrize("graph", ["off", "replay"])
@pytest.mark.parametrize("layout", ["contiguous", "paged"])
@pytest.mark.parametrize("mode", ["grouped-same", "grouped", "auto"])
def test_cuda_model_matches_separate(cuda, monkeypatch, request, layout, graph, mode):
    """A 2-layer model's cached prompt (36 rows: separate launches) and four decode steps (3 rows:
    one grouped launch per layer), eager and replayed."""
    if graph == "replay":
        request.getfixturevalue("pooled")
    monkeypatch.setenv("NEEDLE_DECODE_GRAPH", graph)
    model = small_model(cuda)
    data = np.random.default_rng(9127).normal(size=(3, 16, 64)).astype("float32")
    monkeypatch.setenv("NEEDLE_CUDA_QKV", "separate")
    separate = model_outputs(model, cuda, data, 12, 4, layout)
    taken = []
    original = inference.grouped_projections
    monkeypatch.setattr(inference, "grouped_projections",
                        lambda xs, linears: (lambda out: taken.append(out is not None) or out)(original(xs, linears)))

    def check(state):
        assert state.decode_graph_error is None
        assert state.last_decode_path == ("graph" if graph == "replay" else "eager")

    monkeypatch.setenv("NEEDLE_CUDA_QKV", mode)
    got = model_outputs(model, cuda, data, 12, 4, layout, check)
    assert taken[:2] == [False, False]            # the prompt, in each of the two layers
    assert all(taken[2:]) and len(taken) >= 4     # the decode steps (replay captures one)
    if graph == "off":
        assert len(taken) == 2 + 2 * 4
    np.testing.assert_array_equal(got[:, :12], separate[:, :12])
    if mode in ("grouped-same", "auto"):     # auto at three rows: each projection's plan
        assert_bits(got, separate)
    else:
        np.testing.assert_allclose(got, separate, rtol=2e-4, atol=2e-4)
    monkeypatch.setenv("NEEDLE_CUDA_MATMUL", "custom")
    monkeypatch.setenv("NEEDLE_CUDA_QKV", "separate")
    with ndl.no_grad():
        expected = model(tensor(data, cuda))[0].numpy()
    np.testing.assert_allclose(got, expected, rtol=2e-4, atol=2e-4)
