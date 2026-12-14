"""Skinny decode GEMM: target CTAs per SM for the split plan (opt-in NEEDLE_CUDA_SKINNY_CTAS, 2-6).

Only the host plan changes (kernels and split/reduce order don't), so a value other than 2
changes rounding, not the contract. The one-row skinny2 plan is unaffected.
CPU: plan mirror at every value, the switch, the decode-graph key. CUDA (skips without a GPU):
fp64 match at 2-8 rows, integer inputs exact, one row bit for bit unchanged, grouped Q/K/V
follows the value, bad values raise, model prompt unchanged and replay recaptures on change.
"""
import numpy as np
import pytest

import needle as ndl
from needle import nn
from needle.backend_ndarray import NDArray
from needle.backend_ndarray.gemm import SKINNY_CTAS, skinny_ctas
from needle.nn.inference import grouped_projections

COLUMNS, MIN_CHUNK, MAX_CHUNK = 128, 16, 512
MIN_CHUNK2, CTAS_PER_SM2 = 32, 4   # skinny2's plan, untouched by the CTA target


def ceil_div(a, b):
    return -(-a // b)


def skinny_plan(batch, k, n, multiprocessors, per_sm=2, minimum=MIN_CHUNK):
    """mirror of SkinnyPlanFor (per_sm from NEEDLE_CUDA_SKINNY_CTAS) in src/matmul_skinny.cuh"""
    groups = ceil_div(n, COLUMNS) * batch
    target = per_sm * max(multiprocessors, 1)
    want = 1 if groups >= target else ceil_div(target, groups)
    chunk = ceil_div(ceil_div(k, want), minimum) * minimum
    chunk = min(max(chunk, minimum), MAX_CHUNK)
    return chunk, ceil_div(k, chunk)


def skinny2_plan(batch, k, n, multiprocessors):
    return skinny_plan(batch, k, n, multiprocessors, CTAS_PER_SM2, MIN_CHUNK2)


MODEL_SHAPES = [(1024, 1024), (1024, 4096), (4096, 1024), (2048, 2048), (2048, 8192), (8192, 2048)]


def test_plan_arithmetic_at_every_value():
    for per_sm in range(2, 7):
        for batch in [1, 3, 8, 64, 70000]:
            for k in [1, 15, 16, 17, 511, 512, 513, 1024, 4096, 8192, 100000]:
                for n in [1, 5, 128, 129, 1024, 4096, 8192]:
                    for sms in [1, 46, 148]:
                        chunk, splits = skinny_plan(batch, k, n, sms, per_sm)
                        assert chunk % MIN_CHUNK == 0 and MIN_CHUNK <= chunk <= MAX_CHUNK
                        assert (splits - 1) * chunk < k <= splits * chunk   # every chunk non-empty
                        groups = ceil_div(n, COLUMNS) * batch
                        if groups >= per_sm * sms:
                            assert splits == ceil_div(k, MAX_CHUNK)   # enough CTAs: only the chunk bound
                        # A higher target never gives fewer splits.
                        if per_sm > 2:
                            assert splits >= skinny_plan(batch, k, n, sms, per_sm - 1)[1]


def test_model_shapes_plans_on_the_b200():
    """The tuning models' decode GEMMs on 148 SMs (the row count is not part of the plan)."""
    plans = {per_sm: {s: skinny_plan(1, *s, 148, per_sm) for s in MODEL_SHAPES} for per_sm in (2, 4, 6)}
    assert plans[2] == {(1024, 1024): (32, 32), (1024, 4096): (112, 10), (4096, 1024): (112, 37),
                        (2048, 2048): (112, 19), (2048, 8192): (416, 5), (8192, 2048): (432, 19)}
    assert plans[4] == {(1024, 1024): (16, 64), (1024, 4096): (64, 16), (4096, 1024): (64, 64),
                        (2048, 2048): (64, 32), (2048, 8192): (208, 10), (8192, 2048): (224, 37)}
    assert plans[6] == {(1024, 1024): (16, 64), (1024, 4096): (48, 22), (4096, 1024): (48, 86),
                        (2048, 2048): (48, 43), (2048, 8192): (160, 13), (8192, 2048): (160, 52)}
    ctas = {per_sm: {(k, n): ceil_div(n, COLUMNS) * splits for (k, n), (_, splits) in table.items()}
            for per_sm, table in plans.items()}
    for (k, n) in MODEL_SHAPES:
        assert ctas[2][k, n] < ctas[4][k, n] <= ctas[6][k, n] or (k, n) == (1024, 1024)
        for per_sm in (2, 4, 6):
            chunk = plans[per_sm][k, n][0]
            if chunk > MIN_CHUNK:   # 1024 x 1024 at 4 and 6 is bounded by the 16-row minimum chunk
                # Rounding the chunk up to 16 rows can leave the grid at about 77% of the target
                # (4096 x 1024 at 6: 688 CTAs for 888).
                assert ctas[per_sm][k, n] >= 0.75 * per_sm * 148, (per_sm, k, n)
    assert ctas[4][1024, 1024] == ctas[6][1024, 1024] == 2 * ctas[2][1024, 1024]
    # grouped Q/K/V's batch-of-three plan for the 2048 x 2048 projections (grouped-same uses the
    # single problem's plan above).
    assert [skinny_plan(3, 2048, 2048, 148, p) for p in (2, 4, 6)] == [(304, 7), (160, 13), (112, 19)]


def test_switch_values(monkeypatch):
    monkeypatch.delenv("NEEDLE_CUDA_SKINNY_CTAS", raising=False)
    assert skinny_ctas() == 2
    monkeypatch.setenv("NEEDLE_CUDA_SKINNY_CTAS", "")
    assert skinny_ctas() == 2
    assert SKINNY_CTAS == ("2", "3", "4", "5", "6")
    for value in SKINNY_CTAS:
        monkeypatch.setenv("NEEDLE_CUDA_SKINNY_CTAS", value)
        assert skinny_ctas() == int(value)
    for value in ["1", "7", "0", "22", "4 ", "abc", "-2"]:
        monkeypatch.setenv("NEEDLE_CUDA_SKINNY_CTAS", value)
        with pytest.raises(ValueError, match="NEEDLE_CUDA_SKINNY_CTAS must be 2"):
            skinny_ctas()


def test_decode_graph_keys_on_the_switch():
    """A step captured under one plan target must not replay under another."""
    from needle.decode_graph import KEY_ENVIRONMENT
    assert "NEEDLE_CUDA_SKINNY_CTAS" in KEY_ENVIRONMENT



def test_tests_of_the_plan_binding_control_the_switch():
    """every test that calls matmul_skinny_plan must set or clear the switch itself, or it fails when
    the suite runs with NEEDLE_CUDA_SKINNY_CTAS set"""
    import ast
    from pathlib import Path
    checked = []
    for path in sorted(Path(__file__).parent.glob("test_*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                body = ast.get_source_segment(path.read_text(), node)
                if "matmul_skinny_plan(" in body:
                    checked.append(f"{path.name}::{node.name}")
                    assert "NEEDLE_CUDA_SKINNY_CTAS" in body, f"{path.name}::{node.name} depends on the switch"
    assert "test_decode_gemm.py::test_cuda_plan_binding_matches_mirror" in checked

# ----------------------------------------------------------------- CUDA checks

@pytest.fixture
def cuda(device, monkeypatch):
    if device.name != "cuda":
        pytest.skip("native plan target")
    if not hasattr(device.mod, "matmul_skinny_plan"):
        pytest.fail("stale CUDA backend: rebuild for the skinny decode GEMM")
    monkeypatch.setenv("NEEDLE_CUDA_MATMUL", "wide")
    monkeypatch.delenv("NEEDLE_CUDA_SKINNY_CTAS", raising=False)
    return device


@pytest.fixture
def pooled(cuda):
    """pin the caching runtime (replay is refused under the direct allocator that native
    validation uses for memcheck), restore the previous one after"""
    before = cuda.mod.runtime_modes()
    cuda.mod.set_runtime("caching", "async")
    yield cuda
    cuda.mod.set_runtime(*before)


def assert_bits(x, y, message=""):
    np.testing.assert_array_equal(np.asarray(x).view(np.uint32), np.asarray(y).view(np.uint32), err_msg=message)


def test_cuda_plan_binding_follows_the_switch(cuda, monkeypatch):
    cases = [(1, 1024, 1024, 148), (8, 1, 5, 1), (3, 8192, 129, 46), (70000, 100000, 1, 148),
             (1, 4096, 1024, 132), (2, 513, 130, 148), (1, 2048, 2048, 148), (3, 2048, 2048, 148)]
    for batch, k, n, sms in cases:   # unset: the parent
        assert tuple(cuda.matmul_skinny_plan(batch, k, n, sms)) == skinny_plan(batch, k, n, sms)
    for value in SKINNY_CTAS:
        monkeypatch.setenv("NEEDLE_CUDA_SKINNY_CTAS", value)
        for batch, k, n, sms in cases:
            assert tuple(cuda.matmul_skinny_plan(batch, k, n, sms)) == skinny_plan(batch, k, n, sms, int(value))
            assert tuple(cuda.matmul_skinny2_plan(batch, k, n, sms)) == skinny2_plan(batch, k, n, sms)


def view(device, rng, rows, cols, pad):
    """A (rows, cols) operand: compact, or an offset view into a padded buffer (the scalar B path)."""
    if not pad:
        values = rng.normal(size=(rows, cols)).astype("float32")
        return NDArray(values, device=device), values
    data = rng.normal(size=(rows + 2, cols + 3)).astype("float32")
    return NDArray(data, device=device)[1:1 + rows, 1:1 + cols], data[1:1 + rows, 1:1 + cols]


# (K, N): the model's projections and FF shapes, a column tail, an odd width, few splits.
SHAPES = [(2048, 2048), (1024, 4096), (4096, 1024), (513, 130), (4100, 36), (96, 1027)]


@pytest.mark.parametrize("ctas", ["2", "4", "6"])
@pytest.mark.parametrize("m", [2, 3, 5, 8])
@pytest.mark.parametrize("k,n", SHAPES)
@pytest.mark.parametrize("pad", [False, True])
def test_cuda_e3_matches_float64_and_repeats(cuda, monkeypatch, ctas, m, k, n, pad):
    monkeypatch.setenv("NEEDLE_CUDA_SKINNY_CTAS", ctas)
    rng = np.random.default_rng(1330 + m + k + n)
    a, av = view(cuda, rng, m, k, pad)
    b, bv = view(cuda, rng, k, n, pad)
    first, second = a.batched_matmul(b).numpy(), a.batched_matmul(b).numpy()
    expected = av.astype("float64") @ bv.astype("float64")
    np.testing.assert_allclose(first, expected, rtol=3e-4, atol=5e-5 * np.sqrt(k))
    assert_bits(first, second, "the reduction order is fixed for a given plan")


@pytest.mark.parametrize("ctas", ["2", "4", "6"])
@pytest.mark.parametrize("m", [2, 4, 8])
@pytest.mark.parametrize("k,n", SHAPES)
def test_cuda_e3_integer_inputs_are_exact(cuda, monkeypatch, ctas, m, k, n):
    """Small integers are exact in FP32 at any summation order: any K row or split the plan missed
    or repeated would show. Batched, with a broadcast weight, as a shared projection would be."""
    monkeypatch.setenv("NEEDLE_CUDA_SKINNY_CTAS", ctas)
    rng = np.random.default_rng(1331 + m)
    ai = rng.integers(-3, 4, size=(3, m, k)).astype("float32")
    bi = rng.integers(-3, 4, size=(1, k, n)).astype("float32")
    a = NDArray(ai, device=cuda)
    b = NDArray(bi, device=cuda).broadcast_to((3, k, n))
    for _ in range(2):
        np.testing.assert_array_equal(a.batched_matmul(b).numpy(), ai.astype("int64") @ bi.astype("int64"))


@pytest.mark.parametrize("k,n", [(2048, 2048), (2048, 8192), (8192, 2048)])
def test_cuda_one_row_is_unchanged(cuda, monkeypatch, k, n):
    """control: the one-row skinny2 plan and one-row grouped Q/K/V ignore the value"""
    rng = np.random.default_rng(1332)
    a = NDArray(rng.normal(size=(1, k)).astype("float32"), device=cuda)
    b = NDArray(rng.normal(size=(k, n)).astype("float32"), device=cuda)
    linears = [nn.Linear(k, n, bias=False, device=cuda) for _ in range(3)]
    xs = [ndl.Tensor(rng.normal(size=(1, k)).astype("float32"), device=cuda, requires_grad=False)
          for _ in range(3)]
    got = {}
    monkeypatch.setenv("NEEDLE_CUDA_QKV", "grouped")
    with ndl.no_grad():
        for ctas in ["2", "4", "6"]:
            monkeypatch.setenv("NEEDLE_CUDA_SKINNY_CTAS", ctas)
            out = grouped_projections(xs, linears)
            assert out is not None
            got[ctas] = [a.batched_matmul(b).numpy(), *(x.numpy() for x in out)]
    for ctas in ["4", "6"]:
        for x, y in zip(got[ctas], got["2"]):
            assert_bits(x, y, f"one row at {ctas}")


def grouped(device, a, b, same, large=1):
    """The three products through matmul_grouped3, as numpy arrays."""
    m, k = a[0].shape
    n = b[0].shape[1]
    outs = [NDArray.make((m, n), device=device) for _ in range(3)]
    device.matmul_grouped3(*(x._handle for x in a), *(x._handle for x in b), *(x._handle for x in outs),
                           [x._offset for x in a], [x._offset for x in b], m, k, n,
                           a[0].strides[0], b[0].strides[0], same, large)
    return [x.numpy() for x in outs]


@pytest.mark.parametrize("ctas", ["4", "6"])
@pytest.mark.parametrize("m", [2, 8])
@pytest.mark.parametrize("k,n", [(2048, 2048), (513, 130), (96, 1027)])
def test_cuda_grouped_qkv_follows_the_value(cuda, monkeypatch, ctas, m, k, n):
    """Under the same value, grouped-same is bit for bit the separate calls and grouped is bit for
    bit one batched call of the three (its contracts at each plan target)."""
    monkeypatch.setenv("NEEDLE_CUDA_SKINNY_CTAS", ctas)
    rng = np.random.default_rng(1333 + m + k)
    av = rng.normal(size=(3, m, k)).astype("float32")
    bv = rng.normal(size=(3, k, n)).astype("float32")
    a3, b3 = NDArray(av, device=cuda), NDArray(bv, device=cuda)
    a = [NDArray.make((m, k), device=cuda, handle=a3._handle, offset=i * m * k) for i in range(3)]
    b = [NDArray.make((k, n), device=cuda, handle=b3._handle, offset=i * k * n) for i in range(3)]
    separate = [x.batched_matmul(y).numpy() for x, y in zip(a, b)]
    for got, want in zip(grouped(cuda, a, b, True), separate):
        assert_bits(got, want, "grouped-same")
    batched = a3.batched_matmul(b3).numpy()
    for i, got in enumerate(grouped(cuda, a, b, False)):
        assert_bits(got, batched[i], f"grouped, problem {i}")


@pytest.mark.parametrize("value", ["7", "1", "abc"])
def test_cuda_invalid_value_raises(cuda, monkeypatch, value):
    rng = np.random.default_rng(1334)
    monkeypatch.setenv("NEEDLE_CUDA_SKINNY_CTAS", value)
    with pytest.raises(ValueError, match="NEEDLE_CUDA_SKINNY_CTAS must be 2"):
        cuda.matmul_skinny_plan(1, 2048, 2048, 148)
    a = NDArray(rng.normal(size=(4, 64)).astype("float32"), device=cuda)
    b = NDArray(rng.normal(size=(64, 32)).astype("float32"), device=cuda)
    with pytest.raises(ValueError, match="NEEDLE_CUDA_SKINNY_CTAS must be 2"):
        a.batched_matmul(b)
    for m in (1, 8):   # the native grouped call checks it at one row too, where skinny2 plans
        xs = [NDArray(rng.normal(size=(m, 64)).astype("float32"), device=cuda) for _ in range(3)]
        ws = [NDArray(rng.normal(size=(64, 32)).astype("float32"), device=cuda) for _ in range(3)]
        with pytest.raises(ValueError, match="NEEDLE_CUDA_SKINNY_CTAS must be 2"):
            grouped(cuda, xs, ws, True)


@pytest.mark.parametrize("graph", ["off", "replay"])
@pytest.mark.parametrize("ctas", ["4", "6"])
def test_cuda_model_matches_the_parent(cuda, monkeypatch, request, graph, ctas):
    """A 2-layer width-1024 model (where the plans at 2, 4 and 6 differ): 8 rows, a 12-token prompt
    (96 rows: no skinny, bit for bit unchanged) and three decode steps (skinny at 8 rows) vs
    the parent; then a step at another value in the same cache recaptures."""
    if graph == "replay":
        request.getfixturevalue("pooled")
    monkeypatch.setenv("NEEDLE_DECODE_GRAPH", graph)
    np.random.seed(1335)
    width, prompt, steps = 1024, 12, 3
    model = nn.Transformer(width, 4 * width, 2, num_head=16, dim_head=64, batch_first=True,
                           sequence_len=prompt + steps + 1, device=cuda, attention_backend="flash",
                           attention_precision="float32")
    model.eval()
    data = np.random.default_rng(1336).normal(size=(8, prompt + steps + 1, width)).astype("float32")
    tensor = lambda x: ndl.Tensor(x, device=cuda, requires_grad=False)
    outputs, states = {}, {}
    with ndl.no_grad():
        for value in ["2", ctas]:
            monkeypatch.setenv("NEEDLE_CUDA_SKINNY_CTAS", value)
            state = model.create_cache(8, layout="contiguous", precision="float32")
            pieces = [model.forward_cached(tensor(data[:, :prompt]), state)[0].numpy()]
            pieces += [model.forward_cached(tensor(data[:, prompt + i:prompt + i + 1]), state)[0].numpy()
                       for i in range(steps)]
            assert state.decode_graph_error is None
            assert state.last_decode_path == ("graph" if graph == "replay" else "eager")
            outputs[value], states[value] = np.concatenate(pieces, axis=1), state
        try:
            assert_bits(outputs[ctas][:, :prompt], outputs["2"][:, :prompt], "the prompt")
            np.testing.assert_allclose(outputs[ctas], outputs["2"], rtol=2e-4, atol=2e-4)
            # One more step in the candidate's cache, back at the parent's value: a new key.
            state = states[ctas]
            captured = len(state.decode_graphs)
            monkeypatch.setenv("NEEDLE_CUDA_SKINNY_CTAS", "2")
            model.forward_cached(tensor(data[:, prompt + steps:]), state)
            if graph == "replay":
                assert len(state.decode_graphs) == captured + 1
        finally:
            for state in states.values():
                state.close()
