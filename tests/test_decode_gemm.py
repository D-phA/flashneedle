"""Skinny decode GEMM (NEEDLE_CUDA_MATMUL=skinny and skinny2).

NumPy emulation of the split plan, per-warp K interleave, warp merge and reduction order, checked
vs fp64 and exactly with integer inputs (a missed/repeated K row or split would show). Then the
plan arithmetic, and CUDA checks (skip without a GPU): views, tails, transposes, M = 1..8,
batch/broadcast strides, bitwise repeatability, fallbacks, model outputs.
"""
import os

import numpy as np
import pytest

import needle as ndl
from needle import nn
from needle.backend_ndarray import NDArray

COLUMNS, WARPS, MIN_CHUNK, MAX_CHUNK = 128, 4, 16, 512
MIN_CHUNK2, CTAS_PER_SM2 = 32, 4   # skinny2: 4 warps x 8 loads per pass, 4 CTAs per SM


def ceil_div(a, b):
    return -(-a // b)


def skinny_plan(batch, k, n, multiprocessors, revision=False):
    """mirror of SkinnyPlanFor / Skinny2PlanFor in src/matmul_skinny.cuh"""
    minimum, per_sm = (MIN_CHUNK2, CTAS_PER_SM2) if revision else (MIN_CHUNK, 2)
    groups = ceil_div(n, COLUMNS) * batch
    target = per_sm * max(multiprocessors, 1)
    want = 1 if groups >= target else ceil_div(target, groups)
    chunk = ceil_div(ceil_div(k, want), minimum) * minimum
    chunk = min(max(chunk, minimum), MAX_CHUNK)
    return chunk, ceil_div(k, chunk)


def emulate_skinny(a, b, multiprocessors, dtype=np.float32, revision=False):
    """One batch item: a is (m, k), b is (k, n). Returns the output and the plan."""
    m, k = a.shape
    n = b.shape[1]
    chunk, splits = skinny_plan(1, k, n, multiprocessors, revision)
    a, b = a.astype(dtype), b.astype(dtype)
    partial = []
    for s in range(splits):
        k0 = s * chunk
        rows = min(chunk, k - k0)
        assert rows >= 1
        warp = []
        for w in range(WARPS):
            acc = np.zeros((m, n), dtype)
            # The kernel's unrolled loop visits w, w+4, w+8, ... in ascending order.
            for q in range(w, rows, WARPS):
                acc = acc + np.outer(a[:, k0 + q], b[k0 + q]).astype(dtype)
            warp.append(acc)
        partial.append((warp[0] + warp[1]) + (warp[2] + warp[3]))
    if revision and splits > 1:
        # The last CTA of a strip: warp w sums splits w, w+4, ... in ascending order from zero.
        lanes = []
        for w in range(WARPS):
            acc = np.zeros((m, n), dtype)
            for s in range(w, splits, WARPS):
                acc = acc + partial[s]
            lanes.append(acc)
        return (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]), (chunk, splits)
    out = partial[0]
    for p in partial[1:]:
        out = out + p
    return out, (chunk, splits)


SHAPES = [(1, 1, 1), (1, 15, 3), (3, 17, 129), (8, 64, 128), (8, 513, 130),
          (5, 1024, 257), (1, 4100, 33), (2, 8192, 5)]


@pytest.mark.parametrize("m,k,n", SHAPES)
@pytest.mark.parametrize("multiprocessors", [1, 148])
@pytest.mark.parametrize("revision", [False, True])
def test_emulated_decomposition_matches_oracle(m, k, n, multiprocessors, revision):
    rng = np.random.default_rng(1207)
    a = rng.normal(size=(m, k)).astype("float32")
    b = rng.normal(size=(k, n)).astype("float32")
    out, _ = emulate_skinny(a, b, multiprocessors, revision=revision)
    np.testing.assert_allclose(out, a.astype("float64") @ b.astype("float64"), rtol=3e-4, atol=5e-5 * np.sqrt(k))
    # Small integers are exact in FP32 here, so coverage errors cannot hide in rounding.
    ai = rng.integers(-3, 4, size=(m, k)).astype("float32")
    bi = rng.integers(-3, 4, size=(k, n)).astype("float32")
    exact, _ = emulate_skinny(ai, bi, multiprocessors, revision=revision)
    np.testing.assert_array_equal(exact, ai.astype("int64") @ bi.astype("int64"))


def test_split_plan_arithmetic():
    for batch in [1, 2, 8, 64, 70000]:
        for k in [1, 15, 16, 17, 511, 512, 513, 1024, 4096, 8192, 100000]:
            for n in [1, 5, 128, 129, 1024, 4096, 8192]:
                for sms in [1, 46, 148]:
                    chunk, splits = skinny_plan(batch, k, n, sms)
                    assert chunk % MIN_CHUNK == 0 and MIN_CHUNK <= chunk <= MAX_CHUNK
                    assert (splits - 1) * chunk < k <= splits * chunk  # every chunk non-empty
                    groups = ceil_div(n, COLUMNS) * batch
                    if groups >= 2 * sms:
                        assert splits == ceil_div(k, MAX_CHUNK)  # enough CTAs: split only for the chunk bound
    # The tuning models' decode GEMMs on a 148-SM B200 (M is not part of the plan).
    plans = {(k, n): skinny_plan(1, k, n, 148) for k, n in
             [(1024, 1024), (1024, 4096), (4096, 1024), (2048, 2048), (2048, 8192), (8192, 2048)]}
    assert plans == {(1024, 1024): (32, 32), (1024, 4096): (112, 10), (4096, 1024): (112, 37),
                     (2048, 2048): (112, 19), (2048, 8192): (416, 5), (8192, 2048): (432, 19)}
    for (k, n), (chunk, splits) in plans.items():
        assert ceil_div(n, COLUMNS) * splits >= 148  # at least one CTA per SM


def test_split_plan_arithmetic_revision():
    for batch in [1, 2, 8, 64, 70000]:
        for k in [1, 31, 32, 33, 511, 512, 513, 1024, 4096, 8192, 100000]:
            for n in [1, 5, 128, 129, 1024, 4096, 8192]:
                for sms in [1, 46, 148]:
                    chunk, splits = skinny_plan(batch, k, n, sms, revision=True)
                    assert chunk % MIN_CHUNK2 == 0 and MIN_CHUNK2 <= chunk <= MAX_CHUNK
                    assert (splits - 1) * chunk < k <= splits * chunk
    # tuning models' decode GEMMs on a 148-SM B200; skinny2 aims at 4 CTAs per SM
    plans = {(k, n): skinny_plan(1, k, n, 148, revision=True) for k, n in
             [(1024, 1024), (1024, 4096), (4096, 1024), (2048, 2048), (2048, 8192), (8192, 2048)]}
    assert plans == {(1024, 1024): (32, 32), (1024, 4096): (64, 16), (4096, 1024): (64, 64),
                     (2048, 2048): (64, 32), (2048, 8192): (224, 10), (8192, 2048): (224, 37)}
    for (k, n), (chunk, splits) in plans.items():
        # At least one CTA per SM; 1024 x 1024 is bounded by the 32-row minimum chunk (256 CTAs).
        assert ceil_div(n, COLUMNS) * splits >= 148


# ----------------------------------------------------------------- CUDA checks

@pytest.fixture(params=["skinny", "skinny2"])
def cuda(device, monkeypatch, request):
    """cuda device with NEEDLE_CUDA_MATMUL=skinny or skinny2 (stream reruns these checks
    from test_decode_gemm_stream.py)"""
    if device.name != "cuda":
        pytest.skip("native skinny decode GEMM")
    if not hasattr(device, "matmul_" + request.param):
        pytest.fail(f"stale CUDA backend: rebuild for the {request.param} decode GEMM")
    monkeypatch.setenv("NEEDLE_CUDA_MATMUL", request.param)
    return device


def test_cuda_plan_binding_matches_mirror(cuda, monkeypatch):
    # The mirror is the default plan (two CTAs per SM); other targets are
    # checked in tests/test_skinny_ctas.py.
    monkeypatch.delenv("NEEDLE_CUDA_SKINNY_CTAS", raising=False)
    for batch, k, n, sms in [(1, 1024, 1024, 148), (8, 1, 5, 1), (3, 8192, 129, 46),
                             (70000, 100000, 1, 148), (1, 4096, 1024, 132), (2, 513, 130, 148)]:
        assert tuple(cuda.matmul_skinny_plan(batch, k, n, sms)) == skinny_plan(batch, k, n, sms)
        assert tuple(cuda.matmul_skinny2_plan(batch, k, n, sms)) == skinny_plan(batch, k, n, sms, revision=True)


def view(device, rng, rows, cols, batch=1, pad=(1, 3)):
    """A strided, offset view into a padded buffer, and its NumPy values."""
    data = rng.normal(size=(batch, rows + 2 * pad[0], cols + pad[1])).astype("float32")
    sliced = (slice(None), slice(pad[0], pad[0] + rows), slice(1, 1 + cols))
    return NDArray(data, device=device)[sliced], data[sliced]


@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("k,n", [(1, 1), (17, 129), (64, 256), (513, 130), (1024, 1024), (4100, 36)])
@pytest.mark.parametrize("at", [False, True])
def test_cuda_skinny_views_tails_and_transposed_a(cuda, m, k, n, at):
    rng = np.random.default_rng(1208)
    if at:
        a, av = view(cuda, rng, k, m)
        a, av = a.permute((0, 2, 1)), av.swapaxes(-1, -2)
    else:
        a, av = view(cuda, rng, m, k)
    b, bv = view(cuda, rng, k, n)  # offset 1 column: the scalar (unaligned) B path
    expected = av.astype("float64") @ bv.astype("float64")
    np.testing.assert_allclose(a.batched_matmul(b).numpy(), expected, rtol=3e-4, atol=5e-5 * np.sqrt(k))


@pytest.mark.parametrize("m,k,n", [(1, 1024, 1024), (8, 1024, 4096), (8, 4096, 1024), (4, 300, 260)])
def test_cuda_skinny_vector_path_batches_and_determinism(cuda, m, k, n):
    rng = np.random.default_rng(1209)
    # Compact operands: 16-byte aligned rows and n % 4 == 0 select the float4 path.
    av = rng.normal(size=(3, m, k)).astype("float32")
    bv = rng.normal(size=(3, k, n)).astype("float32")
    a, b = NDArray(av, device=cuda), NDArray(bv, device=cuda)
    expected = av.astype("float64") @ bv.astype("float64")
    first, second = a.batched_matmul(b).numpy(), a.batched_matmul(b).numpy()
    np.testing.assert_allclose(first, expected, rtol=3e-4, atol=5e-5 * np.sqrt(k))
    # fixed reduction order; skinny2's arrival counters must be back at zero for the
    # second launch, or no CTA sees itself as last and the output goes stale
    np.testing.assert_array_equal(first, second)
    # Broadcast weight (batch stride 0), as a shared projection over a batch would be.
    shared = NDArray(bv[:1], device=cuda).broadcast_to((3, k, n))
    np.testing.assert_allclose(a.batched_matmul(shared).numpy(),
                               av.astype("float64") @ bv[:1].astype("float64"),
                               rtol=3e-4, atol=5e-5 * np.sqrt(k))


@pytest.mark.parametrize("m", [2, 3, 4, 8])
def test_cuda_skinny2_takes_e3_above_one_row(cuda, monkeypatch, m):
    """skinny2 takes the single-launch path only at M = 1; rows 2-8 match skinny bit for bit"""
    monkeypatch.setenv("NEEDLE_CUDA_MATMUL", "skinny2")   # the fixture's mode does not apply
    rng = np.random.default_rng(1213)
    k, n = 2048, 2048
    a = NDArray(rng.normal(size=(m, k)).astype("float32"), device=cuda)
    b = NDArray(rng.normal(size=(k, n)).astype("float32"), device=cuda)
    got = a.batched_matmul(b).numpy()
    monkeypatch.setenv("NEEDLE_CUDA_MATMUL", "skinny")
    np.testing.assert_array_equal(got, a.batched_matmul(b).numpy())


@pytest.mark.parametrize("m,bt", [(9, False), (16, False), (1, True), (8, True)])
def test_cuda_skinny_falls_back_to_pipeline(cuda, monkeypatch, m, bt):
    rng = np.random.default_rng(1210)
    k, n = 96, 80
    av = rng.normal(size=(m, k)).astype("float32")
    bv = rng.normal(size=(n, k) if bt else (k, n)).astype("float32")
    b = NDArray(bv, device=cuda)
    if bt:
        b, bv = b.permute((1, 0)), bv.T
    a = NDArray(av, device=cuda)
    got = a.batched_matmul(b).numpy()
    monkeypatch.setenv("NEEDLE_CUDA_MATMUL", "pipeline")
    parent = a.batched_matmul(b).numpy()
    np.testing.assert_array_equal(got, parent)  # the identical fallback kernel
    np.testing.assert_allclose(got, av.astype("float64") @ bv.astype("float64"), rtol=3e-4, atol=5e-5)


@pytest.mark.parametrize("layout", ["contiguous", "paged"])
def test_cuda_model_decode_matches_pipeline(cuda, monkeypatch, layout):
    """A 2-layer model: prefill (M > 8, pipeline) and decode (M = batch <= 8, skinny or skinny2)."""
    candidate = os.environ["NEEDLE_CUDA_MATMUL"]
    np.random.seed(1211)
    batch, width, prompt, steps = 3, 64, 12, 4
    model = nn.Transformer(width, 4 * width, 2, num_head=4, dim_head=16, batch_first=True,
                           sequence_len=prompt + steps, device=cuda, attention_backend="flash",
                           attention_precision="float32")
    model.eval()
    data = np.random.default_rng(1212).normal(size=(batch, prompt + steps, width)).astype("float32")
    tensor = lambda x: ndl.Tensor(x, device=cuda, requires_grad=False)
    outputs = {}
    with ndl.no_grad():
        for mode in ["pipeline", candidate]:
            monkeypatch.setenv("NEEDLE_CUDA_MATMUL", mode)
            state = model.create_cache(batch, layout=layout, precision="float32", page_size=4)
            try:
                pieces = [model.forward_cached(tensor(data[:, :prompt]), state)[0].numpy()]
                pieces += [model.forward_cached(tensor(data[:, prompt + i:prompt + i + 1]), state)[0].numpy()
                           for i in range(steps)]
            finally:
                state.close()
            outputs[mode] = np.concatenate(pieces, axis=1)
        monkeypatch.setenv("NEEDLE_CUDA_MATMUL", "custom")
        expected = model(tensor(data))[0].numpy()
    np.testing.assert_array_equal(outputs[candidate][:, :prompt], outputs["pipeline"][:, :prompt])
    for mode in outputs:
        np.testing.assert_allclose(outputs[mode], expected, rtol=2e-4, atol=2e-4)
