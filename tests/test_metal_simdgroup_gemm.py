"""Metal GEMM (NEEDLE_METAL_MATMUL scalar / simdgroup) vs a float64 oracle.

simdgroup kernel uses zero-filled 64x64 tiles, so shapes straddle every tile edge
(1, 7, 63, 65, 129, 1000, 1023) for each transpose pair, plus padded lds, offsets, batch strides,
broadcast batches and IEEE specials. Tolerances match the matmul tests (rtol=3e-4, atol=5e-5).
"""
import numpy as np
import pytest

import needle as ndl
from needle.backend_ndarray import NDArray

KERNELS = ["scalar", "simdgroup"]
TRANSPOSES = [(False, False), (False, True), (True, False), (True, True)]


@pytest.fixture
def metal(device):
    if device.name != "metal":
        pytest.skip("Metal GEMM kernels")
    return device


def operands(rng, device, m, k, n, at, bt, batch=None, pad=0):
    """A (m x k) and B (k x n) views stored transposed on request, with optional padding.

    A is scaled by 1/sqrt(k) so outputs are O(1) at every K: with unit-variance inputs a
    K=1023 dot product is ~32 and plain FP32 rounding (either kernel, any order) can exceed
    the shared atol on rare cancelling entries.
    """
    lead = () if batch is None else (batch + 1,)
    ash, bsh = ((k, m) if at else (m, k)), ((n, k) if bt else (k, n))
    anp = (rng.normal(size=lead + (ash[0] + 2 * pad, ash[1] + 3 * pad)) / np.sqrt(k)).astype("float32")
    bnp = rng.normal(size=lead + (bsh[0] + 2 * pad, bsh[1] + 3 * pad)).astype("float32")
    index = (slice(1, None),) if batch is not None else ()
    asl = index + (slice(pad, pad + ash[0]), slice(pad, pad + ash[1]))
    bsl = index + (slice(pad, pad + bsh[0]), slice(pad, pad + bsh[1]))
    a, b = NDArray(anp, device=device)[asl], NDArray(bnp, device=device)[bsl]
    av, bv = anp[asl], bnp[bsl]
    axes = (1, 0) if batch is None else (0, 2, 1)
    if at:
        a, av = a.permute(axes), av.swapaxes(-1, -2)
    if bt:
        b, bv = b.permute(axes), bv.swapaxes(-1, -2)
    return a, b, av.astype("float64") @ bv.astype("float64")


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("at,bt", TRANSPOSES)
@pytest.mark.parametrize("m,k,n", [(1, 1, 1), (1, 1023, 129), (7, 65, 63), (63, 7, 65),
                                   (65, 129, 7), (129, 63, 1000), (1000, 1023, 65),
                                   (1023, 129, 1023), (64, 64, 64), (128, 8, 192)])
def test_metal_gemm_tile_edges(metal, monkeypatch, kernel, at, bt, m, k, n):
    monkeypatch.setenv("NEEDLE_METAL_MATMUL", kernel)
    assert metal.mod.matmul_kernel() == kernel
    a, b, expected = operands(np.random.default_rng(m * 7 + k * 3 + n), metal, m, k, n, at, bt)
    np.testing.assert_allclose((a @ b).numpy(), expected, rtol=3e-4, atol=5e-5)


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("at,bt", TRANSPOSES)
@pytest.mark.parametrize("m,k,n", [(1, 65, 63), (65, 63, 129), (63, 129, 1), (130, 200, 70)])
def test_metal_gemm_batched_offsets_and_leading_dimensions(metal, monkeypatch, kernel, at, bt, m, k, n):
    # Nonzero offsets, padded leading dimensions and a batch stride larger than one matrix.
    monkeypatch.setenv("NEEDLE_METAL_MATMUL", kernel)
    a, b, expected = operands(np.random.default_rng(31 + m + n), metal, m, k, n, at, bt, batch=3, pad=1)
    assert a._offset > 0 and b._offset > 0
    def forbidden(*args):
        pytest.fail("regular strided matrices must reach the GEMM without a compact copy")
    monkeypatch.setattr(metal.mod, "compact", forbidden)
    np.testing.assert_allclose(a.batched_matmul(b).numpy(), expected, rtol=3e-4, atol=5e-5)


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("which", ["a", "b"])
def test_metal_gemm_broadcast_batch(metal, monkeypatch, kernel, which):
    # Batch stride 0: one matrix shared by every batch entry.
    monkeypatch.setenv("NEEDLE_METAL_MATMUL", kernel)
    rng = np.random.default_rng(41)
    a = rng.normal(size=(1 if which == "a" else 4, 70, 129)).astype("float32")
    b = rng.normal(size=(1 if which == "b" else 4, 129, 65)).astype("float32")
    av = NDArray(a, device=metal).broadcast_to((4, 70, 129))
    bv = NDArray(b, device=metal).broadcast_to((4, 129, 65))
    expected = np.broadcast_to(a, (4, 70, 129)).astype("float64") @ np.broadcast_to(b, (4, 129, 65)).astype("float64")
    np.testing.assert_allclose(av.batched_matmul(bv).numpy(), expected, rtol=3e-4, atol=5e-5)


@pytest.mark.parametrize("kernel", KERNELS)
def test_metal_gemm_specials_stay_inside_their_rows_and_columns(metal, monkeypatch, kernel):
    # Inf/NaN on the last valid row of A and the last valid column of B: zero padding
    # past the tile edge must not turn them into NaN anywhere else.
    monkeypatch.setenv("NEEDLE_METAL_MATMUL", kernel)
    rng = np.random.default_rng(51)
    m, k, n = 65, 67, 71
    a = rng.normal(size=(m, k)).astype("float32")
    b = rng.normal(size=(k, n)).astype("float32")
    a[m - 1, 3], a[m - 2, 5] = np.inf, np.nan
    b[2, n - 1] = -np.inf
    with np.errstate(invalid="ignore"):
        expected = a.astype("float64") @ b.astype("float64")
    got = (NDArray(a, device=metal) @ NDArray(b, device=metal)).numpy()
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    np.testing.assert_array_equal(np.isinf(got), np.isinf(expected))
    finite = np.isfinite(expected)
    np.testing.assert_allclose(got[finite], expected[finite], rtol=3e-4, atol=5e-5)


@pytest.mark.parametrize("kernel", KERNELS)
def test_metal_gemm_linear_gradients(metal, monkeypatch, kernel):
    # Backward uses transposed views of both operands.
    monkeypatch.setenv("NEEDLE_METAL_MATMUL", kernel)
    rng = np.random.default_rng(61)
    x, w, g = [rng.normal(size=s).astype("float32") for s in [(67, 130), (130, 65), (67, 65)]]
    xt, wt = ndl.Tensor(x, device=metal), ndl.Tensor(w, device=metal)
    result = xt @ wt
    with ndl.no_grad():
        result.backward(ndl.Tensor(g, device=metal, requires_grad=False))
    np.testing.assert_allclose(xt.grad.numpy(), g.astype("float64") @ w.T.astype("float64"), rtol=3e-4, atol=5e-5)
    np.testing.assert_allclose(wt.grad.numpy(), x.T.astype("float64") @ g.astype("float64"), rtol=3e-4, atol=5e-5)


def test_metal_gemm_rejects_unknown_kernel(metal, monkeypatch):
    a = NDArray(np.ones((2, 2), dtype="float32"), device=metal)
    monkeypatch.setenv("NEEDLE_METAL_MATMUL", "mps")
    with pytest.raises(ValueError, match="NEEDLE_METAL_MATMUL"):
        a @ a
    monkeypatch.delenv("NEEDLE_METAL_MATMUL")
    assert metal.mod.matmul_kernel() == "simdgroup"   # the default
