"""Stream decode GEMM (opt-in NEEDLE_CUDA_MATMUL=stream).

Single-launch stream kernel at every M <= 8: first B pass issues before A is staged, last CTA
reduces all rows. Kept apart from test_decode_gemm.py so suite stages can skip it.
CUDA (skips without a GPU): one row equals skinny2 bit for bit, integer inputs exact at every M,
the shared skinny checks rerun under stream, fused epilogue equals the separate ops.
"""
import numpy as np
import pytest

from needle import nn
from needle.backend_ndarray import NDArray
from needle.nn.inference import _EPILOGUE_GEMM_MODES

# The shared CUDA checks: collected here again, with this module's `cuda` fixture (stream).
from test_decode_gemm import (  # noqa: F401
    test_cuda_model_decode_matches_pipeline,
    test_cuda_plan_binding_matches_mirror,
    test_cuda_skinny_falls_back_to_pipeline,
    test_cuda_skinny_vector_path_batches_and_determinism,
    test_cuda_skinny_views_tails_and_transposed_a,
    view,
)
from test_linear_epilogue import SHAPES as EPILOGUE_SHAPES, fused_and_separate, tensor


def test_stream_is_a_known_mode():
    assert _EPILOGUE_GEMM_MODES["stream"] == 3


@pytest.fixture
def cuda(device, monkeypatch):
    """The device with NEEDLE_CUDA_MATMUL=stream."""
    if device.name != "cuda":
        pytest.skip("native stream decode GEMM")
    if not hasattr(device, "matmul_stream"):
        pytest.fail("stale CUDA backend: rebuild for the stream decode GEMM")
    monkeypatch.setenv("NEEDLE_CUDA_MATMUL", "stream")
    return device


# (K, N) with one split, splits shorter than a pass, 16-64 splits (several reduction passes at
# eight rows), column tails, and odd widths (the scalar B and partial paths). Sizes stay modest
# since these also run under memcheck.
STREAM_SHAPES = [(1, 1), (17, 129), (64, 256), (513, 130), (2048, 2048), (4096, 1024), (1024, 4096),
                 (4100, 36), (1000, 1027)]


@pytest.mark.parametrize("k,n", STREAM_SHAPES)
@pytest.mark.parametrize("at", [False, True])
def test_cuda_stream_equals_skinny2_at_one_row(cuda, monkeypatch, k, n, at):
    """stream at M = 1 is skinny2's arithmetic in skinny2's order: same bits, scalar and float4 B"""
    rng = np.random.default_rng(1214)
    for batch in (1, 3):
        if at:
            a, _ = view(cuda, rng, k, 1, batch)
            a = a.permute((0, 2, 1))
        else:
            a, _ = view(cuda, rng, 1, k, batch)
        b = NDArray(rng.normal(size=(batch, k, n)).astype("float32"), device=cuda)   # compact: float4
        bs, _ = view(cuda, rng, k, n, batch)                                        # offset: scalar
        got = {}
        for mode in ["skinny2", "stream"]:
            monkeypatch.setenv("NEEDLE_CUDA_MATMUL", mode)
            got[mode] = (a.batched_matmul(b).numpy(), a.batched_matmul(bs).numpy())
        for x, y in zip(got["stream"], got["skinny2"]):
            np.testing.assert_array_equal(x.view(np.uint32), y.view(np.uint32))


@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("k,n", [(2048, 2048), (4096, 1024), (1024, 4096), (513, 130), (4100, 36), (96, 1027)])
def test_cuda_stream_integer_inputs_are_exact(cuda, monkeypatch, m, k, n):
    """Small integers are exact in FP32 at any summation order, so the output must equal the integer
    product: any split, row or column the rows-together reduction missed or repeated would show."""
    rng = np.random.default_rng(1215 + m)
    for batch in (1, 2):
        ai = rng.integers(-3, 4, size=(batch, m, k)).astype("float32")
        bi = rng.integers(-3, 4, size=(batch, k, n)).astype("float32")
        got = NDArray(ai, device=cuda).batched_matmul(NDArray(bi, device=cuda)).numpy()
        np.testing.assert_array_equal(got, ai.astype("int64") @ bi.astype("int64"))
        # Twice in a row: the arrival counters must be back at zero.
        again = NDArray(ai, device=cuda).batched_matmul(NDArray(bi, device=cuda)).numpy()
        np.testing.assert_array_equal(again, got)


@pytest.mark.parametrize("m,k,n", [s for s in EPILOGUE_SHAPES if s[0] <= 8])
def test_cuda_fused_epilogue_equals_separate(cuda, monkeypatch, m, k, n):
    """fused epilogue store under stream (mode 3) equals the separate ops, bit for bit"""
    if not hasattr(cuda.mod, "matmul_epilogue"):
        pytest.fail("stale CUDA backend: rebuild for the fused Linear epilogue")
    rng = np.random.default_rng(9310 + m + k + n)
    for bias, relu, with_residual in [(True, True, False), (True, False, True), (False, False, True),
                                      (True, True, True)]:
        linear = nn.Linear(k, n, bias=bias, device=cuda)
        x = tensor(rng.normal(size=(m, k)).astype("float32"), cuda)
        residual = tensor(rng.normal(size=(m, n)).astype("float32"), cuda) if with_residual else None
        fused, separate = fused_and_separate(monkeypatch, cuda, linear, x, relu, residual)
        np.testing.assert_array_equal(fused, separate, err_msg=f"bias={bias} relu={relu} residual={with_residual}")
