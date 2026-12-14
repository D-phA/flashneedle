"""Wide prompt GEMM (NEEDLE_CUDA_MATMUL=wide; wide-forced skips the selection rule).

Selection rule + arch gate mirrored from src/matmul_wide.cuh. CUDA (skips without a GPU): binding
matches the mirror; wide equals the pipeline kernel bit for bit (same k order) and fp64 on tails,
odd leading dims (scalar loads), compact operands (float4), batches, broadcast weights; transposes,
M <= 8 and N/K < 16 keep the old paths; model matches skinny2 bit for bit.
"""
import numpy as np
import pytest

import needle as ndl
from needle import nn
from needle.backend_ndarray import NDArray

TILE = 128


def ceil_div(a, b):
    return -(-a // b)


def wide_worthwhile(batch, m, n, multiprocessors, rate_x20=40):
    """Mirror of WideWorthwhile: per-SM load in 64 x 64 tile units, wide weighted by its measured rate
    (in twentieths: 40 = 2x on 128-lane SMs, 23 = 1.15x on sm_80, 0 = keep the pipeline kernel)."""
    if rate_x20 <= 0:
        return False
    sms = max(multiprocessors, 1)
    wide, parent = batch * ceil_div(m, TILE) * ceil_div(n, TILE), batch * ceil_div(m, 64) * ceil_div(n, 64)
    return 80 * ceil_div(wide, sms) <= rate_x20 * ceil_div(parent, sms)


def lanes_eligible(major, minor):
    """Mirror of WideLanesEligible: SMs with 128 FP32 lanes (compute capability 8.6+, 9.0 onward)."""
    return major > 8 or (major == 8 and minor >= 6)


def wide_rate(major, minor):
    """Mirror of WideRateX20: 33 on sm_10x (the B200), 40 on other 128-lane SMs, 23 on sm_80, 0
    elsewhere (unmeasured)."""
    if major == 10:
        return 33
    return 40 if lanes_eligible(major, minor) else (23 if (major, minor) == (8, 0) else 0)


# measured time change (%) of wide-forced vs the pipeline kernel per (M, K, N) prompt shape
# L40S, 142 SMs:
L40S = [((128, 1024, 1024), 47.6), ((128, 1024, 4096), 45.5), ((128, 4096, 1024), 53.4),
        ((1024, 1024, 1024), -12.8), ((1024, 1024, 4096), -50.7), ((1024, 4096, 1024), -13.6),
        ((2048, 2048, 2048), -52.8), ((2048, 2048, 8192), -50.3), ((2048, 8192, 2048), -53.5),
        ((1024, 2048, 2048), -48.9), ((1024, 2048, 8192), -48.3), ((1024, 8192, 2048), -50.7),
        ((2048, 1024, 1024), -46.8), ((2048, 1024, 4096), -47.8), ((2048, 4096, 1024), -49.7),
        ((16384, 1024, 1024), -41.6), ((16384, 1024, 4096), -55.9), ((16384, 4096, 1024), -51.4)]


# A100, 108 SMs. Three shapes are ties (+0.7 to +1.1%); the rule keeps them on the pipeline kernel.
A100 = [((128, 1024, 1024), 149.0), ((128, 1024, 4096), 60.3), ((128, 4096, 1024), 172.2),
        ((1024, 1024, 1024), 16.4), ((1024, 1024, 4096), 1.1), ((1024, 4096, 1024), 17.9),
        ((2048, 2048, 2048), 0.7), ((2048, 2048, 8192), -11.8), ((2048, 8192, 2048), 0.7),
        ((1024, 2048, 2048), 31.8), ((1024, 2048, 8192), -11.1), ((1024, 8192, 2048), 32.0),
        ((2048, 1024, 1024), 31.3), ((2048, 1024, 4096), -11.7), ((2048, 4096, 1024), 32.2),
        ((16384, 1024, 1024), -12.8), ((16384, 1024, 4096), -16.8), ((16384, 4096, 1024), -12.8)]


# B200, 148 SMs. wide-forced time = load ratio / 1.45-1.71 (median 1.66), not the L40S's 2:
# at rate 40 the rule picked wide on the two 64-tile shapes and lost 23-26%.
B200 = [((128, 1024, 1024), 89.2), ((128, 1024, 4096), 88.8), ((128, 4096, 1024), 104.7),
        ((1024, 1024, 1024), 22.7), ((1024, 1024, 4096), -31.9), ((1024, 4096, 1024), 25.8),
        ((2048, 2048, 2048), -32.6), ((2048, 2048, 8192), -39.7), ((2048, 8192, 2048), -33.2),
        ((1024, 2048, 2048), -32.2), ((1024, 2048, 8192), -32.3), ((1024, 8192, 2048), -33.5),
        ((2048, 1024, 1024), -31.0), ((2048, 1024, 4096), -32.0), ((2048, 4096, 1024), -33.1),
        ((16384, 1024, 1024), -39.3), ((16384, 1024, 4096), -39.8), ((16384, 4096, 1024), -39.9)]


def test_rule_matches_l40s_shapes():
    for (m, k, n), change in L40S:
        assert wide_worthwhile(1, m, n, 142) == (change < 0), (m, k, n)
        assert wide_worthwhile(1, m, n, 142, 40) == wide_worthwhile(1, m, n, 142)


def test_rule_matches_a100_shapes():
    for (m, k, n), change in A100:
        assert wide_worthwhile(1, m, n, 108, wide_rate(8, 0)) == (change < 0), (m, k, n)
    # The fitted rate sits inside the band that separates the measured winners from the ties.
    for rate in (22, 23, 23.9):
        assert all(wide_worthwhile(1, m, n, 108, rate) == (c < 0) for (m, k, n), c in A100)
    assert not all(wide_worthwhile(1, m, n, 108, 24) == (c < 0) for (m, k, n), c in A100)


def test_rule_matches_b200_shapes():
    for (m, k, n), change in B200:
        assert wide_worthwhile(1, m, n, 148, wide_rate(10, 0)) == (change < 0), (m, k, n)
    # Every rate from 23 to 39 twentieths separates them; 40 (the L40S's) does not.
    assert all(wide_worthwhile(1, m, n, 148, r) == (c < 0) for r in range(23, 40) for (m, k, n), c in B200)
    assert not all(wide_worthwhile(1, m, n, 148, 40) == (c < 0) for (m, k, n), c in B200)


def test_rule_arithmetic():
    assert wide_worthwhile(1, 1024, 1024, 142)        # 64 tiles: 2 x 1 <= ceil(256 / 142) = 2
    assert not wide_worthwhile(1, 128, 4096, 142)     # 32 tiles: 2 x 1 > ceil(128 / 142) = 1
    assert wide_worthwhile(1, 128, 4096, 58)          # the L4: 2 x 1 <= ceil(128 / 58) = 3
    assert not wide_worthwhile(1, 128, 1024, 58)      # 8 tiles: 2 > ceil(32 / 58) = 1
    assert wide_worthwhile(3, 129, 129, 1)            # one SM: 2 x 12 <= 27 (tails count whole tiles)
    assert wide_worthwhile(1, 2048, 2048, 0) == wide_worthwhile(1, 2048, 2048, 1)   # zero counts as one


def test_lanes_gate():
    for major, minor, eligible in [(7, 0, False), (7, 5, False), (8, 0, False), (8, 6, True), (8, 7, True),
                                   (8, 9, True), (9, 0, True), (10, 0, True), (12, 0, True)]:
        assert lanes_eligible(major, minor) == eligible


def test_rate_by_architecture():
    for major, minor, rate in [(6, 1, 0), (7, 0, 0), (7, 5, 0), (8, 0, 23), (8, 6, 40), (8, 9, 40),
                               (9, 0, 40), (10, 0, 33), (10, 3, 33), (12, 0, 40)]:
        assert wide_rate(major, minor) == rate
    assert not wide_worthwhile(1, 16384, 4096, 40, wide_rate(7, 5))   # sm_75 keeps the pipeline kernel


# ----------------------------------------------------------------- CUDA checks

@pytest.fixture
def cuda(device, monkeypatch):
    """The device with NEEDLE_CUDA_MATMUL=wide-forced (wide wherever its layout allows)."""
    if device.name != "cuda":
        pytest.skip("native wide prompt GEMM")
    if not hasattr(device, "matmul_wide"):
        pytest.fail("stale CUDA backend: rebuild for the wide prompt GEMM")
    monkeypatch.setenv("NEEDLE_CUDA_MATMUL", "wide-forced")
    return device


def test_cuda_rule_binding_matches_mirror(cuda):
    for batch, m, n, sms in [(1, 2048, 2048, 142), (1, 1024, 2048, 142), (1, 1024, 2048, 108),
                             (3, 129, 129, 12), (3, 129, 129, 13), (8, 2048, 1024, 132),
                             (1, 128, 4096, 142), (1, 128, 4096, 58), (1, 9, 16, 1), (1, 1, 1, 0)]:
        assert cuda.matmul_wide_worthwhile(batch, m, n, sms) == wide_worthwhile(batch, m, n, sms)
        for rate in (0, 23, 40):
            assert cuda.matmul_wide_worthwhile(batch, m, n, sms, rate) == wide_worthwhile(batch, m, n, sms, rate)
    for major in range(6, 13):
        for minor in range(10):
            assert cuda.matmul_wide_lanes_eligible(major, minor) == lanes_eligible(major, minor)
            assert cuda.matmul_wide_rate(major, minor) == wide_rate(major, minor)
    assert isinstance(cuda.matmul_wide_device_eligible(), bool)
    assert cuda.matmul_wide_device_eligible() == (cuda.matmul_wide_device_rate() > 0)


def view(device, rng, rows, cols, batch=1, pad=(1, 3)):
    """A strided, offset view into a padded buffer (odd leading dimension), and its values."""
    data = rng.normal(size=(batch, rows + 2 * pad[0], cols + pad[1])).astype("float32")
    sliced = (slice(None), slice(pad[0], pad[0] + rows), slice(1, 1 + cols))
    return NDArray(data, device=device)[sliced], data[sliced]


def against_parent(monkeypatch, a, b, av, bv):
    """wide result vs the pipeline kernel (bit for bit) and fp64"""
    got = a.batched_matmul(b).numpy()
    monkeypatch.setenv("NEEDLE_CUDA_MATMUL", "pipeline")
    parent = a.batched_matmul(b).numpy()
    monkeypatch.setenv("NEEDLE_CUDA_MATMUL", "wide-forced")
    np.testing.assert_array_equal(got, parent)
    k = av.shape[-1]
    np.testing.assert_allclose(got, av.astype("float64") @ bv.astype("float64"),
                               rtol=3e-4, atol=5e-5 * np.sqrt(k))
    return got


@pytest.mark.parametrize("m,k,n", [(9, 16, 16), (130, 17, 129), (128, 128, 128), (257, 300, 513),
                                   (64, 1027, 96), (300, 8, 200), (1000, 40, 260)])
def test_cuda_wide_views_and_tails(cuda, monkeypatch, m, k, n):
    rng = np.random.default_rng(2207)
    a, av = view(cuda, rng, m, k, batch=2)
    b, bv = view(cuda, rng, k, n, batch=2)
    against_parent(monkeypatch, a, b, av, bv)


@pytest.mark.parametrize("m,k,n", [(256, 512, 384), (131, 260, 132), (512, 2048, 256), (2048, 64, 2048)])
def test_cuda_wide_vector_path_batches_and_broadcast(cuda, monkeypatch, m, k, n):
    rng = np.random.default_rng(2208)
    # Compact operands: aligned rows and N, K multiples of 4 select the float4 loads and stores.
    av = rng.normal(size=(3, m, k)).astype("float32")
    bv = (rng.normal(size=(3, k, n)) / np.sqrt(k)).astype("float32")
    a, b = NDArray(av, device=cuda), NDArray(bv, device=cuda)
    first = against_parent(monkeypatch, a, b, av, bv)
    np.testing.assert_array_equal(first, a.batched_matmul(b).numpy())   # repeatable
    shared = NDArray(bv[:1], device=cuda).broadcast_to((3, k, n))       # batch stride 0
    against_parent(monkeypatch, a, shared, av, np.broadcast_to(bv[:1], (3, k, n)))


@pytest.mark.parametrize("m,k,n,at,bt", [(200, 96, 80, True, False), (200, 96, 80, False, True),
                                         (8, 96, 80, False, False), (1, 512, 512, False, False),
                                         (200, 96, 12, False, False), (200, 12, 80, False, False)])
def test_cuda_wide_keeps_parent_paths(cuda, monkeypatch, m, k, n, at, bt):
    """Transposed operands, M <= 8 (skinny2) and N or K below 16 keep the skinny2/pipeline kernels."""
    rng = np.random.default_rng(2209)
    av = rng.normal(size=(k, m) if at else (m, k)).astype("float32")
    bv = rng.normal(size=(n, k) if bt else (k, n)).astype("float32")
    a, b = NDArray(av, device=cuda), NDArray(bv, device=cuda)
    if at:
        a, av = a.permute((1, 0)), av.T
    if bt:
        b, bv = b.permute((1, 0)), bv.T
    got = a.batched_matmul(b).numpy()
    monkeypatch.setenv("NEEDLE_CUDA_MATMUL", "skinny2")
    np.testing.assert_array_equal(got, a.batched_matmul(b).numpy())
    np.testing.assert_allclose(got, av.astype("float64") @ bv.astype("float64"), rtol=3e-4, atol=5e-5)


@pytest.mark.parametrize("mode", ["wide", "wide-forced"])
def test_cuda_wide_rule_mode_matches_parent(cuda, monkeypatch, mode):
    """Whichever kernel the rule picks, the result matches the pipeline kernel's."""
    rng = np.random.default_rng(2210)
    av = rng.normal(size=(2048, 256)).astype("float32")
    bv = (rng.normal(size=(256, 2048)) / 16).astype("float32")
    a, b = NDArray(av, device=cuda), NDArray(bv, device=cuda)
    monkeypatch.setenv("NEEDLE_CUDA_MATMUL", mode)
    got = a.batched_matmul(b).numpy()
    monkeypatch.setenv("NEEDLE_CUDA_MATMUL", "skinny2")
    np.testing.assert_array_equal(got, a.batched_matmul(b).numpy())


@pytest.mark.parametrize("layout", ["contiguous", "paged"])
def test_cuda_model_matches_skinny2(cuda, monkeypatch, layout):
    """A 2-layer model: the prompt's GEMMs (M = 36) run wide; decode runs skinny2 in both."""
    np.random.seed(2211)
    batch, width, prompt, steps = 3, 64, 12, 4
    model = nn.Transformer(width, 4 * width, 2, num_head=4, dim_head=16, batch_first=True,
                           sequence_len=prompt + steps, device=cuda, attention_backend="flash",
                           attention_precision="float32")
    model.eval()
    data = np.random.default_rng(2212).normal(size=(batch, prompt + steps, width)).astype("float32")
    tensor = lambda x: ndl.Tensor(x, device=cuda, requires_grad=False)
    outputs = {}
    with ndl.no_grad():
        for mode in ["skinny2", "wide-forced"]:
            monkeypatch.setenv("NEEDLE_CUDA_MATMUL", mode)
            state = model.create_cache(batch, layout=layout, precision="float32", page_size=4)
            try:
                pieces = [model.forward_cached(tensor(data[:, :prompt]), state)[0].numpy()]
                pieces += [model.forward_cached(tensor(data[:, prompt + i:prompt + i + 1]), state)[0].numpy()
                           for i in range(steps)]
            finally:
                state.close()
            outputs[mode] = np.concatenate(pieces, axis=1)
    np.testing.assert_array_equal(outputs["wide-forced"], outputs["skinny2"])


def test_invalid_mode_names_wide(monkeypatch):
    device = ndl.cuda()
    if not device.enabled():
        pytest.skip("CUDA backend unavailable")
    monkeypatch.setenv("NEEDLE_CUDA_MATMUL", "wider")
    a = NDArray(np.ones((2, 2), dtype="float32"), device=device)
    with pytest.raises(ValueError, match=r"wide \(default\)"):
        a.batched_matmul(a)
