"""Independent dense oracle for persistent, paged and split-KV inference."""

import gc
import os
import weakref
import numpy as np
import ml_dtypes
import pytest
import needle as ndl
from needle import nn, autograd
from needle.backend_ndarray import NDArray


@pytest.fixture(params=["cpu", "cuda", "metal"])
def cache_device(request):
    device = getattr(ndl, request.param)()
    if not device.enabled():
        if os.environ.get(f"NEEDLE_REQUIRE_{request.param.upper()}") == "1":
            pytest.fail(f"{request.param} cache validation required")
        pytest.skip(f"{request.param} unavailable")
    return device


@pytest.fixture(
    params=[
        ("float32", "simt"),
        ("float16", "simt"),
        ("bfloat16", "simt"),
        ("float16", "wmma"),
        ("bfloat16", "wmma"),
        ("float16", "sm100"),
        ("bfloat16", "sm100"),
    ]
)
def cache_mode(request, cache_device):
    precision, kernel = request.param
    if kernel != "simt":
        if cache_device.name != "cuda":
            pytest.skip("Tensor Cores require CUDA")
        if precision == "bfloat16" and cache_device.compute_capability()[0] < 8:
            pytest.skip("BF16 Tensor Cores require SM80+")
    if kernel == "sm100" and (
        cache_device.compute_capability() != (10, 0)
        or not cache_device.__sm100_enabled__
    ):
        pytest.skip("SM100a needs B200 runtime and build")
    return precision, kernel


def tensor(x, device):
    return ndl.Tensor(
        np.asarray(x, dtype="float32"), device=device, requires_grad=False
    )


def rounded(x, precision):
    dtype = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": ml_dtypes.bfloat16,
    }[precision]
    return np.asarray(x).astype(dtype).astype(np.float64)


def reference(q, k, v, lengths, queries, precision, causal=True, scale=None):
    q, k, v = (rounded(a, precision) for a in (q, k, v))
    b, hq, tq, d = q.shape
    hkv = k.shape[1]
    out = np.zeros(q.shape)
    lse = np.full(q.shape[:-1], -np.inf)
    scale = 1 / np.sqrt(d) if scale is None else scale
    for batch in range(b):
        for h in range(hq):
            hk = h // (hq // hkv)
            for t in range(queries[batch]):
                n = (
                    lengths[batch] - queries[batch] + t + 1
                    if causal
                    else lengths[batch]
                )
                if n == 0:
                    continue
                score = (k[batch, hk, :n] @ q[batch, h, t]) * scale
                maximum = score.max()
                weights = np.exp(score - maximum)
                out[batch, h, t] = weights @ v[batch, hk, :n] / weights.sum()
                lse[batch, h, t] = maximum + np.log(weights.sum())
    return out, lse


def assert_result(actual, expected, precision, kernel):
    tol = 5e-5 if kernel == "simt" else (0.003 if precision == "float16" else 0.02)
    for a, r in zip(actual, expected):
        a = a.numpy()
        np.testing.assert_allclose(a, r, rtol=tol, atol=tol)
        finite = np.isfinite(r)
        assert np.linalg.norm(a[finite] - r[finite]) <= tol * max(
            1, np.linalg.norm(r[finite])
        )


@pytest.mark.parametrize("layout", ["contiguous", "paged"])
def test_cache_reuse_workspace_preserves_outputs_and_reset(cache_device, cache_mode, layout, monkeypatch):
    # workspace-reuse lifetime regression.
    precision,kernel=cache_mode
    monkeypatch.setenv("NEEDLE_CACHE_WORKSPACE","reuse")
    cache=ndl.KVCache(2,2,17,24,device=cache_device,precision=precision,layout=layout,page_size=4)
    rng=np.random.default_rng(730)
    data=[rng.normal(size=(2,2,9,17)).astype("float32") for _ in range(2)]
    saved=[]
    with ndl.no_grad():
        try:
            for generation in range(2):
                if generation: cache.reset()
                k,v=[a+generation for a in data]
                cache.append(tensor(k,cache_device),tensor(v,cache_device),append_lengths=[9,7])
                for tq,splits in [(1,4),(1,4),(3,8),(2,1),(1,4)]:
                    q=rng.normal(size=(2,4,tq,17)).astype("float32")
                    out=cache.attend(tensor(q,cache_device),query_lengths=[tq,0],
                                     kernel=kernel,num_splits=splits,return_lse=True)
                    assert_result(out,reference(q,k,v,[9,7],[tq,0],precision),precision,kernel)
                    saved.append((out,[x.numpy().copy() for x in out]))
                    for previous,values in saved:
                        for actual,expected in zip(previous,values):
                            np.testing.assert_array_equal(actual.numpy(),expected)
                assert cache.reserved_workspace_bytes >= cache.last_workspace_bytes > 0
        finally:
            cache.close()
    assert cache.reserved_workspace_bytes == 0


@pytest.mark.parametrize("layout", ["contiguous", "paged"])
@pytest.mark.parametrize(
    "shape",
    [
        (2, 4, 2, 17, 5, 7),
        (2, 4, 1, 67, 65, 32),
        (1, 2, 1, 145, 129, 64),
        (1, 2, 1, 35, 3, 128),
        (1, 2, 1, 11, 2, 256),
        (2, 4, 2, 273, 4, 64),
    ],
)
@pytest.mark.parametrize("causal", [True, False])
def test_cache_ragged_split_oracle(cache_device, cache_mode, layout, shape, causal):
    precision, kernel = cache_mode
    b, hq, hkv, tk, tq, d = shape
    if kernel != "simt" and d > 128:
        pytest.skip("Tensor Core D<=128")
    rng = np.random.default_rng(21)
    q = rng.normal(size=(b, hq, tq, d)).astype("float32")
    k = rng.normal(size=(b, hkv, tk, d)).astype("float32")
    v = rng.normal(size=k.shape).astype("float32")
    lengths = [tk if i == 0 else max(0, tk - 7) for i in range(b)]
    queries = [min(tq if i == 0 else max(0, tq - 2), lengths[i]) for i in range(b)]
    cache = ndl.KVCache(
        b,
        hkv,
        d,
        tk + 9,
        device=cache_device,
        layout=layout,
        precision=precision,
        page_size=7,
    )
    before = cache.storage_bytes
    with ndl.no_grad():
        for a, z in [(0, 3), (3, tk)]:
            if z <= a:
                continue
            cache.append(
                tensor(k[:, :, a:z], cache_device),
                tensor(v[:, :, a:z], cache_device),
                append_lengths=[max(0, min(z, n) - a) for n in lengths],
            )
        expected = reference(q, k, v, lengths, queries, precision, causal)
        for splits in [1, 2, 5, 32]:
            got = cache.attend(
                tensor(q, cache_device),
                query_lengths=queries,
                causal=causal,
                kernel=kernel,
                num_splits=splits,
                return_lse=True,
            )
            assert_result(got, expected, precision, kernel)
            assert not got[0].requires_grad
            assert cache.last_num_splits == splits
        assert cache.lengths == tuple(lengths)
        assert cache.storage_bytes == before
    cache.close()
    assert cache.storage_bytes == 0


@pytest.mark.parametrize("layout", ["contiguous", "paged"])
def test_cache_append_views_no_materialization(cache_device, layout, monkeypatch):
    device = cache_device
    rng = np.random.default_rng(2)
    base = rng.normal(size=(2, 31, 2, 38)).astype("float32")
    raw = NDArray(base, device=device)
    view = raw[:, 2:25, :, :].permute((0, 2, 1, 3))[:, :, :, ::2]
    expected = view.numpy().copy()
    qbase = NDArray(rng.normal(size=(1, 2, 3, 38)).astype("float32"), device=device)
    qview = qbase[:, :, :, ::2].broadcast_to((2, 2, 3, 19))
    q = qview.numpy().copy()
    cache = ndl.KVCache(
        2, 2, 19, 40, device=device, layout=layout, precision="float16", page_size=5
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("cache unexpectedly materialized/transferred a tensor")

    with monkeypatch.context() as patch, ndl.no_grad():
        patch.setattr(NDArray, "numpy", forbidden)
        patch.setattr(NDArray, "compact", forbidden)
        cache.append(ndl.Tensor.make_const(view), ndl.Tensor.make_const(view))
        out = cache.attend(ndl.Tensor.make_const(qview), num_splits=7, return_lse=True)
    assert_result(
        out,
        reference(q, expected, expected, [23, 23], [3, 3], "float16"),
        "float16",
        "simt",
    )


def test_page_recycling_and_atomic_capacity_failure(cache_device):
    device = cache_device
    cache = ndl.KVCache(
        2, 1, 8, 16, device=device, layout="paged", page_size=4, num_pages=4
    )
    ones = tensor(np.ones((2, 1, 5, 8)), device)
    with ndl.no_grad():
        cache.append(ones, ones, append_lengths=[5, 1])
        table = cache.page_table.copy()
        lengths = cache.lengths
        free = cache.free_page_count
        with pytest.raises(ValueError, match="exhausted"):
            cache.append(ones, ones, append_lengths=[5, 5])
        assert cache.lengths == lengths and cache.free_page_count == free
        np.testing.assert_array_equal(cache.page_table, table)
        cache.reset([0])
        assert cache.lengths == (0, 1)
        # Reclaimed physical pages are reused in a non-contiguous order.
        cache.append(ones, ones, append_lengths=[5, 3])
        assert cache.free_page_count == 1
        assert cache.page_table[0, 1] != cache.page_table[0, 0] + 1
        out = cache.attend(tensor(np.ones((2, 1, 1, 8)), device), num_splits=8)
        np.testing.assert_allclose(out.numpy(), 1, atol=1e-6)
        cache.reset()
        assert cache.free_page_count == 4 and cache.lengths == (0, 0)
        np.testing.assert_array_equal(cache.page_table, -1)
        with pytest.raises(ValueError):
            cache.reset([0, 0])


@pytest.mark.parametrize("scale", [0.0, -0.2, 1.0])
def test_split_empty_and_large_logits(cache_device, cache_mode, scale):
    precision, kernel = cache_mode
    device = cache_device
    cache = ndl.KVCache(
        2, 1, 32, 40, device=device, layout="paged", page_size=3, precision=precision
    )
    rng = np.random.default_rng(9)
    k = (rng.normal(size=(2, 1, 13, 32)) * 12).astype("float32")
    v = rng.normal(size=k.shape).astype("float32")
    q = (rng.normal(size=(2, 2, 5, 32)) * 12).astype("float32")
    with ndl.no_grad():
        empty = cache.attend(
            tensor(q, device),
            query_lengths=[0, 0],
            num_splits=32,
            kernel=kernel,
            return_lse=True,
        )
        np.testing.assert_array_equal(empty[0].numpy(), 0)
        assert np.isneginf(empty[1].numpy()).all()
        # Active noncausal queries with no keys must not read unallocated pages.
        for splits in [1, 32]:
            empty = cache.attend(
                tensor(q, device),
                causal=False,
                num_splits=splits,
                kernel=kernel,
                return_lse=True,
            )
            np.testing.assert_array_equal(empty[0].numpy(), 0)
            assert np.isneginf(empty[1].numpy()).all()
        cache.append(tensor(k, device), tensor(v, device), append_lengths=[13, 0])
        got = cache.attend(
            tensor(q, device),
            query_lengths=[5, 0],
            num_splits=32,
            kernel=kernel,
            scale=scale,
            return_lse=True,
        )
    assert_result(
        got,
        reference(q, k, v, [13, 0], [5, 0], precision, scale=scale),
        precision,
        kernel,
    )


def test_cache_contract_and_no_grad(cache_device):
    device = cache_device
    cache = ndl.KVCache(1, 1, 8, 8, device=device)
    x = tensor(np.ones((1, 1, 2, 8)), device)
    with pytest.raises(RuntimeError, match="no_grad"):
        cache.append(x, x)
    with pytest.raises(RuntimeError, match="no_grad"):
        cache.attend(x)
    with ndl.no_grad():
        for lengths in [[-1], [3], [1, 1], [True]]:
            with pytest.raises((ValueError, TypeError)):
                cache.append(x, x, append_lengths=lengths)
        assert cache.lengths == (0,)
        cache.append(x, x)
        with pytest.raises(ValueError):
            cache.attend(x, query_lengths=[3])
        with pytest.raises(ValueError):
            cache.attend(x, num_splits=129)
        with pytest.raises(ValueError):
            cache.attend(x, scale=float("nan"))
        with pytest.raises(ValueError):
            cache.attend(x, kernel="unknown")
        with pytest.raises(ValueError):
            cache.append(x, x, append_lengths=[7])
        assert cache.lengths == (2,)
        cache.close()
        cache.close()
        with pytest.raises(RuntimeError):
            cache.append(x, x)
        with pytest.raises(RuntimeError):
            cache.attend(x)


@pytest.mark.parametrize("layout", ["contiguous", "paged"])
def test_cache_persistence_autosplit_and_lazy_eager(cache_device, layout):
    device = cache_device
    old = autograd.LAZY_MODE
    cache = ndl.KVCache(
        1, 1, 8, 600, device=device, layout=layout, page_size=16, precision="bfloat16"
    )
    try:
        autograd.LAZY_MODE = True
        with ndl.no_grad():
            prefix = tensor(np.ones((1, 1, 513, 8)), device)
            cache.append(prefix, prefix)
            q = tensor(np.ones((1, 2, 1, 8)), device)
            first = cache.attend(q, num_splits=0)
            assert cache.last_num_splits == 3
            source = tensor(np.full((1, 1, 1, 8), 2), device)
            cache.append(source, source)
            second = cache.attend(q, num_splits=3)
            np.testing.assert_allclose(first.numpy(), 1)
            assert np.all(second.numpy() > 1)
            assert first.op is None and second.op is None
            saved = weakref.ref(source)
            del source
            gc.collect()
            assert saved() is None
            cache.reset()
            assert cache.lengths == (0,)
    finally:
        autograd.LAZY_MODE = old


@pytest.mark.parametrize("layout", ["contiguous", "paged"])
@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("precision", ["float32", "float16", "bfloat16"])
def test_incremental_transformer_matches_full_prefix(
    cache_device, layout, batch_first, precision
):
    device = cache_device
    np.random.seed(14)
    model = nn.Transformer(
        16,
        32,
        2,
        num_head=2,
        dim_head=8,
        dropout=0.1,
        batch_first=batch_first,
        device=device,
        sequence_len=40,
        attention_backend="flash",
        attention_precision=precision,
    )
    model.eval()
    cache = model.create_cache(2, layout=layout, page_size=3)
    rng = np.random.default_rng(13)
    data = rng.normal(size=(2, 15, 16)).astype("float32")
    totals = [0, 0]

    def shaped(a):
        return tensor(a if batch_first else a.transpose(1, 0, 2), device)

    with ndl.no_grad():
        for amounts in [[4, 2], [1, 0], [5, 3], [1, 1]]:
            count = max(amounts)
            new = np.zeros((2, count, 16), dtype="float32")
            for b, n in enumerate(amounts):
                new[b, :n] = data[b, totals[b] : totals[b] + n]
            out, state = model.forward_cached(
                shaped(new), cache, append_lengths=amounts, num_splits=5
            )
            actual = out.numpy() if batch_first else out.numpy().transpose(1, 0, 2)
            assert state is cache
            for b, n in enumerate(amounts):
                totals[b] += n
                if n:
                    full = model(shaped(data[b : b + 1, : totals[b]]))[0].numpy()
                    if not batch_first:
                        full = full.transpose(1, 0, 2)
                    tol = {"float32": 2e-4, "float16": 0.008, "bfloat16": 0.06}[
                        precision
                    ]
                    np.testing.assert_allclose(
                        actual[b, :n], full[0, -n:], atol=tol, rtol=tol
                    )
                np.testing.assert_array_equal(actual[b, n:], 0)
            assert cache.lengths == tuple(totals)
        # One slot can start a fresh request without disturbing the other.
        cache.reset([0])
        assert cache.lengths == (0, totals[1])
        before = cache.lengths
        with pytest.raises(ValueError):
            model.forward_cached(shaped(new), cache, append_lengths=[100, 1])
        assert cache.lengths == before
    with pytest.raises(RuntimeError):
        model.forward_cached(shaped(new), cache)
    model.train()
    with ndl.no_grad(), pytest.raises(RuntimeError):
        model.forward_cached(shaped(new), cache)


def test_cached_model_prevalidates_all_layers(cache_device):
    device = cache_device
    m = nn.Transformer(
        8, 16, 2, num_head=1, dim_head=8, batch_first=True, device=device
    )
    m.eval()
    cache = m.create_cache(1, layout="paged", page_size=2, num_pages=2)
    x = tensor(np.ones((1, 3, 8)), device)
    with ndl.no_grad():
        m.forward_cached(x, cache)
        with pytest.raises(ValueError, match="exhausted"):
            m.forward_cached(x, cache)
        assert cache.lengths == (3,)
        cache.reset()
        assert cache.lengths == (0,)
        with pytest.raises(ValueError):
            m.create_cache(1, max_seq_len=3000)
