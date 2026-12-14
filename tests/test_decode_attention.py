"""Single-query decode attention (NEEDLE_CACHE_DECODE=single) and its occupancy split policy.

NumPy emulation (split ranges, four warps striding 32-key chunks, online softmax, warp merge,
merge kernel) vs the dense oracle, the split arithmetic, and cache checks vs oracle + baseline.
CUDA cases skip locally.
"""
import os

import numpy as np
import pytest

import needle as ndl
from needle.kv_cache import occupancy_splits
from test_kv_cache import assert_result, cache_device, reference, rounded, tensor  # noqa: F401


# ------------------------------------------------------------ algebra emulation

def emulate_decode(q, k, v, lengths, queries, splits, scale=None, warps=4, chunk=32):
    """Mirror DecodeQueryKernel + CacheMergeKernel for one query per (b, h)."""
    b, hq, d = q.shape
    hkv = k.shape[1]
    scale = 1 / np.sqrt(d) if scale is None else scale
    out = np.zeros((b, hq, d))
    lse = np.full((b, hq), -np.inf)
    for batch in range(b):
        tk = lengths[batch]
        span = (tk + splits - 1) // splits
        for h in range(hq):
            hk = h // (hq // hkv)
            partials, stats = [], []
            for s in range(splits):
                begin, end = s * span, min(tk, s * span + span)
                warp_state = []
                for w in range(warps):
                    m, l, acc = -np.inf, 0.0, np.zeros(d)
                    if queries[batch] > 0:
                        for c0 in range(begin + w * chunk, end, warps * chunk):
                            keys = np.arange(c0, min(c0 + chunk, end))
                            score = scale * (k[batch, hk, keys] @ q[batch, h])
                            nxt = max(m, score.max())
                            alpha = np.exp(m - nxt)
                            weight = np.exp(score - nxt)
                            l = alpha * l + weight.sum()
                            acc = alpha * acc + weight @ v[batch, hk, keys]
                            m = nxt
                    warp_state.append((m, l, acc))
                top = max(x[0] for x in warp_state)
                total = sum(x[1] * np.exp(x[0] - top) for x in warp_state) if np.isfinite(top) else 0.0
                o = (sum(x[2] * np.exp(x[0] - top) for x in warp_state) / total
                     if total > 0 else np.zeros(d))
                partials.append(o)
                stats.append(top + np.log(total) if total > 0 else -np.inf)
            # CacheMergeKernel (identity for one split).
            top = max(stats)
            denom = sum(np.exp(x - top) for x in stats) if np.isfinite(top) else 0.0
            if denom > 0:
                out[batch, h] = sum(np.exp(x - top) * p for x, p in zip(stats, partials)) / denom
                lse[batch, h] = top + np.log(denom)
    return out, lse


@pytest.mark.parametrize("lengths,queries,splits", [
    ([300, 0], [1, 1], 4),          # empty sequence
    ([5, 129], [1, 0], 16),         # more splits than keys; zero-query row
    ([128, 127], [1, 1], 1),        # exact chunk multiples and tails
    ([1000, 33], [1, 1], 3),        # uneven split spans
    ([257, 2], [1, 1], 128),        # many empty splits/warps
])
def test_emulated_decomposition_matches_oracle(lengths, queries, splits):
    rng = np.random.default_rng(5)
    b, hq, hkv, d = 2, 4, 2, 24
    tk = max(lengths)
    q = rng.normal(size=(b, hq, 1, d))
    k = rng.normal(size=(b, hkv, max(tk, 1), d)) * 3   # Large scores stress rescaling.
    v = rng.normal(size=k.shape)
    q, k, v = (rounded(a, "float32") for a in (q, k, v))   # Same inputs the oracle sees.
    got = emulate_decode(q[:, :, 0], k, v, lengths, queries, splits)
    want = reference(q, k, v, lengths, queries, "float32", causal=True)
    np.testing.assert_allclose(got[0], want[0][:, :, 0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(got[1], want[1][:, :, 0], rtol=1e-10, atol=1e-10)


# ------------------------------------------------------------- split policy

def test_occupancy_split_policy():
    # Long-prefill model: B=1, 16 heads, 2k keys on 148 SMs -> length-bounded 8.
    assert occupancy_splits(16, 2048) == 8
    # Longer context reaches the SM target: ceil(296/16)=19.
    assert occupancy_splits(16, 8192) == 19
    # Many rows (B=8, 32 heads) already fill the GPU.
    assert occupancy_splits(256, 4096) == 2
    assert occupancy_splits(4096, 4096) == 1
    # Short or empty context never splits below min_keys per split.
    assert occupancy_splits(1, 100) == 1 and occupancy_splits(1, 0) == 1
    # Never above the native limit.
    assert occupancy_splits(1, 10**7) == 128

    class Module:
        @staticmethod
        def multiprocessor_count():
            return 40
    assert occupancy_splits(16, 8192, Module) == 5


# --------------------------------------------------------- cache integration

@pytest.fixture
def decode_env():
    names = ("NEEDLE_CACHE_DECODE", "NEEDLE_CACHE_SPLITS", "NEEDLE_CACHE_PREFILL")
    old = {n: os.environ.get(n) for n in names}
    # Several-query calls here assert the decode labels, so tiled prefill starts off in every test.
    os.environ["NEEDLE_CACHE_PREFILL"] = "baseline"
    yield os.environ
    for n, value in old.items():
        if value is None:
            os.environ.pop(n, None)
        else:
            os.environ[n] = value


def make_cache(device, b, hkv, d, k, v, lengths, layout, precision, quantization=None):
    kwargs = dict(device=device, layout=layout, precision=precision, page_size=7)
    if quantization:
        kwargs.update(quantization=quantization, group_size=min(64, d))
    cache = ndl.KVCache(b, hkv, d, max(lengths) + 9, **kwargs)
    with ndl.no_grad():
        for a, z in [(0, 3), (3, max(lengths))]:
            if z > a:
                cache.append(tensor(k[:, :, a:z], device), tensor(v[:, :, a:z], device),
                             append_lengths=[max(0, min(z, n) - a) for n in lengths])
    return cache


@pytest.mark.parametrize("layout", ["contiguous", "paged"])
@pytest.mark.parametrize("precision", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("shape", [
    (2, 4, 2, 300, 16),     # D < 32: scalar path, PAD 32
    (2, 2, 2, 129, 32),     # vector path, PAD 32, chunk tail
    (1, 16, 16, 1031, 64),  # MHA group size 1
    (2, 4, 4, 70, 80),      # D not a PAD: scalar path, PAD 128
    (2, 8, 2, 517, 128),    # GQA, vector path
    (1, 2, 1, 40, 256),     # PAD 256
])
def test_single_query_decode_matches_oracle(cache_device, decode_env, layout, precision, shape):
    b, hq, hkv, tk, d = shape
    rng = np.random.default_rng(31)
    q = rng.normal(size=(b, hq, 1, d)).astype("float32")
    k = rng.normal(size=(b, hkv, tk, d)).astype("float32")
    v = rng.normal(size=k.shape).astype("float32")
    lengths = [tk if i == 0 else max(0, tk - 37) for i in range(b)]
    queries = [1 if i == 0 else int(lengths[i] > 0) for i in range(b)]
    cache = make_cache(cache_device, b, hkv, d, k, v, lengths, layout, precision)
    expected = reference(q, k, v, lengths, queries, precision)
    try:
        with ndl.no_grad():
            for splits in [1, 3, 16]:
                results = {}
                for mode in ["baseline", "single"]:
                    decode_env["NEEDLE_CACHE_DECODE"] = mode
                    results[mode] = cache.attend(tensor(q, cache_device), query_lengths=queries,
                                                 num_splits=splits, return_lse=True)
                    path = cache.last_attention_path
                    assert path == (cache_device.name if cache_device.name != "cuda" else
                                    "simt-decode" if mode == "single" else "simt")
                    assert_result(results[mode], expected, precision, "simt")
                for a, z in zip(results["baseline"], results["single"]):
                    np.testing.assert_allclose(z.numpy(), a.numpy(), rtol=2e-5, atol=2e-5)
    finally:
        cache.close()


def test_single_query_decode_zero_query_row(cache_device, decode_env):
    rng = np.random.default_rng(41)
    q = rng.normal(size=(2, 2, 1, 64)).astype("float32")
    k = rng.normal(size=(2, 2, 50, 64)).astype("float32")
    v = rng.normal(size=k.shape).astype("float32")
    cache = make_cache(cache_device, 2, 2, 64, k, v, [50, 50], "paged", "bfloat16")
    decode_env["NEEDLE_CACHE_DECODE"] = "single"
    try:
        with ndl.no_grad():
            out, lse = cache.attend(tensor(q, cache_device), query_lengths=[1, 0],
                                    num_splits=4, return_lse=True)
        assert np.all(out.numpy()[1] == 0) and np.all(np.isneginf(lse.numpy()[1]))
        expected = reference(q, k, v, [50, 50], [1, 0], "bfloat16")
        assert_result((out, lse), expected, "bfloat16", "simt")
    finally:
        cache.close()


def test_single_query_decode_falls_back(cache_device, decode_env):
    if cache_device.name != "cuda":
        pytest.skip("path labels are CUDA dispatch decisions")
    rng = np.random.default_rng(51)
    q = rng.normal(size=(1, 2, 3, 64)).astype("float32")
    k = rng.normal(size=(1, 2, 40, 64)).astype("float32")
    v = rng.normal(size=k.shape).astype("float32")
    decode_env["NEEDLE_CACHE_DECODE"] = "single"
    cache = make_cache(cache_device, 1, 2, 64, k, v, [40], "contiguous", "bfloat16")
    try:
        with ndl.no_grad():
            got = cache.attend(tensor(q, cache_device), query_lengths=[3], num_splits=2, return_lse=True)
        assert cache.last_attention_path == "simt-decode-fallback"
        assert_result(got, reference(q, k, v, [40], [3], "bfloat16"), "bfloat16", "simt")
    finally:
        cache.close()
    cache = make_cache(cache_device, 1, 2, 64, k, v, [40], "contiguous", "bfloat16", quantization="int8")
    try:
        with ndl.no_grad():
            cache.attend(tensor(q[:, :, :1], cache_device), query_lengths=[1], num_splits=2)
        assert cache.last_attention_path == "simt-decode-fallback"
    finally:
        cache.close()


def test_occupancy_policy_in_attend(cache_device, decode_env):
    rng = np.random.default_rng(61)
    q = rng.normal(size=(1, 2, 1, 32)).astype("float32")
    k = rng.normal(size=(1, 2, 700, 32)).astype("float32")
    v = rng.normal(size=k.shape).astype("float32")
    cache = make_cache(cache_device, 1, 2, 32, k, v, [700], "contiguous", "float32")
    decode_env["NEEDLE_CACHE_SPLITS"] = "occupancy"
    try:
        with ndl.no_grad():
            got = cache.attend(tensor(q, cache_device), query_lengths=[1], num_splits=1, return_lse=True)
        mod = getattr(cache_device, "mod", None) if cache_device.name == "cuda" else None
        assert cache.last_num_splits == occupancy_splits(2, 700, mod) == 3
        assert_result(got, reference(q, k, v, [700], [1], "float32"), "float32", "simt")
        q3 = rng.normal(size=(1, 2, 2, 32)).astype("float32")
        with ndl.no_grad():
            cache.attend(tensor(q3, cache_device), query_lengths=[2], num_splits=1)
        assert cache.last_num_splits == 1   # Multi-query calls keep the requested count.
    finally:
        cache.close()


def test_invalid_decode_switches(cache_device, decode_env):
    cache = ndl.KVCache(1, 1, 8, 4, device=cache_device)
    try:
        for name, value in [("NEEDLE_CACHE_DECODE", "fast"), ("NEEDLE_CACHE_SPLITS", "auto")]:
            decode_env[name] = value
            with pytest.raises(ValueError, match=name), ndl.no_grad():
                cache.attend(tensor(np.zeros((1, 1, 1, 8)), cache_device), query_lengths=[0])
            decode_env.pop(name)
    finally:
        cache.close()


def test_model_decode_matches_baseline(cache_device, decode_env):
    from needle import nn
    np.random.seed(7)
    model = nn.Transformer(64, 128, 2, num_head=4, dim_head=16, batch_first=True, sequence_len=48,
                           device=cache_device, attention_backend="flash", attention_precision="bfloat16")
    model.eval()
    data = np.random.default_rng(8).normal(size=(2, 48, 64)).astype("float32")
    outputs = {}
    with ndl.no_grad():
        for decode, splits in [("baseline", "requested"), ("single", "requested"), ("single", "occupancy")]:
            decode_env["NEEDLE_CACHE_DECODE"], decode_env["NEEDLE_CACHE_SPLITS"] = decode, splits
            state = model.create_cache(2, layout="paged", precision="bfloat16", page_size=8)
            try:
                pieces = [model.forward_cached(tensor(data[:, :40], cache_device), state, num_splits=4)[0].numpy()]
                for i in range(40, 48):
                    pieces.append(model.forward_cached(tensor(data[:, i:i + 1], cache_device), state,
                                                       num_splits=4)[0].numpy())
            finally:
                state.close()
            outputs[(decode, splits)] = np.concatenate(pieces, axis=1)
    base = outputs[("baseline", "requested")]
    for key, value in outputs.items():
        np.testing.assert_allclose(value, base, rtol=1e-4, atol=1e-4, err_msg=str(key))
