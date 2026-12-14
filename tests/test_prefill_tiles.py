"""Tiled prompt attention for the KV cache (NEEDLE_CACHE_PREFILL=tiled).

NumPy emulation of the tile kernel (64-row query tiles, 64-key tiles up to the causal limit,
online softmax, per-split O/LSE then merge) vs the dense oracle; cache checks vs oracle and SIMT
baseline over lengths, tails, layouts, precisions, splits; CUDA reports simt-prefill for head
dim <= 128, fallback otherwise or for INT8. CUDA cases skip locally.
"""
import numpy as np
import pytest

import needle as ndl
from test_decode_attention import decode_env, make_cache  # noqa: F401
from test_kv_cache import assert_result, cache_device, reference, rounded, tensor  # noqa: F401

BR = BC = 64


def emulate_tiles(q, k, v, lengths, queries, splits, causal=True):
    b, hq, tq_max, d = q.shape
    hkv = k.shape[1]
    scale = 1 / np.sqrt(d)
    partial = np.zeros((splits, b, hq, tq_max, d))
    stats = np.full((splits, b, hq, tq_max), -np.inf)
    for batch in range(b):
        tk, tq = lengths[batch], queries[batch]
        span = (tk + splits - 1) // splits
        for h in range(hq):
            hk = h // (hq // hkv)
            for s in range(splits):
                begin, end = s * span, min(tk, s * span + span)
                for first in range(0, tq_max, BR):
                    last = min(first + BR, tq) - 1
                    limit = begin if last < first else min(end, tk - tq + last + 1 if causal else tk)
                    rows = np.arange(first, min(first + BR, tq_max))
                    m = np.full(len(rows), -np.inf)
                    l = np.zeros(len(rows))
                    o = np.zeros((len(rows), d))
                    for start in range(begin, limit, BC):
                        keys = np.arange(start, min(start + BC, limit))
                        score = scale * (q[batch, h, rows] @ k[batch, hk, keys].T)
                        allowed = (rows[:, None] < tq) & ((not causal) | (keys[None, :] <= tk - tq + rows[:, None]))
                        score = np.where(allowed, score, -np.inf)
                        nxt = np.maximum(m, score.max(axis=1))
                        alpha = np.where(nxt == -np.inf, 1.0, np.exp(m - np.where(nxt == -np.inf, 0, nxt)))
                        weight = np.where(allowed, np.exp(score - np.where(nxt == -np.inf, 0, nxt)[:, None]), 0.0)
                        l = alpha * l + weight.sum(axis=1)
                        o = alpha[:, None] * o + weight @ v[batch, hk, keys]
                        m = nxt
                    good = l > 0
                    partial[s, batch, h, rows[good]] = o[good] / l[good, None]
                    stats[s, batch, h, rows[good]] = m[good] + np.log(l[good])
    top = stats.max(axis=0)
    safe = np.where(np.isfinite(top), top, 0)
    weights = np.where(np.isfinite(top), np.exp(stats - safe), 0.0)
    denom = weights.sum(axis=0)
    out = np.where(denom[..., None] > 0, (weights[..., None] * partial).sum(axis=0) /
                   np.where(denom > 0, denom, 1)[..., None], 0.0)
    lse = np.where(denom > 0, safe + np.log(np.where(denom > 0, denom, 1)), -np.inf)
    return out, lse


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("lengths,queries,tq,splits", [
    ([200, 0], [130, 0], 130, 4),         # empty sequence; two query tiles and a tail
    ([70, 129], [70, 0], 70, 16),         # more splits than some spans; zero-query row
    ([300, 90], [64, 31], 64, 1),         # one exact tile; a shorter second row
    ([1000, 66], [129, 65], 129, 3),      # key-tile tails and uneven split spans
])
def test_emulated_tiles_match_oracle(causal, lengths, queries, tq, splits):
    rng = np.random.default_rng(5)
    b, hq, hkv, d = 2, 2, 1, 24
    q = rounded(rng.normal(size=(b, hq, tq, d)), "float32")
    k = rounded(rng.normal(size=(b, hkv, max(lengths), d)) * 2, "float32")
    v = rounded(rng.normal(size=k.shape), "float32")
    got = emulate_tiles(q, k, v, lengths, queries, splits, causal)
    want = reference(q, k, v, lengths, queries, "float32", causal=causal)
    np.testing.assert_allclose(got[0], want[0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(got[1], want[1], rtol=1e-10, atol=1e-10)


def expected_path(device, mode, tq, d, quantized=False):
    if device.name != "cuda":
        return device.name
    if mode == "baseline" or tq == 1:
        return "simt-decode" if tq == 1 and not quantized else "simt-decode-fallback"
    return "simt-prefill" if d <= 128 and not quantized else "simt-prefill-fallback"


@pytest.mark.parametrize("layout", ["contiguous", "paged"])
@pytest.mark.parametrize("precision", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("shape", [
    (2, 2, 2, 150, 130, 32),    # D < 64: PAD 64; two query tiles and a tail
    (1, 4, 4, 200, 64, 64),     # one exact query tile after 136 cached keys
    (2, 8, 2, 300, 77, 128),    # GQA; the measured models' head dimension
    (2, 4, 4, 90, 90, 72),      # D not a multiple of the 16-column chunk
    (1, 2, 1, 40, 5, 256),      # D > 128: the SIMT baseline runs
])
def test_tiled_prefill_matches_oracle_and_baseline(cache_device, decode_env, layout, precision, shape):
    b, hq, hkv, tk, tq, d = shape
    rng = np.random.default_rng(61)
    q = rng.normal(size=(b, hq, tq, d)).astype("float32")
    k = rng.normal(size=(b, hkv, tk, d)).astype("float32")
    v = rng.normal(size=k.shape).astype("float32")
    lengths = [tk if i == 0 else tk - 23 for i in range(b)]
    queries = [tq if i == 0 else max(0, min(tq - 17, lengths[i])) for i in range(b)]
    cache = make_cache(cache_device, b, hkv, d, k, v, lengths, layout, precision)
    expected = reference(q, k, v, lengths, queries, precision)
    try:
        with ndl.no_grad():
            for splits in [1, 3, 16]:
                results = {}
                for mode in ["baseline", "tiled"]:
                    decode_env["NEEDLE_CACHE_PREFILL"] = mode
                    results[mode] = cache.attend(tensor(q, cache_device), query_lengths=queries,
                                                 num_splits=splits, return_lse=True)
                    assert cache.last_attention_path == expected_path(cache_device, mode, tq, d)
                    assert_result(results[mode], expected, precision, "simt")
                for a, z in zip(results["baseline"], results["tiled"]):
                    np.testing.assert_allclose(z.numpy(), a.numpy(), rtol=2e-5, atol=2e-5)
    finally:
        cache.close()


def test_tiled_prefill_non_causal_and_large_scores(cache_device, decode_env):
    rng = np.random.default_rng(67)
    q = rng.normal(size=(2, 2, 70, 128)).astype("float32") * 2
    k = rng.normal(size=(2, 2, 300, 128)).astype("float32") * 2    # score std 4: stresses rescaling
    v = rng.normal(size=k.shape).astype("float32")
    cache = make_cache(cache_device, 2, 2, 128, k, v, [300, 250], "paged", "bfloat16")
    decode_env["NEEDLE_CACHE_PREFILL"] = "tiled"
    try:
        with ndl.no_grad():
            for causal in [True, False]:
                got = cache.attend(tensor(q, cache_device), query_lengths=[70, 0], causal=causal,
                                   num_splits=4, return_lse=True)
                out, lse = (x.numpy() for x in got)
                assert np.all(out[1] == 0) and np.all(np.isneginf(lse[1]))
                assert np.all(np.isfinite(out[0]))
                assert_result(got, reference(q, k, v, [300, 250], [70, 0], "bfloat16", causal=causal),
                              "bfloat16", "simt")
    finally:
        cache.close()


def test_tiled_prefill_labels(cache_device, decode_env):
    if cache_device.name != "cuda":
        pytest.skip("path labels are CUDA dispatch decisions")
    rng = np.random.default_rng(71)
    q = rng.normal(size=(1, 2, 3, 64)).astype("float32")
    k = rng.normal(size=(1, 2, 40, 64)).astype("float32")
    v = rng.normal(size=k.shape).astype("float32")
    decode_env["NEEDLE_CACHE_PREFILL"] = "tiled"
    decode_env["NEEDLE_CACHE_DECODE"] = "single"
    cache = make_cache(cache_device, 1, 2, 64, k, v, [40], "contiguous", "bfloat16")
    try:
        with ndl.no_grad():
            got = cache.attend(tensor(q, cache_device), query_lengths=[3], num_splits=2, return_lse=True)
            assert cache.last_attention_path == "simt-prefill"
            assert_result(got, reference(q, k, v, [40], [3], "bfloat16"), "bfloat16", "simt")
            cache.attend(tensor(q[:, :, :1], cache_device), query_lengths=[1], num_splits=2)
            assert cache.last_attention_path == "simt-decode"
    finally:
        cache.close()
    cache = make_cache(cache_device, 1, 2, 64, k, v, [40], "contiguous", "bfloat16", quantization="int8")
    try:
        with ndl.no_grad():
            cache.attend(tensor(q, cache_device), query_lengths=[3], num_splits=2)
        assert cache.last_attention_path == "simt-prefill-fallback"
    finally:
        cache.close()


def test_invalid_prefill_mode(cache_device, decode_env):
    cache = ndl.KVCache(1, 1, 8, 8, device=cache_device)
    decode_env["NEEDLE_CACHE_PREFILL"] = "fast"
    try:
        with ndl.no_grad(), pytest.raises(ValueError, match="NEEDLE_CACHE_PREFILL"):
            cache.attend(tensor(np.zeros((1, 1, 2, 8)), cache_device), query_lengths=[0])
    finally:
        cache.close()


# bf16 cache needs a loose bound: layer 1's output is re-rounded to bf16 (2^-8 step) as layer 2's
# k/v, so a summation-order fp32 difference near a boundary flips an element (~1e-3 at the output,
# vs 2e-5 cache-level). fp32 cache isn't re-rounded, so its bound stays tight.
@pytest.mark.parametrize("precision,bound", [("float32", 1e-4), ("bfloat16", 5e-3)])
@pytest.mark.parametrize("dim_head", [32, 128])
def test_model_prefill_tiled_matches_baseline(cache_device, decode_env, dim_head, precision, bound):
    from needle import nn
    np.random.seed(13)
    model = nn.Transformer(64, 128, 2, num_head=2, dim_head=dim_head, batch_first=True, sequence_len=160,
                           device=cache_device, attention_backend="flash", attention_precision=precision)
    model.eval()
    data = np.random.default_rng(14).normal(size=(2, 150, 64)).astype("float32")
    outputs = {}
    with ndl.no_grad():
        for mode in ["baseline", "tiled"]:
            decode_env["NEEDLE_CACHE_PREFILL"] = mode
            state = model.create_cache(2, layout="paged", precision=precision, page_size=8)
            try:
                pieces = [model.forward_cached(tensor(data[:, :140], cache_device), state,
                                               append_lengths=[140, 97], num_splits=4)[0].numpy()]
                for i in range(140, 150):
                    pieces.append(model.forward_cached(tensor(data[:, i:i + 1], cache_device), state,
                                                       num_splits=4)[0].numpy())
            finally:
                state.close()
            outputs[mode] = np.concatenate(pieces, axis=1)
    np.testing.assert_allclose(outputs["tiled"], outputs["baseline"], rtol=bound, atol=bound)
