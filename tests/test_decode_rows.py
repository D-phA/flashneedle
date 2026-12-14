"""Row-group single-query decode attention (opt-in NEEDLE_CACHE_DECODE=rows).

NumPy emulation (eight warps striding R*U-key chunks, G lanes per row, per-group normalizer and
accumulator, warp merge, merge kernel) vs the dense oracle; cache checks vs oracle and single;
CUDA reports simt-decode-rows for head dim 32/64/128/256. CUDA cases skip locally.
"""
import numpy as np
import pytest

import needle as ndl
from test_decode_attention import decode_env, make_cache  # noqa: F401
from test_kv_cache import assert_result, cache_device, reference, rounded, tensor  # noqa: F401


def geometry(d, element_bytes):
    """Lanes per row G, rows per warp load R and keys per warp chunk, as in DecodeRowsKernel."""
    g = min(32, d * element_bytes // 16)
    r = 32 // g
    return g, r, r * 8


def emulate_rows(q, k, v, lengths, queries, splits, element_bytes, warps=8):
    b, hq, d = q.shape
    hkv = k.shape[1]
    _, r, chunk = geometry(d, element_bytes)
    scale = 1 / np.sqrt(d)
    out, lse = np.zeros((b, hq, d)), np.full((b, hq), -np.inf)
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
                    m = -np.inf
                    norm, acc = np.zeros(r), np.zeros((r, d))   # per group
                    if queries[batch] > 0:
                        for base in range(begin + w * chunk, end, warps * chunk):
                            keys = np.array([[base + u * r + g for u in range(8)] for g in range(r)])
                            live = keys < end
                            safe = np.where(live, keys, base)
                            score = np.where(live, scale * (k[batch, hk, safe] @ q[batch, h]), -np.inf)
                            nxt = max(m, score.max())
                            alpha = np.exp(m - nxt)
                            weight = np.where(live, np.exp(score - nxt), 0.0)
                            norm = alpha * norm + weight.sum(axis=1)
                            acc = alpha * acc + np.einsum("gu,gud->gd", weight, v[batch, hk, safe])
                            m = nxt
                    warp_state.append((m, norm.sum(), acc.sum(axis=0)))
                top = max(x[0] for x in warp_state)
                total = sum(x[1] * np.exp(x[0] - top) for x in warp_state) if np.isfinite(top) else 0.0
                o = sum(x[2] * np.exp(x[0] - top) for x in warp_state) / total if total > 0 else np.zeros(d)
                partials.append(o)
                stats.append(top + np.log(total) if total > 0 else -np.inf)
            top = max(stats)
            denom = sum(np.exp(x - top) for x in stats) if np.isfinite(top) else 0.0
            if denom > 0:
                out[batch, h] = sum(np.exp(x - top) * p for x, p in zip(stats, partials)) / denom
                lse[batch, h] = top + np.log(denom)
    return out, lse


@pytest.mark.parametrize("d,element_bytes", [(32, 2), (64, 4), (128, 2), (128, 4), (256, 4)])
@pytest.mark.parametrize("lengths,queries,splits", [
    ([300, 0], [1, 1], 4),          # empty sequence
    ([5, 129], [1, 0], 16),         # more splits than keys; zero-query row
    ([513, 127], [1, 1], 1),        # chunk tails
    ([1000, 33], [1, 1], 3),        # uneven split spans
])
def test_emulated_rows_match_oracle(d, element_bytes, lengths, queries, splits):
    rng = np.random.default_rng(9)
    b, hq, hkv = 2, 2, 1
    q = rng.normal(size=(b, hq, 1, d))
    k = rng.normal(size=(b, hkv, max(lengths), d)) * 3
    v = rng.normal(size=k.shape)
    q, k, v = (rounded(a, "float32") for a in (q, k, v))
    got = emulate_rows(q[:, :, 0], k, v, lengths, queries, splits, element_bytes)
    want = reference(q, k, v, lengths, queries, "float32", causal=True)
    np.testing.assert_allclose(got[0], want[0][:, :, 0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(got[1], want[1][:, :, 0], rtol=1e-10, atol=1e-10)


def test_geometry():
    assert geometry(128, 2) == (16, 2, 16) and geometry(128, 4) == (32, 1, 8)
    assert geometry(32, 2) == (4, 8, 64) and geometry(256, 4) == (32, 1, 8)


def expected_path(device, mode, d):
    if device.name != "cuda":
        return device.name
    if mode == "baseline":
        return "simt"
    return "simt-decode-rows" if mode == "rows" and d in (32, 64, 128, 256) else "simt-decode"


@pytest.mark.parametrize("layout", ["contiguous", "paged"])
@pytest.mark.parametrize("precision", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("shape", [
    (2, 2, 2, 300, 32),      # PAD 32: 8 (16-bit) or 4 (FP32) rows per warp load
    (1, 16, 16, 1031, 64),   # MHA
    (2, 8, 2, 517, 128),     # GQA; the measured models' head dimension
    (1, 2, 1, 40, 256),      # PAD 256, a split shorter than one chunk
    (2, 4, 4, 70, 80),       # not a PAD: single runs
])
def test_rows_decode_matches_oracle_and_single(cache_device, decode_env, layout, precision, shape):
    b, hq, hkv, tk, d = shape
    rng = np.random.default_rng(37)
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
                for mode in ["single", "rows"]:
                    decode_env["NEEDLE_CACHE_DECODE"] = mode
                    results[mode] = cache.attend(tensor(q, cache_device), query_lengths=queries,
                                                 num_splits=splits, return_lse=True)
                    assert cache.last_attention_path == expected_path(cache_device, mode, d)
                    assert_result(results[mode], expected, precision, "simt")
                for a, z in zip(results["single"], results["rows"]):
                    np.testing.assert_allclose(z.numpy(), a.numpy(), rtol=2e-5, atol=2e-5)
    finally:
        cache.close()


def test_rows_decode_zero_query_row_and_large_scores(cache_device, decode_env):
    rng = np.random.default_rng(43)
    q = rng.normal(size=(2, 2, 1, 128)).astype("float32") * 2
    k = rng.normal(size=(2, 2, 600, 128)).astype("float32") * 2    # score std 4: stresses rescaling
    v = rng.normal(size=k.shape).astype("float32")
    cache = make_cache(cache_device, 2, 2, 128, k, v, [600, 600], "paged", "bfloat16")
    decode_env["NEEDLE_CACHE_DECODE"] = "rows"
    try:
        with ndl.no_grad():
            out, lse = cache.attend(tensor(q, cache_device), query_lengths=[1, 0], num_splits=4, return_lse=True)
        assert np.all(out.numpy()[1] == 0) and np.all(np.isneginf(lse.numpy()[1]))
        assert np.all(np.isfinite(out.numpy()[0]))
        assert_result((out, lse), reference(q, k, v, [600, 600], [1, 0], "bfloat16"), "bfloat16", "simt")
    finally:
        cache.close()


def test_rows_decode_falls_back(cache_device, decode_env):
    if cache_device.name != "cuda":
        pytest.skip("path labels are CUDA dispatch decisions")
    rng = np.random.default_rng(53)
    q = rng.normal(size=(1, 2, 3, 64)).astype("float32")
    k = rng.normal(size=(1, 2, 40, 64)).astype("float32")
    v = rng.normal(size=k.shape).astype("float32")
    decode_env["NEEDLE_CACHE_DECODE"] = "rows"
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


def test_model_decode_rows_matches_single(cache_device, decode_env):
    from needle import nn
    np.random.seed(11)
    model = nn.Transformer(64, 128, 2, num_head=2, dim_head=32, batch_first=True, sequence_len=48,
                           device=cache_device, attention_backend="flash", attention_precision="bfloat16")
    model.eval()
    data = np.random.default_rng(12).normal(size=(2, 48, 64)).astype("float32")
    outputs = {}
    with ndl.no_grad():
        for decode in ["single", "rows"]:
            decode_env["NEEDLE_CACHE_DECODE"] = decode
            state = model.create_cache(2, layout="paged", precision="bfloat16", page_size=8)
            try:
                pieces = [model.forward_cached(tensor(data[:, :40], cache_device), state, num_splits=4)[0].numpy()]
                for i in range(40, 48):
                    pieces.append(model.forward_cached(tensor(data[:, i:i + 1], cache_device), state,
                                                       num_splits=4)[0].numpy())
            finally:
                state.close()
            outputs[decode] = np.concatenate(pieces, axis=1)
    np.testing.assert_allclose(outputs["rows"], outputs["single"], rtol=1e-4, atol=1e-4)
