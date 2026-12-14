"""Row-group decode attention with each iteration's row loads issued together (NEEDLE_CACHE_DECODE=rows2).

Only load timing changes: a dead row loads its split's last live row and is masked as in rows,
so outputs must equal rows bit for bit, NaN payloads included. Covers PAD 32-256, three precisions,
both layouts, GQA, ragged lengths, non-finite clamp rows, fallbacks and the model. CUDA cases skip locally.
"""
import numpy as np
import pytest

import needle as ndl
from needle import nn
from test_decode_attention import decode_env, make_cache  # noqa: F401
from test_kv_cache import assert_result, cache_device, reference, tensor  # noqa: F401


def bits(array):
    return np.ascontiguousarray(array.numpy(), dtype=np.float32).view(np.uint32)


def attend_both(cache, device, decode_env, q, queries, splits):
    out = {}
    for mode in ["rows", "rows2"]:
        decode_env["NEEDLE_CACHE_DECODE"] = mode
        with ndl.no_grad():
            out[mode] = cache.attend(tensor(q, device), query_lengths=queries, num_splits=splits,
                                     return_lse=True)
        out[mode + "-path"] = cache.last_attention_path
    return out


def assert_same_bits(got):
    for a, b in zip(got["rows"], got["rows2"]):
        np.testing.assert_array_equal(bits(b), bits(a))


@pytest.mark.parametrize("d,label", [(64, "simt-decode-rows2"), (80, "simt-decode")])
def test_switch_label_and_oracle(cache_device, decode_env, d, label):
    rng = np.random.default_rng(71)
    q = rng.normal(size=(2, 4, 1, d)).astype("float32")
    k = rng.normal(size=(2, 2, 90, d)).astype("float32")
    v = rng.normal(size=k.shape).astype("float32")
    cache = make_cache(cache_device, 2, 2, d, k, v, [90, 53], "paged", "bfloat16")
    try:
        got = attend_both(cache, cache_device, decode_env, q, [1, 1], 3)
        assert got["rows2-path"] == (cache_device.name if cache_device.name != "cuda" else label)
        assert_result(got["rows2"], reference(q, k, v, [90, 53], [1, 1], "bfloat16"), "bfloat16", "simt")
        assert_same_bits(got)
    finally:
        cache.close()


def cuda_only(device):
    if device.name != "cuda":
        pytest.skip("native decode kernel")


@pytest.mark.parametrize("layout", ["contiguous", "paged"])
@pytest.mark.parametrize("precision", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("shape", [
    (2, 2, 2, 300, 32),      # PAD 32: 8 (16-bit) or 4 (FP32) rows per warp load
    (1, 16, 16, 1031, 64),   # MHA, chunk tails
    (2, 8, 2, 517, 128),     # GQA; the measured models' head dimension
    (1, 2, 1, 40, 256),      # PAD 256 (32-byte FP32 rows), a split shorter than one chunk
    (8, 4, 4, 70, 64),       # wide-batch-like: most warps idle in each split
])
def test_cuda_rows2_bitwise_equals_rows(cache_device, decode_env, layout, precision, shape):
    cuda_only(cache_device)
    b, hq, hkv, tk, d = shape
    rng = np.random.default_rng(73)
    q = rng.normal(size=(b, hq, 1, d)).astype("float32")
    k = rng.normal(size=(b, hkv, tk, d)).astype("float32") * 2
    v = rng.normal(size=k.shape).astype("float32")
    lengths = [tk if i == 0 else max(0, tk - 37 * i) for i in range(b)]
    queries = [1 if i == 0 else int(lengths[i] > 0) for i in range(b)]
    cache = make_cache(cache_device, b, hkv, d, k, v, lengths, layout, precision)
    expected = reference(q, k, v, lengths, queries, precision)
    try:
        for splits in [1, 3, 4, 16]:
            got = attend_both(cache, cache_device, decode_env, q, queries, splits)
            assert got["rows-path"] == "simt-decode-rows" and got["rows2-path"] == "simt-decode-rows2"
            assert_same_bits(got)
            assert_result(got["rows2"], expected, precision, "simt")
    finally:
        cache.close()


@pytest.mark.parametrize("layout", ["contiguous", "paged"])
def test_cuda_rows2_zero_query_and_more_splits_than_keys(cache_device, decode_env, layout):
    cuda_only(cache_device)
    rng = np.random.default_rng(79)
    q = rng.normal(size=(2, 2, 1, 128)).astype("float32")
    k = rng.normal(size=(2, 2, 129, 128)).astype("float32")
    v = rng.normal(size=k.shape).astype("float32")
    cache = make_cache(cache_device, 2, 2, 128, k, v, [5, 129], layout, "bfloat16")
    try:
        got = attend_both(cache, cache_device, decode_env, q, [1, 0], 16)
        assert_same_bits(got)
        out, lse = got["rows2"]
        assert np.all(out.numpy()[1] == 0) and np.all(np.isneginf(lse.numpy()[1]))
    finally:
        cache.close()


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_cuda_rows2_nonfinite_clamp_rows_match_rows(cache_device, decode_env, precision):
    """Dead rows load their split's last live row; NaN or Inf there must change nothing vs rows."""
    cuda_only(cache_device)
    rng = np.random.default_rng(83)
    b, hq, hkv, tk, d = 1, 4, 4, 300, 64
    q = rng.normal(size=(b, hq, 1, d)).astype("float32")
    k = rng.normal(size=(b, hkv, tk, d)).astype("float32")
    v = rng.normal(size=k.shape).astype("float32")
    for row in (99, 199, 299):          # the last live row of each of 3 splits of 100 keys
        k[0, 1, row, 3] = np.nan        # head 1: a NaN score
        v[0, 2, row, 5] = np.inf        # head 2: an infinite value
        k[0, 3, row, :] = 40.0          # head 3: a dominant score at the clamp target
    cache = make_cache(cache_device, b, hkv, d, k, v, [tk], "contiguous", precision)
    try:
        for splits in [3, 4, 7]:
            got = attend_both(cache, cache_device, decode_env, q, [1], splits)
            assert_same_bits(got)
            # head 0 untouched. head 1 not checked vs NaN: fmaxf merges drop NaN scores, so a NaN
            # key in every split gives zeros under rows and rows2 alike (contract is rows' bits)
            assert np.all(np.isfinite(got["rows2"][0].numpy()[0, 0]))
    finally:
        cache.close()


def test_cuda_rows2_falls_back(cache_device, decode_env):
    cuda_only(cache_device)
    rng = np.random.default_rng(89)
    q = rng.normal(size=(1, 2, 3, 64)).astype("float32")
    k = rng.normal(size=(1, 2, 40, 64)).astype("float32")
    v = rng.normal(size=k.shape).astype("float32")
    decode_env["NEEDLE_CACHE_DECODE"] = "rows2"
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


@pytest.mark.parametrize("layout", ["contiguous", "paged"])
@pytest.mark.parametrize("graph", ["off", "replay"])
def test_model_decode_rows2_equals_rows(cache_device, decode_env, monkeypatch, layout, graph):
    monkeypatch.setenv("NEEDLE_DECODE_GRAPH", graph)
    np.random.seed(97)
    model = nn.Transformer(64, 128, 2, num_head=2, dim_head=32, batch_first=True, sequence_len=48,
                           device=cache_device, attention_backend="flash", attention_precision="bfloat16")
    model.eval()
    data = np.random.default_rng(98).normal(size=(2, 48, 64)).astype("float32")
    outputs, paths = {}, {}
    with ndl.no_grad():
        for decode in ["rows", "rows2"]:
            decode_env["NEEDLE_CACHE_DECODE"] = decode
            state = model.create_cache(2, layout=layout, precision="bfloat16", page_size=8)
            try:
                pieces = [model.forward_cached(tensor(data[:, :40], cache_device), state, num_splits=4)[0].numpy()]
                for i in range(40, 48):
                    pieces.append(model.forward_cached(tensor(data[:, i:i + 1], cache_device), state,
                                                       num_splits=4)[0].numpy())
                paths[decode] = [layer.last_attention_path for layer in state.layers]
            finally:
                state.close()
            outputs[decode] = np.concatenate(pieces, axis=1)
    if cache_device.name == "cuda":
        assert paths["rows2"] == ["simt-decode-rows2"] * 2 and paths["rows"] == ["simt-decode-rows"] * 2
    np.testing.assert_array_equal(outputs["rows2"].view(np.uint32), outputs["rows"].view(np.uint32))
