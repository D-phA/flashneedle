"""Decode-graph replay (NEEDLE_DECODE_GRAPH=replay).

Host: every CUDA launch passes NeedleStream() so capture records it (only the staged upload uses
stream 0), switch/key/eligibility rules, parameter staleness. CUDA (skips without a GPU):
replayed steps equal eager bit for bit across layouts, page boundaries, resets, weight changes and
the poisoned allocator; warm replay allocates nothing; releasing the cache frees the graph pool.
"""
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import needle as ndl
from needle import decode_graph, nn

ROOT = Path(__file__).resolve().parents[1]
SOURCES = sorted([*ROOT.glob("src/*.cu"), *ROOT.glob("src/*.cuh"), *ROOT.glob("src/*.h")])


# ---------------------------------------------------------------- host checks

def test_every_launch_passes_needle_stream():
    launches = []
    for path in SOURCES:
        text = path.read_text()
        for match in re.finditer(r"<<<(.*?)>>>", text, re.S):
            line = text.count("\n", 0, match.start()) + 1
            launches.append((path.name, line, " ".join(match.group(1).split())))
    assert len(launches) >= 40
    missing = [item for item in launches if not item[2].endswith("NeedleStream()")]
    assert not missing, missing


def test_only_the_staged_upload_uses_the_legacy_stream():
    legacy = []
    for path in SOURCES:
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(r"cuda(Memcpy|Memset)Async\(|cudaEventRecord\(", line) and \
                    re.search(r",\s*0\s*\)\s*\)", line):
                legacy.append((path.name, line.strip()))
    assert legacy == [("cuda_runtime.cuh", "Check(cudaMemcpyAsync(dst, staging.host, bytes, cudaMemcpyHostToDevice, 0));"),
                      ("cuda_runtime.cuh", "Check(cudaEventRecord(staging.done, 0));")]
    runtime = (ROOT / "src" / "cuda_runtime.cuh").read_text()
    assert 'throw std::runtime_error("host-to-device upload during decode-graph capture")' in runtime


def test_tests_expecting_a_replayed_step_pin_a_pooled_runtime():
    """native validation runs the suite under the direct allocator (so memcheck sees every
    buffer), where replay is refused; tests expecting replay must pin the caching runtime"""
    expects = re.compile(r'last_decode_path\s*==\s*\(?\s*"graph"')
    found = []
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        text = path.read_text()
        if expects.search(text):
            found.append(path.name)
            assert 'set_runtime("caching"' in text, f"{path.name} expects a replayed step without pinning the runtime"
    assert {"test_decode_graph.py", "test_grouped_qkv.py", "test_skinny_ctas.py"} <= set(found)


def test_mode_switch(monkeypatch):
    monkeypatch.delenv("NEEDLE_DECODE_GRAPH", raising=False)
    assert decode_graph.mode() == "replay"          # the default
    monkeypatch.setenv("NEEDLE_DECODE_GRAPH", "off")
    assert decode_graph.mode() == "off"
    monkeypatch.setenv("NEEDLE_DECODE_GRAPH", "on")
    with pytest.raises(ValueError, match="off or replay"):
        decode_graph.mode()


def fake_step(layers=2, allocator="caching", binding=True, quantization=None, broken=False):
    mod = SimpleNamespace(runtime_modes=lambda: (allocator, "async"))
    if binding:
        mod.CapturedGraph = object
    x = SimpleNamespace(shape=(2, 1, 8), device=SimpleNamespace(name="cuda", mod=mod))
    cache = SimpleNamespace(broken=broken, layers=[native_layer(quantization) for _ in range(layers)])
    return x, cache


def native_layer(quantization=None):
    """A KVCache-typed layer without native state: eligibility reads only its type and quantization."""
    layer = object.__new__(ndl.KVCache)
    layer.quantization = quantization
    return layer


class ForwardingLayer:
    """Like the INT8 oracle in test_kv_quantization_native.py: forwards every attribute."""
    def __init__(self, cache): self.cache = cache
    def __getattr__(self, name): return getattr(self.cache, name)


class SubclassLayer(ndl.KVCache):
    pass


def test_eligibility(monkeypatch):
    monkeypatch.delenv("NEEDLE_CACHE_SPLITS", raising=False)
    x, cache = fake_step()
    assert decode_graph.eligible(None, cache, x, [1, 1], 1)
    assert decode_graph.eligible(None, cache, x, [1, 1], 4)
    assert not decode_graph.eligible(None, cache, x, [1, 0], 1)      # uneven append
    assert not decode_graph.eligible(None, cache, x, [1, 1], 0)      # length-dependent heuristic
    many = SimpleNamespace(shape=(2, 3, 8), device=x.device)
    assert not decode_graph.eligible(None, cache, many, [1, 1], 1)   # several tokens
    assert not decode_graph.eligible(None, *reversed(fake_step(broken=True)), [1, 1], 1)
    assert not decode_graph.eligible(None, *reversed(fake_step(allocator="direct")), [1, 1], 1)
    assert not decode_graph.eligible(None, *reversed(fake_step(quantization="int8")), [1, 1], 1)
    assert not decode_graph.eligible(None, *reversed(fake_step(layers=65)), [1, 1], 1)
    # A wrapper that forwards `quantization` (None) must not look eligible.
    wrapped = SimpleNamespace(broken=False, layers=[ForwardingLayer(native_layer()), native_layer()])
    assert not decode_graph.eligible(None, wrapped, x, [1, 1], 1)
    subclass = object.__new__(SubclassLayer)
    subclass.quantization = None
    assert not decode_graph.eligible(None, SimpleNamespace(broken=False, layers=[subclass]), x, [1, 1], 1)
    assert decode_graph.eligible(None, *reversed(fake_step(layers=64)), [1, 1], 1)
    monkeypatch.setenv("NEEDLE_CACHE_SPLITS", "occupancy")          # length-dependent splits
    assert not decode_graph.eligible(None, cache, x, [1, 1], 4)
    cpu = SimpleNamespace(shape=(2, 1, 8), device=SimpleNamespace(name="cpu"))
    assert not decode_graph.eligible(None, cache, cpu, [1, 1], 1)
    with pytest.raises(RuntimeError, match="rebuild"):
        decode_graph.eligible(None, *reversed(fake_step(binding=False)), [1, 1], 1)


def test_graph_key_tracks_every_switch(monkeypatch):
    x, _ = fake_step()
    for name in decode_graph.KEY_ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)
    base = decode_graph.graph_key(x, ["simt", "simt"], 4)
    assert base == decode_graph.graph_key(x, ["simt", "simt"], 4)
    assert base != decode_graph.graph_key(x, ["simt", "wmma"], 4)
    assert base != decode_graph.graph_key(x, ["simt", "simt"], 2)
    for name in decode_graph.KEY_ENVIRONMENT:
        monkeypatch.setenv(name, "changed")
        assert decode_graph.graph_key(x, ["simt", "simt"], 4) != base, name
        monkeypatch.delenv(name)
    poison, _ = fake_step(allocator="caching-poison")
    assert decode_graph.graph_key(poison, ["simt", "simt"], 4) != base


def small_model(device, batch_first=True):
    np.random.seed(11)
    model = nn.Transformer(16, 32, 2, num_head=2, dim_head=8, batch_first=batch_first,
                           sequence_len=24, device=device, attention_backend="flash")
    model.eval()
    return model


def test_parameter_staleness():
    model = small_model(ndl.cpu())
    graph = decode_graph.DecodeGraph.__new__(decode_graph.DecodeGraph)
    graph.slots = decode_graph._parameter_slots(model)
    assert len(graph.slots) == len(model.parameters())
    assert graph.current()
    linear = model.layers.modules[0].linear1
    old = linear.weight.cached_data
    linear.weight.data = ndl.Tensor(np.zeros(linear.weight.shape, "float32"), device=ndl.cpu())
    assert not graph.current()                               # data replaced in place
    linear.weight.cached_data = old
    assert graph.current()
    original = linear.bias
    linear.bias = nn.Parameter(ndl.Tensor(np.zeros(linear.bias.shape, "float32"), device=ndl.cpu()))
    assert not graph.current()                               # attribute replaced
    linear.bias = original
    assert graph.current()


def test_cpu_model_runs_eagerly_under_replay(monkeypatch):
    device = ndl.cpu()
    model = small_model(device)
    data = np.random.default_rng(5).normal(size=(2, 8, 16)).astype("float32")
    results = {}
    with ndl.no_grad():
        for value in ("off", "replay"):
            monkeypatch.setenv("NEEDLE_DECODE_GRAPH", value)
            cache = model.create_cache(2)
            try:
                pieces = [model.forward_cached(ndl.Tensor(data[:, :4], device=device), cache)[0].numpy()]
                for i in range(4, 8):
                    pieces.append(model.forward_cached(ndl.Tensor(data[:, i:i + 1], device=device), cache)[0].numpy())
                    assert cache.last_decode_path == "eager" and cache.decode_graphs == {}
            finally:
                cache.close()
            results[value] = np.concatenate(pieces, axis=1)
    np.testing.assert_array_equal(results["replay"], results["off"])


def test_failed_capture_runs_eagerly_once(monkeypatch):
    """A capture that raises marks its configuration FAILED: a warning, then eager steps that
    match `off` exactly, and no second capture attempt for the same key."""
    device = ndl.cpu()
    model = small_model(device)
    data = np.random.default_rng(6).normal(size=(2, 8, 16)).astype("float32")
    attempts = []

    class Refused:
        def __init__(self, *args):
            attempts.append(args)
            raise RuntimeError("operation not permitted when stream is capturing")

    monkeypatch.setattr(decode_graph, "eligible", lambda model, cache, x, lengths, splits: x.shape[1] == 1)
    monkeypatch.setattr(decode_graph, "graph_key", lambda x, kernels, splits: (tuple(x.shape), splits))
    monkeypatch.setattr(decode_graph, "DecodeGraph", Refused)
    results = {}
    with ndl.no_grad():
        for value in ("off", "replay"):
            monkeypatch.setenv("NEEDLE_DECODE_GRAPH", value)
            cache = model.create_cache(2)
            try:
                pieces = [model.forward_cached(ndl.Tensor(data[:, :4], device=device), cache)[0].numpy()]
                for i in range(4, 8):
                    if value == "replay" and i == 4:
                        with pytest.warns(RuntimeWarning, match="capture failed; running eagerly"):
                            out = model.forward_cached(ndl.Tensor(data[:, i:i + 1], device=device), cache)[0]
                    else:
                        out = model.forward_cached(ndl.Tensor(data[:, i:i + 1], device=device), cache)[0]
                    pieces.append(out.numpy())
                    assert cache.last_decode_path == "eager"
                if value == "replay":
                    assert list(cache.decode_graphs.values()) == [decode_graph.FAILED]
                    assert "stream is capturing" in cache.decode_graph_error
            finally:
                cache.close()                     # releasing a FAILED marker is a no-op
            results[value] = np.concatenate(pieces, axis=1)
    assert len(attempts) == 1                     # four replay steps, one capture attempt
    np.testing.assert_array_equal(results["replay"], results["off"])


# ---------------------------------------------------------------- CUDA checks

ROW_LAYERNORM_STACK = {"NEEDLE_CUDA_MATMUL": "skinny", "NEEDLE_CACHE_WORKSPACE": "reuse",
             "NEEDLE_LAYER_NORM": "shared", "NEEDLE_LAYER_NORM_KERNEL": "row"}
BATCH, WIDTH, TOKENS, PREFILL, PAGE = 2, 64, 30, 5, 8


@pytest.fixture
def cuda(monkeypatch):
    device = ndl.cuda()
    if not device.enabled():
        if os.environ.get("NEEDLE_REQUIRE_CUDA") == "1":
            pytest.fail("CUDA decode-graph validation required")
        pytest.skip("CUDA unavailable")
    before = device.mod.runtime_modes()
    for name in (*decode_graph.KEY_ENVIRONMENT, "NEEDLE_DECODE_GRAPH"):
        monkeypatch.delenv(name, raising=False)
    device.mod.set_runtime("caching", "async")
    yield device
    device.mod.set_runtime(*before)


def cuda_model(device, batch_first=True):
    np.random.seed(11)
    model = nn.Transformer(WIDTH, 128, 2, num_head=4, dim_head=16, batch_first=batch_first,
                           sequence_len=40, device=device, attention_backend="flash",
                           attention_precision="bfloat16")
    model.eval()
    return model


def cuda_data(seed=12):
    return np.random.default_rng(seed).normal(size=(BATCH, TOKENS, WIDTH)).astype("float32")


def decode(device, model, data, monkeypatch, *, layout, mode, splits=4, kernel=None, modes=None,
           batch_first=True, close=True, on_step=None):
    """Prefill eagerly, then decode one token per row. `modes` overrides the switch per step.
    Returns (outputs [B, T, C], decode paths, cache)."""
    monkeypatch.setenv("NEEDLE_DECODE_GRAPH", mode)
    cache = model.create_cache(BATCH, layout=layout, precision="bfloat16", page_size=PAGE)
    shaped = lambda a: ndl.Tensor(a if batch_first else a.transpose(1, 0, 2), device=device,
                                  requires_grad=False)
    unshaped = lambda a: a if batch_first else a.transpose(1, 0, 2)
    paths = []
    try:
        with ndl.no_grad():
            out = model.forward_cached(shaped(data[:, :PREFILL]), cache, num_splits=splits, kernel=kernel)[0]
            pieces = [unshaped(out.numpy())]
            assert cache.last_decode_path == "eager"
            for step, i in enumerate(range(PREFILL, data.shape[1])):
                if modes is not None:
                    monkeypatch.setenv("NEEDLE_DECODE_GRAPH", modes[step])
                if on_step is not None:
                    on_step(step, model, cache)
                out = model.forward_cached(shaped(data[:, i:i + 1]), cache, num_splits=splits, kernel=kernel)[0]
                pieces.append(unshaped(out.numpy()))
                paths.append(cache.last_decode_path)
    finally:
        if close:
            cache.close()
    return np.concatenate(pieces, axis=1), paths, cache


@pytest.mark.parametrize("layout", ["contiguous", "paged"])
@pytest.mark.parametrize("stack", ["defaults", "row_layernorm"])
@pytest.mark.parametrize("splits", [1, 4])
def test_cuda_replay_matches_eager(cuda, monkeypatch, layout, stack, splits):
    for name, value in (ROW_LAYERNORM_STACK.items() if stack == "row_layernorm" else ()):
        monkeypatch.setenv(name, value)
    model, data = cuda_model(cuda), cuda_data()
    eager, eager_paths, _ = decode(cuda, model, data, monkeypatch, layout=layout, mode="off", splits=splits)
    captures = cuda.mod.runtime_stats()["graph_captures"]
    replay, paths, cache = decode(cuda, model, data, monkeypatch, layout=layout, mode="replay",
                                  splits=splits, close=False)
    try:
        assert set(eager_paths) == {"eager"} and set(paths) == {"graph"}
        assert len(cache.decode_graphs) == 1
        graph = next(iter(cache.decode_graphs.values()))
        assert graph.capture_count == 1 and graph.nodes > 10
        assert cuda.mod.runtime_stats()["graph_captures"] == captures + 1
        np.testing.assert_array_equal(replay, eager)
        assert cache.lengths == (TOKENS, TOKENS)
    finally:
        cache.close()
    assert cache.decode_graphs == {} and not graph.graph.captured


@pytest.mark.parametrize("layout", ["contiguous", "paged"])
def test_cuda_replay_interleaves_with_eager_steps(cuda, monkeypatch, layout):
    """Host and device state agree after replays: eager steps read what replays wrote."""
    model, data = cuda_model(cuda), cuda_data()
    eager, _, _ = decode(cuda, model, data, monkeypatch, layout=layout, mode="off")
    modes = (["replay"] * 6 + ["off"] * 4 + ["replay"] * 6 + ["off"] * 3)
    modes += ["replay"] * (TOKENS - PREFILL - len(modes))
    mixed, paths, _ = decode(cuda, model, data, monkeypatch, layout=layout, mode="off", modes=modes)
    assert paths == ["graph" if m == "replay" else "eager" for m in modes]
    np.testing.assert_array_equal(mixed, eager)


@pytest.mark.parametrize("layout", ["contiguous", "paged"])
def test_cuda_replay_after_reset_and_reuse(cuda, monkeypatch, layout):
    model, first, second = cuda_model(cuda), cuda_data(12), cuda_data(13)
    expected = [decode(cuda, model, d, monkeypatch, layout=layout, mode="off")[0] for d in (first, second)]
    monkeypatch.setenv("NEEDLE_DECODE_GRAPH", "replay")
    cache = model.create_cache(BATCH, layout=layout, precision="bfloat16", page_size=PAGE)
    tensor = lambda a: ndl.Tensor(a, device=cuda, requires_grad=False)
    try:
        with ndl.no_grad():
            for data, want in zip((first, second), expected):
                cache.reset()
                pieces = [model.forward_cached(tensor(data[:, :PREFILL]), cache, num_splits=4)[0].numpy()]
                for i in range(PREFILL, TOKENS):
                    pieces.append(model.forward_cached(tensor(data[:, i:i + 1]), cache, num_splits=4)[0].numpy())
                    assert cache.last_decode_path == "graph"
                np.testing.assert_array_equal(np.concatenate(pieces, axis=1), want)
            graph = next(iter(cache.decode_graphs.values()))
            assert len(cache.decode_graphs) == 1 and graph.capture_count == 1
    finally:
        cache.close()


def test_cuda_replay_outputs_stay_valid(cuda, monkeypatch):
    monkeypatch.setenv("NEEDLE_DECODE_GRAPH", "replay")
    model, data = cuda_model(cuda), cuda_data()
    cache = model.create_cache(BATCH, layout="paged", precision="bfloat16", page_size=PAGE)
    tensor = lambda a: ndl.Tensor(a, device=cuda, requires_grad=False)
    held, seen = [], []
    try:
        with ndl.no_grad():
            model.forward_cached(tensor(data[:, :PREFILL]), cache, num_splits=4)
            for i in range(PREFILL, TOKENS):
                out = model.forward_cached(tensor(data[:, i:i + 1]), cache, num_splits=4)[0]
                held.append(out)
                seen.append(out.numpy().copy())
        for out, value in zip(held, seen):
            np.testing.assert_array_equal(out.numpy(), value)
        assert not np.array_equal(seen[0], seen[-1])
    finally:
        cache.close()


@pytest.mark.parametrize("change", ["data", "attribute"])
def test_cuda_weight_change_recaptures(cuda, monkeypatch, change):
    model, data = cuda_model(cuda), cuda_data()
    linear = model.layers.modules[1].linear1
    original = linear.weight
    replacement = np.random.default_rng(3).normal(size=linear.weight.shape).astype("float32") * 0.1

    def mutate(step, m, cache):
        if step == 7:
            new = ndl.Tensor(replacement, device=cuda, requires_grad=False)
            if change == "data":
                linear.weight.data = new
            else:
                linear.weight = nn.Parameter(new)

    def restore():
        linear.weight = original
        linear.weight.data = ndl.Tensor(saved, device=cuda, requires_grad=False)

    saved = original.numpy().copy()
    eager, _, _ = decode(cuda, model, data, monkeypatch, layout="paged", mode="off", on_step=mutate)
    restore()
    replay, paths, cache = decode(cuda, model, data, monkeypatch, layout="paged", mode="replay",
                                  on_step=mutate, close=False)
    try:
        assert set(paths) == {"graph"}
        assert len(cache.decode_graphs) == 1      # the stale graph was replaced, not kept
        np.testing.assert_array_equal(replay, eager)
    finally:
        cache.close()
        restore()


def test_cuda_sequence_first_and_wmma(cuda, monkeypatch):
    model, data = cuda_model(cuda, batch_first=False), cuda_data()
    for kernel in (None, "wmma"):
        try:
            eager, _, _ = decode(cuda, model, data, monkeypatch, layout="paged", mode="off",
                                 kernel=kernel, batch_first=False)
        except ValueError as error:   # bf16 wmma needs sm80+; a colab t4 (sm75) can't run it
            if kernel == "wmma" and "does not support requested WMMA" in str(error):
                continue
            raise
        replay, paths, _ = decode(cuda, model, data, monkeypatch, layout="paged", mode="replay",
                                  kernel=kernel, batch_first=False)
        assert set(paths) == {"graph"}
        np.testing.assert_array_equal(replay, eager)


def test_cuda_replay_under_poisoned_pool(cuda, monkeypatch):
    model, data = cuda_model(cuda), cuda_data()
    for name, value in ROW_LAYERNORM_STACK.items():
        monkeypatch.setenv(name, value)
    eager, _, _ = decode(cuda, model, data, monkeypatch, layout="paged", mode="off")
    cuda.mod.set_runtime("caching-poison", "async")
    replay, paths, _ = decode(cuda, model, data, monkeypatch, layout="paged", mode="replay")
    assert set(paths) == {"graph"}
    np.testing.assert_array_equal(replay, eager)


@pytest.mark.parametrize("layout", ["contiguous", "paged"])
def test_cuda_warm_replay_step_allocates_and_uploads_nothing(cuda, monkeypatch, layout):
    """A warm replayed step makes no device allocation; its only uploads are a new page's tables.

    Each layer's cache keeps its own page table, so a page crossing uploads one table per layer
    (2 for this 2-layer model)."""
    monkeypatch.setenv("NEEDLE_DECODE_GRAPH", "replay")
    model, data = cuda_model(cuda), cuda_data()
    cache = model.create_cache(BATCH, layout=layout, precision="bfloat16", page_size=PAGE)
    tensor = lambda a: ndl.Tensor(a, device=cuda, requires_grad=False)
    try:
        with ndl.no_grad():
            model.forward_cached(tensor(data[:, :PREFILL]), cache, num_splits=4)
            for i in range(PREFILL, PREFILL + 3):
                model.forward_cached(tensor(data[:, i:i + 1]), cache, num_splits=4)[0].numpy()
            for i in range(PREFILL + 3, TOKENS):
                token, old = tensor(data[:, i:i + 1]), cache.lengths[0]
                cuda.synchronize(); cuda.mod.runtime_reset_counters()
                out = model.forward_cached(token, cache, num_splits=4)[0]
                stats = cuda.mod.runtime_stats()
                new_page = layout == "paged" and old % PAGE == 0
                assert cache.last_decode_path == "graph"
                assert stats["device_mallocs"] == 0 and stats["device_frees"] == 0, (i, stats)
                assert stats["sync_uploads"] == 0, (i, stats)
                assert stats["async_uploads"] == int(new_page) * len(cache.layers), (i, stats)
                out.numpy()
                del out, token                   # one output block live per step, as in warm-up
    finally:
        cache.close()


def test_cuda_ineligible_steps_run_eagerly(cuda, monkeypatch):
    model, data = cuda_model(cuda), cuda_data()
    tensor = lambda a: ndl.Tensor(a, device=cuda, requires_grad=False)
    monkeypatch.setenv("NEEDLE_DECODE_GRAPH", "replay")

    def check(mode=None, **kwargs):
        cache = model.create_cache(BATCH, layout="paged", precision="bfloat16", page_size=PAGE)
        try:
            with ndl.no_grad():
                model.forward_cached(tensor(data[:, :PREFILL]), cache, num_splits=4)
                assert cache.last_decode_path == "eager"
                out = model.forward_cached(tensor(data[:, PREFILL:PREFILL + 1]), cache, **kwargs)[0]
                out.numpy()
                assert cache.last_decode_path == "eager" and cache.decode_graphs == {}, kwargs
        finally:
            cache.close()

    check(num_splits=0)                                   # length-dependent heuristic
    check(num_splits=4, append_lengths=[1, 0])            # uneven append
    monkeypatch.setenv("NEEDLE_CACHE_SPLITS", "occupancy")
    check(num_splits=4)
    monkeypatch.delenv("NEEDLE_CACHE_SPLITS")
    cuda.mod.set_runtime("direct", "sync")
    check(num_splits=4)


def test_cuda_release_returns_graph_memory(cuda, monkeypatch):
    model, data = cuda_model(cuda), cuda_data()
    cuda.mod.runtime_empty_cache()
    _, paths, cache = decode(cuda, model, data, monkeypatch, layout="paged", mode="replay", close=False)
    graph = next(iter(cache.decode_graphs.values()))
    assert set(paths) == {"graph"} and graph.graph.pool != 0
    cache.close()
    assert cache.decode_graphs == {} and graph.graph.pool == 0 and not graph.graph.captured
    assert cuda.mod.runtime_stats()["graph_pool_free_bytes"] == 0
    cuda.mod.runtime_empty_cache()                       # graph blocks joined the shared pool
    assert cuda.mod.runtime_stats()["pooled_free_bytes"] == 0
