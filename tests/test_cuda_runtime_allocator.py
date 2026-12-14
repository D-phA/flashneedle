"""CUDA runtime allocator checks.

Host-only: compiles src/cuda_runtime.cuh against a fake CUDA runtime and checks pooling, mode
switches, poison fill, OOM retry, staged uploads. CUDA (skips without a GPU): caching/async match
direct/sync outputs, steady-state decode makes no device allocations.
"""
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "tests" / "native"


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("no host C++ compiler")
    binary = tmp_path_factory.mktemp("runtime") / "runtime_allocator_test"
    build = subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O1", "-g",
                            str(NATIVE / "runtime_allocator_test.cc"), "-o", str(binary)],
                           capture_output=True, text=True)
    if build.returncode:
        pytest.fail(f"host allocator harness failed to compile with {compiler}:\n{build.stdout}{build.stderr}")
    return binary


def run(binary, *args, **env):
    clean = {k: v for k, v in os.environ.items() if not k.startswith("NEEDLE_CUDA_")}
    clean.update(env)
    return subprocess.run([str(binary), *args], env=clean, capture_output=True, text=True, timeout=60)


def test_host_allocator_logic(harness):
    result = run(harness)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "runtime allocator tests passed" in result.stdout


@pytest.mark.parametrize("allocator,upload", [("direct", "sync"), ("caching", "async"), ("caching-poison", "sync")])
def test_environment_selects_modes(harness, allocator, upload):
    result = run(harness, "--modes", NEEDLE_CUDA_ALLOCATOR=allocator, NEEDLE_CUDA_UPLOAD=upload)
    assert result.stdout.strip() == f"{allocator}/{upload}"


def test_environment_rejects_unknown_modes(harness):
    assert run(harness, "--modes", NEEDLE_CUDA_ALLOCATOR="pool").stdout.startswith("invalid: NEEDLE_CUDA_ALLOCATOR")
    assert run(harness, "--modes", NEEDLE_CUDA_UPLOAD="later").stdout.startswith("invalid: NEEDLE_CUDA_UPLOAD")


def test_empty_environment_defaults_to_promoted_modes(harness):
    # direct/sync remains selectable (above).
    assert run(harness, "--modes").stdout.strip() == "caching/async"


# ---------------------------------------------------------------- native CUDA

def cuda_device():
    import needle as ndl
    device = ndl.cuda()
    if not device.enabled():
        pytest.skip("CUDA backend unavailable")
    return ndl, device


@pytest.fixture
def restore_runtime():
    ndl, device = cuda_device()
    before = device.mod.runtime_modes()
    yield ndl, device
    device.mod.set_runtime(*before)


def test_cuda_reuse_avoids_device_calls(restore_runtime):
    ndl, device = restore_runtime
    mod = device.mod
    mod.set_runtime("caching", "sync")
    mod.runtime_empty_cache()
    a = ndl.Tensor(np.ones((64, 64), "float32"), device=device)
    for _ in range(3):
        ((a + a) * a).numpy()               # Warm with the measured pattern: two blocks live at once.
    mod.runtime_reset_counters()
    for _ in range(20):
        out = ((a + a) * a).numpy()
    stats = mod.runtime_stats()
    assert stats["device_mallocs"] == 0 and stats["device_frees"] == 0 and stats["pool_hits"] > 0
    np.testing.assert_array_equal(out, np.full((64, 64), 2.0, "float32"))
    mod.set_runtime("direct", "sync")
    assert mod.runtime_stats()["pooled_free_bytes"] == 0


def test_cuda_poison_does_not_leak_into_results(restore_runtime):
    ndl, device = restore_runtime
    device.mod.set_runtime("caching-poison", "async")
    rng = np.random.default_rng(3)
    x, w = rng.normal(size=(5, 33)).astype("float32"), rng.normal(size=(33, 17)).astype("float32")
    for _ in range(3):
        got = (ndl.Tensor(x, device=device) @ ndl.Tensor(w, device=device)).numpy()
        assert np.isfinite(got).all()
        np.testing.assert_allclose(got, x @ w, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("layout", ["contiguous", "paged"])
def test_cuda_model_outputs_match_direct(restore_runtime, layout, monkeypatch):
    ndl, device = restore_runtime
    # eager decode steps; replay counts are checked in test_decode_graph.py
    monkeypatch.setenv("NEEDLE_DECODE_GRAPH", "off")
    from needle import nn
    np.random.seed(11)
    model = nn.Transformer(64, 128, 2, num_head=4, dim_head=16, batch_first=True, sequence_len=40,
                           device=device, attention_backend="flash", attention_precision="bfloat16")
    model.eval()
    data = np.random.default_rng(12).normal(size=(2, 40, 64)).astype("float32")
    tensor = lambda v: ndl.Tensor(v, device=device, requires_grad=False)
    outputs, counters = {}, {}
    # last pass reruns caching/async on a pool the earlier passes filled, so its step is warm
    # (a cold step can allocate once when a growing buffer enters a new 512-byte class);
    # caching <-> caching-poison keeps the pool
    passes = [("direct", "sync"), ("caching", "async"), ("caching-poison", "async"), ("warm", "caching", "async")]
    with ndl.no_grad():
        for label in passes:
            runtime = label[-2:]
            device.mod.set_runtime(*runtime)
            state = model.create_cache(2, layout=layout, precision="bfloat16", page_size=8)
            try:
                pieces = [model.forward_cached(tensor(data[:, :24]), state, num_splits=4)[0].numpy()]
                for i in range(24, 31):
                    pieces.append(model.forward_cached(tensor(data[:, i:i + 1]), state, num_splits=4)[0].numpy())
                token = tensor(data[:, 31:32])
                device.synchronize(); device.mod.runtime_reset_counters()
                pieces.append(model.forward_cached(token, state, num_splits=4)[0].numpy())
                counters[label] = device.mod.runtime_stats()
            finally:
                state.close()
            outputs[label] = np.concatenate(pieces, axis=1)
    base = outputs[("direct", "sync")]
    for label, value in outputs.items():
        np.testing.assert_array_equal(value, base, err_msg=str(label))
    steady = counters[("warm", "caching", "async")]
    assert steady["device_mallocs"] == 0 and steady["device_frees"] == 0
    assert steady["sync_uploads"] == 0 and steady["async_uploads"] > 0
    assert counters[("direct", "sync")]["device_frees"] > 0
