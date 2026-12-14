"""Component / transformer timings plus a separate allocation/copy trace.

Copy into a baseline checkout to compare revisions on the same workloads. Diagnostics
monkeypatch a backend module, so run single-process; they're never on during timing.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import numpy as np
import needle as ndl
from needle import nn


@contextmanager
def trace_backend(device):
    counts, originals = Counter(), {}
    module = device.mod

    def wrap(name, function):
        @wraps(function)
        def call(*args, **kwargs):
            counts[name + "_calls"] += 1
            if name == "Array":
                counts["allocated_bytes_cumulative"] += args[0] * 4
            elif name == "compact":
                counts["compact_bytes_written"] += args[1].size * 4
            elif name == "from_numpy":
                counts["host_input_bytes"] += args[1].size * 4
            elif name == "to_numpy":
                counts["host_output_backing_bytes"] += args[0].size * 4
            return function(*args, **kwargs)
        return call

    names = ["Array", "compact", "from_numpy", "to_numpy", "fill", "matmul", "matmul_tiled",
             "batched_matmul", "matmul_view", "binary_strided", "reduce_strided", "reduce_max",
             "reduce_sum", "gather_rows", "scatter_add_rows", "ewise_setitem", "scalar_setitem"]
    names += [name for name in dir(module) if name.startswith(("ewise_", "scalar_"))]
    try:
        for name in set(names):
            if hasattr(module, name):
                originals[name] = getattr(module, name)
                setattr(module, name, wrap(name, originals[name]))
        yield counts
    finally:
        for name, original in originals.items():
            setattr(module, name, original)


def command_output(command):
    try:
        return subprocess.check_output(command, cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cpu_numpy", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("use at least three repetitions")
    dev = getattr(ndl, args.device)()
    if not dev.enabled():
        raise SystemExit(f"{args.device} backend unavailable")
    np.random.seed(1234)
    rng = np.random.default_rng(1234)
    array = lambda x: ndl.Tensor(np.asarray(x, dtype="float32"), device=dev, requires_grad=False)
    qnp, knp = [rng.normal(size=(2, 4, 128, 32)).astype("float32") for _ in range(2)]
    q, k = array(qnp), array(knp)
    xnp = rng.normal(size=(256, 1024)).astype("float32")
    x = array(xnp)
    bnp = rng.normal(size=(1, 1024)).astype("float32")
    bias = array(bnp)
    model = nn.Transformer(32, 64, 2, num_head=4, dim_head=16,
                           batch_first=True, sequence_len=128, device=dev)
    model.eval()
    inputs = array(rng.normal(size=(2, 32, 32)))
    sync = dev.synchronize if args.device == "cuda" else lambda: None

    def timed(fn):
        for _ in range(3):
            output = fn()
        sync()
        samples = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            output = fn()
            sync()
            samples.append((time.perf_counter() - start) * 1000)
        return {"median_ms": statistics.median(samples), "samples_ms": samples}

    functions = {
        "qk_transposed": lambda: ndl.ops.batched_matmul(q, k.transpose()),
        "broadcast_bias": lambda: x + bias.broadcast_to(x.shape),
        "sum_last_axis": lambda: x.sum(1),
        "sum_first_axis": lambda: x.sum(0),
        "max_last_axis": lambda: x.realize_cached_data().max(1),
        "transformer_eval": lambda: model(inputs)[0],
    }
    references = {"qk_transposed": qnp @ knp.swapaxes(-1, -2), "broadcast_bias": xnp + bnp,
                  "sum_last_axis": xnp.sum(1), "sum_first_axis": xnp.sum(0),
                  "max_last_axis": xnp.max(1)}
    measurements, traces = {}, {}
    with ndl.no_grad():
        for name, expected in references.items():
            np.testing.assert_allclose(functions[name]().numpy(), expected, rtol=4e-4, atol=1e-4)
        # fingerprint only; compare saved tensors across revisions (sum order can differ)
        model_output = functions["transformer_eval"]().numpy()
        for name, fn in functions.items():
            measurements[name] = timed(fn)
            with trace_backend(dev) as trace:
                output = fn()
                sync()
            traces[name] = dict(sorted(trace.items()))

    sources = [(p.relative_to(ROOT).as_posix(), p.read_text())
               for folder in ["python", "src"] for p in sorted((ROOT / folder).rglob("*"))
               if p.suffix in {".py", ".cc", ".cu", ".cuh", ".h"}]
    result = {
        "device": args.device, "platform": platform.platform(), "dtype": "float32",
        "cpu_gemm_library": getattr(dev, "__gemm_library__", None) if args.device == "cpu" else None,
        "git_commit": command_output(["git", "rev-parse", "HEAD"]),
        "source_sha256": hashlib.sha256(json.dumps(sources).encode()).hexdigest(),
        "cuda_matmul": (os.environ.get("NEEDLE_CUDA_MATMUL", "custom")
                        if hasattr(dev, "matmul_view") else "legacy") if args.device == "cuda" else None,
        "cuda_gemm_implementation": getattr(dev.mod, "__gemm_library__", None) if args.device == "cuda" else None,
        "gpu": command_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]),
        "nvcc": command_output(["nvcc", "--version"]),
        "timing": "warm synchronized wall time including dispatch and allocations; diagnostics disabled",
        "trace_scope": "Needle backend calls, cumulative bytes; not peak memory or kernel launch count",
        "workloads": {"qk_BHTd": [2, 4, 128, 32], "reduction_and_bias": [256, 1024],
                      "transformer_BTC_layers_heads_d": [2, 32, 32, 2, 4, 16]},
        "measurements": measurements, "traces": traces,
        "model_output": {"shape": list(model_output.shape), "mean": float(model_output.mean()),
                         "std": float(model_output.std())},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    np.save(args.output.with_suffix(".npy"), model_output)
    print(json.dumps({"saved": str(args.output), "median_ms": {
        name: value["median_ms"] for name, value in measurements.items()}, "transformer_trace": traces["transformer_eval"]}, indent=2))


if __name__ == "__main__":
    main()
