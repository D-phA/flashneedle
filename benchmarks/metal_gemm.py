"""Metal gemm sweep: scalar vs simdgroup_matrix kernels (NEEDLE_METAL_MATMUL), both our own msl.

Kernels are timed in interleaved rounds so a shared gpu slows both alike; each sample is the
synced wall time of a batch of `a @ b` calls / batch size. Reports median (and best) GFLOP/s.
"""
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import numpy as np  # noqa: E402
import needle as ndl  # noqa: E402
from needle.backend_ndarray import NDArray  # noqa: E402

KERNELS = ("scalar", "simdgroup")
SQUARE = (256, 512, 1024, 2048, 4096)
SKINNY = ((1, 1024, 1024), (8, 2048, 2048), (128, 1024, 4096), (1000, 1023, 1023))


def sample(a, b, dev, iters):
    for _ in range(2):
        a @ b
    dev.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        a @ b
    dev.synchronize()
    return (time.perf_counter() - start) / iters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    dev = ndl.metal()
    if not dev.enabled():
        raise SystemExit("Metal backend unavailable; build with tools/build_backends.py --metal")
    previous = os.environ.get("NEEDLE_METAL_MATMUL")
    rng = np.random.default_rng(0)
    rows = []
    for m, k, n in [(s, s, s) for s in SQUARE] + list(SKINNY):
        a_np = rng.standard_normal((m, k)).astype("float32")
        b_np = rng.standard_normal((k, n)).astype("float32")
        a, b = NDArray(a_np, device=dev), NDArray(b_np, device=dev)
        ref = a_np.astype(np.float64) @ b_np.astype(np.float64)
        flop = 2.0 * m * k * n
        iters = max(3, min(400, int(5e11 / flop)))
        row = {"m": m, "k": k, "n": n, "iters": iters}
        samples = {name: [] for name in KERNELS}
        for name in KERNELS:
            os.environ["NEEDLE_METAL_MATMUL"] = name
            row[f"{name}_max_rel_error_vs_float64"] = float(
                np.max(np.abs((a @ b).numpy() - ref)) / np.max(np.abs(ref)))
        for _ in range(args.rounds):
            for name in KERNELS:
                os.environ["NEEDLE_METAL_MATMUL"] = name
                samples[name].append(flop / sample(a, b, dev, iters) / 1e9)
        for name in KERNELS:
            row[f"{name}_gflops"] = statistics.median(samples[name])
            row[f"{name}_gflops_samples"] = samples[name]
        rows.append(row)
        print(f"gemm {m:5d}x{k:5d}x{n:5d}  scalar {row['scalar_gflops']:7.0f}  "
              f"simdgroup {row['simdgroup_gflops']:7.0f} GFLOP/s  "
              f"({row['simdgroup_gflops'] / row['scalar_gflops']:.2f}x; best "
              f"{max(samples['scalar']):.0f} / {max(samples['simdgroup']):.0f})", flush=True)
    if previous is None:
        os.environ.pop("NEEDLE_METAL_MATMUL", None)
    else:
        os.environ["NEEDLE_METAL_MATMUL"] = previous
    if args.output:
        result = {
            "device": "metal", "gpu": dev.device_name(), "platform": platform.platform(),
            "dtype": "float32", "default_kernel": dev.mod.matmul_kernel(),
            "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                         text=True).stdout.strip(),
            "timing": "median over interleaved rounds of synchronized batch wall time per call",
            "rows": rows,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(f"saved {args.output}")


if __name__ == "__main__":
    main()
