"""Our gemm + fused vs unfused attention, on metal or cuda (only our own kernels).

  gemm:  needle `@` on device, GFLOP/s, checked vs fp64 numpy
  dense: unfused MultiHeadAttention (materializes B*H*Tq*Tk probs)
  flash: ops.flash_attention (1 fused fwd kernel, 2 fused bwd kernels, O(T) saved state)

Each sample = synced wall time of one call; cleanup + sync happen outside the timer.
Memory (metal only) = device bytes still held after a grad-enabled forward.

    python benchmarks/metal_attention.py --device metal|cuda --preset project --output out.json
"""
import argparse
import gc
import json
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
from needle import nn, ops  # noqa: E402
from needle.backend_ndarray import NDArray  # noqa: E402


def timed(fn, sync, repeats):
    """median synced wall time (ms) of fn(); cleanup outside the timer"""
    for _ in range(3):
        fn()
    samples = []
    for _ in range(repeats):
        gc.collect()
        sync()
        start = time.perf_counter()
        result = fn()
        sync()
        samples.append((time.perf_counter() - start) * 1e3)
        del result
    return statistics.median(samples), samples


def bench_gemm(dev, sizes, repeats):
    rng = np.random.default_rng(0)
    rows = []
    for n in sizes:
        a_np, b_np = (rng.standard_normal((n, n)).astype("float32") for _ in range(2))
        a, b = NDArray(a_np, device=dev), NDArray(b_np, device=dev)
        ref = a_np.astype(np.float64) @ b_np.astype(np.float64)
        err = float(np.max(np.abs((a @ b).numpy() - ref)) / np.max(np.abs(ref)))
        median, samples = timed(lambda: a @ b, dev.synchronize, repeats)
        rows.append({"n": n, "median_ms": median, "gflops": 2 * n ** 3 / (median * 1e-3) / 1e9,
                     "max_rel_error_vs_float64": err, "samples_ms": samples})
        print(f"gemm n={n:5d}  {median:8.3f} ms  {rows[-1]['gflops']:7.0f} GFLOP/s  rel.err {err:.1e}",
              flush=True)
    return rows


def bench_attention(dev, shapes, repeats, causal):
    rng = np.random.default_rng(812)
    rows = []
    for b, h, tq, tk, d in shapes:
        data = [rng.standard_normal(s).astype("float32") for s in [(b, h, tq, d), (b, h, tk, d), (b, h, tk, d)]]
        inputs = [ndl.Tensor(x, device=dev) for x in data]
        grad = ndl.Tensor(rng.standard_normal((b, h, tq, d)).astype("float32"), device=dev,
                          requires_grad=False)
        dense_layer = nn.MultiHeadAttention(causal=causal, dropout=0, device=dev)
        dense_layer.eval()
        tiers = {"dense": lambda: dense_layer(*inputs, need_weights=False)[0],
                 "flash": lambda: ops.flash_attention(*inputs, causal=causal)}

        # correctness first: fused output + all 3 grads must match dense
        checked = {}
        for name, fn in tiers.items():
            for x in inputs:
                x.grad = None
            y = fn()
            with ndl.no_grad():
                y.backward(grad)
            checked[name] = [y.numpy()] + [x.grad.numpy() for x in inputs]
            del y
        errors = [float(np.max(np.abs(f - g))) for f, g in zip(checked["flash"], checked["dense"])]
        for f, g in zip(checked["flash"], checked["dense"]):
            np.testing.assert_allclose(f, g, rtol=3e-3, atol=1e-4)
        for x in inputs:
            x.grad = None

        def forward(name):
            with ndl.no_grad():
                return tiers[name]()

        def training(name):
            for x in inputs:
                x.grad = None
            y = tiers[name]()
            with ndl.no_grad():
                y.backward(grad)
            return y

        row = {"B_H_Tq_Tk_D": [b, h, tq, tk, d], "causal": causal,
               "max_abs_error_flash_vs_dense_O_dQ_dK_dV": errors, "timings_ms": {}, "memory_bytes": {}}
        for mode, runner in [("forward_no_grad", forward), ("forward_backward", training)]:
            row["timings_ms"][mode] = {}
            for name in tiers:
                median, samples = timed(lambda: runner(name), dev.synchronize, repeats)
                row["timings_ms"][mode][name] = {"median": median, "samples": samples}
            row["timings_ms"][mode]["dense_over_flash"] = (
                row["timings_ms"][mode]["dense"]["median"] / row["timings_ms"][mode]["flash"]["median"])
        for name in tiers:
            if not hasattr(dev, "allocated_bytes") or dev.name != "metal":
                row["memory_bytes"][name] = None
                continue
            for x in inputs:
                x.grad = None
            gc.collect()
            dev.synchronize()
            before = dev.allocated_bytes()
            y = tiers[name]()  # grad-enabled, keeps backward state alive
            dev.synchronize()
            row["memory_bytes"][name] = dev.allocated_bytes() - before
            del y
            gc.collect()
        row["memory_bytes"]["dense_probabilities_formula"] = 4 * b * h * tq * tk
        rows.append(row)
        t = row["timings_ms"]
        print(f"attn B={b} H={h} Tq={tq:5d} Tk={tk:5d} D={d}  "
              f"fwd dense {t['forward_no_grad']['dense']['median']:8.2f} ms  flash "
              f"{t['forward_no_grad']['flash']['median']:7.2f} ms  ({t['forward_no_grad']['dense_over_flash']:.2f}x)  | "
              f"fwd+bwd dense {t['forward_backward']['dense']['median']:8.2f}  flash "
              f"{t['forward_backward']['flash']['median']:7.2f} ({t['forward_backward']['dense_over_flash']:.2f}x)  | "
              + (f"mem dense {row['memory_bytes']['dense'] / 2**20:7.1f} MiB flash "
                 f"{row['memory_bytes']['flash'] / 2**20:6.1f} MiB" if row['memory_bytes']['dense'] is not None
                 else "mem n/a"), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["metal", "cuda"], default="metal")
    parser.add_argument("--preset", choices=["smoke", "project"], default="smoke")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    dev = ndl.metal() if args.device == "metal" else ndl.cuda()
    if not dev.enabled():
        raise SystemExit(f"{args.device} backend unavailable; build with tools/build_backends.py --{args.device}")
    if args.device == "metal":
        gpu = dev.device_name()
    else:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True).stdout.strip().splitlines()[0]
    if args.preset == "smoke":
        gemm_sizes, shapes = [256, 512], [(1, 2, 33, 33, 32), (1, 8, 128, 128, 64)]
    else:
        gemm_sizes = [256, 512, 1024, 2048, 4096]
        # H=8, D=64, T 128..2048 (+4096), B=1 and 4, plus decode
        shapes = [(1, 8, t, t, 64) for t in (128, 256, 512, 1024, 2048, 4096)]
        shapes += [(4, 8, t, t, 64) for t in (512, 1024, 2048)]
        shapes += [(1, 8, 1, t, 64) for t in (1024, 4096)]
    result = {
        "device": args.device, "gpu": gpu, "platform": platform.platform(),
        "dtype": "float32", "kernels": "FlashNeedle's own kernels; no cuBLAS/MPS/MPSGraph/MPP/Accelerate",
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                     text=True).stdout.strip(),
        "git_dirty": bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                                         text=True).stdout.strip()),
        "timing": "median synchronized wall time; previous outputs released and GPU synchronized before each timer start",
        # NEEDLE_METAL_MATMUL kernel for the gemm rows + dense attention gemms
        "matmul_kernel": (dev.mod.matmul_kernel() if args.device == "metal" and hasattr(dev.mod, "matmul_kernel") else None),
        "gemm": bench_gemm(dev, gemm_sizes, args.repeats),
        "attention_causal": bench_attention(dev, shapes, args.repeats, causal=True),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
