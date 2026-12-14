"""Outside reference: FlashNeedle's own Metal kernels vs Apple-backed PyTorch MPS.

PyTorch is used here only as an outside reference/test tool (course rules, Ed #208/#411);
it is never imported by needle and is not a project requirement. Needle rows run our own
our MSL kernels only (no MPS/MPSGraph/MPP/Accelerate):

1. GEMM, FP32: needle `@` on device=metal (NDArray, default NEEDLE_METAL_MATMUL kernel,
   simdgroup_matrix) vs torch.mm on mps. Square n = 512..4096 plus transformer shapes.
2. Causal attention forward, B=1, H=8, D=64/128, T=512..4096:
   needle ops.flash_attention FP32 (simt), float16/bfloat16 with kernel="wmma", vs
   torch.nn.functional.scaled_dot_product_attention(is_causal=True) on mps in
   float32/float16/bfloat16. Needle's inputs and output are FP32 tensors and the operator
   packs Q/K/V to 16 bits itself (that packing is part of its time); torch's 16-bit inputs
   are already 16-bit on the device and its output is 16-bit. Because is_causal=True gives
   wrong 16-bit results on our machine (see the checks), the 16-bit SDPA calls are also
   timed with an explicit boolean lower-triangular attn_mask (sdpa_<dtype>_mask), which
   passes the same check.

Correctness first: every configuration is compared with an FP64 NumPy reference
(attention: evaluated on the inputs rounded to that tier's storage format) at the
tolerances of the repo's tests: GEMM rtol=3e-4, atol=5e-5 (tests/test_metal_simdgroup_gemm.py,
with A scaled by 1/sqrt(K) as there); attention max|err| 5e-5 FP32, 3e-3 FP16, 2e-2 BF16
(tests/test_attention_precision.py). Failures are recorded and printed, not hidden.

Timing (identical boundaries for both libraries): warm-up calls, then per sample:
release previous output + gc + device synchronize (outside the timer), start timer, one call,
device synchronize (needle dev.synchronize(), torch torch.mps.synchronize()), stop timer.
Median of --repeats samples per round; the whole grid is repeated --rounds times
(interleaving needle and torch per shape) and the median of round medians is reported,
with the per-round values kept so the variance is visible (the GPU may be shared).
Each round also times a 1-element add per library: the per-call submit + synchronize
floor of this method, which dominates rows that take about a millisecond.

Usage: python benchmarks/metal_vs_mps.py [--rounds 2] [--repeats 20] [--output out.json]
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

try:
    import torch  # noqa: E402
    import torch.nn.functional as F  # noqa: E402
except ImportError:
    raise SystemExit("metal_vs_mps.py needs PyTorch with MPS as an outside reference "
                     "(it is deliberately not in requirements.txt); install torch into "
                     "this interpreter or run with one that has it.")

import needle as ndl  # noqa: E402
from needle import ops  # noqa: E402
from needle.backend_ndarray import NDArray  # noqa: E402

SQUARE = (512, 1024, 2048, 4096)
TRANSFORMER = ((2048, 1024, 4096), (1, 2048, 8192), (8, 2048, 2048))  # M x K x N
GEMM_RTOL, GEMM_ATOL = 3e-4, 5e-5
ATTN_TOL = {"float32": 5e-5, "float16": 3e-3, "bfloat16": 2e-2}
NEEDLE_TIERS = {"fp32_simt": dict(precision="float32", kernel="simt"),
                "f16_wmma": dict(precision="float16", kernel="wmma"),
                "bf16_wmma": dict(precision="bfloat16", kernel="wmma")}
TORCH_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
SDPA_CAVEAT = (
    "torch SDPA on MPS chooses its own kernel: torch.nn.attention.sdpa_kernel backend selection "
    "(FLASH/EFFICIENT/CUDNN) is CUDA-only, and which MPS path ran is not observable from Python. "
    "This PyTorch build's libtorch_cpu contains fused Metal attention kernels named "
    "attention_{float,half,bfloat}_bq32_bk{32,16}_bd{64,80,128}_wm4_wn1 (tiled flash-style "
    "kernels; the naming resembles MLX's steel attention), sdpa_vector/sdpa_vector_2pass decode "
    "kernels, and an MPSGraph math fallback that materializes the T x T scores. We did not verify "
    "which one ran. A side probe (B=1, H=8, T=4096, D=64; FP32 and FP16, causal and not) saw "
    "torch.mps.driver_allocated_memory() grow by 1.5-2 GiB on one call whose inputs and output "
    "total about 24 MiB (one FP32 H x T x T score tensor is 512 MiB), which points to a path that "
    "materializes the scores rather than a fused flash-style kernel for these prefill shapes.")
GEMM_CAVEAT = ("torch.mm on MPS calls Apple's closed MPS/MPSGraph matrix multiply; its algorithm "
               "and the hardware path it uses are not visible to us.")


def timed(fn, sync, warmup, repeats):
    """Median synchronized wall time (ms) of one fn() call; cleanup happens outside the timer."""
    for _ in range(warmup):
        out = fn()
        del out
    samples = []
    for _ in range(repeats):
        gc.collect()
        sync()
        start = time.perf_counter()
        out = fn()
        sync()
        samples.append((time.perf_counter() - start) * 1e3)
        del out
    return statistics.median(samples), samples


def round_to(x, precision):
    """Round FP32 to the storage format (round-to-nearest-even) and back to FP32."""
    if precision == "float32":
        return x
    return torch.from_numpy(x).to(TORCH_DTYPES[precision]).float().numpy()


def attention_reference(q, k, v):
    """FP64 dense causal attention (Tq == Tk), one head at a time to bound memory."""
    b, h, t, d = q.shape
    out = np.empty(q.shape, dtype=np.float64)
    mask = np.tril(np.ones((t, t), dtype=bool))
    for bi in range(b):
        for hi in range(h):
            qh, kh, vh = (x[bi, hi].astype(np.float64) for x in (q, k, v))
            s = (qh @ kh.T) / np.sqrt(d)
            s = np.where(mask, s, -np.inf)
            s -= s.max(-1, keepdims=True)
            p = np.exp(s)
            out[bi, hi] = (p / p.sum(-1, keepdims=True)) @ vh
    return out


def setup_gemm(dev, shapes):
    rng = np.random.default_rng(0)
    cases, checks = [], []
    for m, k, n in shapes:
        a_np = (rng.standard_normal((m, k)) / np.sqrt(k)).astype(np.float32)
        b_np = rng.standard_normal((k, n)).astype(np.float32)
        ref = a_np.astype(np.float64) @ b_np.astype(np.float64)
        a, b = NDArray(a_np, device=dev), NDArray(b_np, device=dev)
        ta, tb = torch.from_numpy(a_np).to("mps"), torch.from_numpy(b_np).to("mps")
        fns = {"needle": lambda a=a, b=b: a @ b, "mps": lambda ta=ta, tb=tb: torch.mm(ta, tb)}
        outs = {"needle": (a @ b).numpy(), "mps": torch.mm(ta, tb).cpu().numpy()}
        for lib, got in outs.items():
            err = np.abs(got.astype(np.float64) - ref)
            ratio = float(np.max(err / (GEMM_ATOL + GEMM_RTOL * np.abs(ref))))
            ok = bool(np.isfinite(got).all() and ratio <= 1.0)
            checks.append({"op": "gemm", "shape_MKN": [m, k, n], "lib": lib, "max_abs_error": float(err.max()),
                           "max_rel_error": float(err.max() / np.abs(ref).max()),
                           "allclose_ratio": ratio, "rtol": GEMM_RTOL, "atol": GEMM_ATOL, "ok": ok})
            print(f"check gemm {m}x{k}x{n} {lib:6s} max|err| {err.max():.2e}  "
                  f"err/(atol+rtol|ref|) {ratio:.2f}  {'ok' if ok else 'FAIL'}", flush=True)
        cases.append(((m, k, n), fns))
    return cases, checks


def setup_attention(dev, shapes):
    rng = np.random.default_rng(2026)
    cases, checks = [], []
    for shape in shapes:
        arrays = [rng.standard_normal(shape).astype(np.float32) for _ in range(3)]
        refs = {p: attention_reference(*(round_to(x, p) for x in arrays)) for p in ATTN_TOL}
        nt = [ndl.Tensor(x, device=dev) for x in arrays]
        fns = {}
        for name, mode in NEEDLE_TIERS.items():
            fns[("needle", name)] = (lambda mode=mode, nt=nt: ops.flash_attention(*nt, causal=True, **mode),
                                     mode["precision"])
        for p, dt in TORCH_DTYPES.items():
            tt = [torch.from_numpy(x).to("mps").to(dt).contiguous() for x in arrays]
            fns[("mps", f"sdpa_{p}")] = (lambda tt=tt: F.scaled_dot_product_attention(*tt, is_causal=True), p)
            if p != "float32":
                # Same causal attention through an explicit boolean lower-triangular mask: a
                # second, correctness-checked reference (is_causal=True fails in 16 bits here).
                mask = torch.ones(shape[2], shape[2], dtype=torch.bool, device="mps").tril()
                fns[("mps", f"sdpa_{p}_mask")] = (
                    lambda tt=tt, mask=mask: F.scaled_dot_product_attention(*tt, attn_mask=mask), p)
        for (lib, name), (fn, p) in fns.items():
            with ndl.no_grad(), torch.no_grad():
                out = fn()
                got = out.numpy() if lib == "needle" else out.float().cpu().numpy()
            err = float(np.max(np.abs(got - refs[p])))
            ok = bool(np.isfinite(got).all() and err <= ATTN_TOL[p])
            checks.append({"op": "attention", "B_H_T_D": list(shape), "lib": lib, "tier": name,
                           "storage": p, "max_abs_error": err, "tolerance": ATTN_TOL[p], "ok": ok})
            print(f"check attn B,H,T,D={shape} {lib:6s} {name:12s} max|err| {err:.2e} "
                  f"(tol {ATTN_TOL[p]:.0e})  {'ok' if ok else 'FAIL'}", flush=True)
        cases.append((shape, fns))
    return cases, checks


def run_round(dev, gemm_cases, attn_cases, warmup, repeats):
    syncs = {"needle": dev.synchronize, "mps": torch.mps.synchronize}
    result = {}
    # Per-call floor of this timing method: a 1-element add, submit + synchronize.
    x, tx = NDArray(np.ones(1, dtype=np.float32), device=dev), torch.ones(1, device="mps")
    for lib, fn in (("needle", lambda: x + x), ("mps", lambda: tx + tx)):
        median, samples = timed(fn, syncs[lib], warmup, repeats)
        result[f"floor|{lib}"] = {"median_ms": median, "samples_ms": samples}
    print(f"  per-call floor (1-element add): needle {result['floor|needle']['median_ms']:.3f} ms  "
          f"mps {result['floor|mps']['median_ms']:.3f} ms", flush=True)
    for (m, k, n), fns in gemm_cases:
        for lib, fn in fns.items():
            median, samples = timed(fn, syncs[lib], warmup, repeats)
            result[f"gemm|{m}x{k}x{n}|{lib}"] = {"median_ms": median, "samples_ms": samples}
        print(f"  gemm {m:5d}x{k:5d}x{n:5d}  needle {result[f'gemm|{m}x{k}x{n}|needle']['median_ms']:8.3f} ms"
              f"  mps {result[f'gemm|{m}x{k}x{n}|mps']['median_ms']:8.3f} ms", flush=True)
    for shape, fns in attn_cases:
        line = []
        for (lib, name), (fn, _) in fns.items():
            def call(fn=fn, lib=lib):
                if lib == "needle":
                    with ndl.no_grad():
                        return fn()
                with torch.no_grad():
                    return fn()
            median, samples = timed(call, syncs[lib], warmup, repeats)
            result[f"attn|{shape}|{name}"] = {"median_ms": median, "samples_ms": samples}
            line.append(f"{name} {median:.3f}")
        print(f"  attn T={shape[2]:5d} D={shape[3]:3d}  " + "  ".join(line), flush=True)
    return result


def summarize(rounds, key):
    values = [r[key]["median_ms"] for r in rounds]
    return {"median_ms": statistics.median(values), "round_medians_ms": values,
            "spread": (max(values) / min(values) - 1.0) if min(values) > 0 else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seqs", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    parser.add_argument("--dims", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--heads", type=int, default=8)
    # default stays out of tracked evidence; pass docs/measurements/... on purpose
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/metal_vs_mps.json")
    args = parser.parse_args()
    dev = ndl.metal()
    if not dev.enabled():
        raise SystemExit("Metal backend unavailable; build with tools/build_backends.py --metal")
    if not torch.backends.mps.is_available():
        raise SystemExit("PyTorch MPS backend unavailable in this interpreter")

    gemm_shapes = [(s, s, s) for s in SQUARE] + list(TRANSFORMER)
    attn_shapes = [(1, args.heads, t, d) for d in args.dims for t in args.seqs]
    gemm_cases, gemm_checks = setup_gemm(dev, gemm_shapes)
    attn_cases, attn_checks = setup_attention(dev, attn_shapes)

    rounds = []
    for r in range(args.rounds):
        print(f"round {r}", flush=True)
        rounds.append(run_round(dev, gemm_cases, attn_cases, args.warmup, args.repeats))

    gemm_table = []
    for m, k, n in gemm_shapes:
        flop = 2.0 * m * k * n
        row = {"M": m, "K": k, "N": n, "dtype": "float32"}
        for lib in ("needle", "mps"):
            s = summarize(rounds, f"gemm|{m}x{k}x{n}|{lib}")
            row[lib] = dict(s, gflops=flop / (s["median_ms"] * 1e-3) / 1e9)
        row["speed_ratio_needle_over_mps"] = row["mps"]["median_ms"] / row["needle"]["median_ms"]
        gemm_table.append(row)

    attn_table = []
    pairs = [("fp32_simt", "sdpa_float32"), ("f16_wmma", "sdpa_float16"), ("f16_wmma", "sdpa_float16_mask"),
             ("bf16_wmma", "sdpa_bfloat16"), ("bf16_wmma", "sdpa_bfloat16_mask")]
    failed = {(tuple(c["B_H_T_D"]), c["tier"]) for c in attn_checks if not c["ok"]}
    for shape in attn_shapes:
        b, h, t, d = shape
        flop = 4.0 * b * h * t * t * d / 2  # causal: about half of QK^T and PV
        row = {"B": b, "H": h, "T": t, "D": d, "causal": True, "tiers": {}, "ratios": {}}
        for name in list(NEEDLE_TIERS) + [p for _, p in pairs]:
            s = summarize(rounds, f"attn|{shape}|{name}")
            row["tiers"][name] = dict(s, tflops_causal=flop / (s["median_ms"] * 1e-3) / 1e12,
                                      correct=(shape, name) not in failed)
        for ours, theirs in pairs:
            row["ratios"][f"{ours}_vs_{theirs}"] = (row["tiers"][theirs]["median_ms"]
                                                    / row["tiers"][ours]["median_ms"])
        attn_table.append(row)

    print(f"\nGEMM FP32, median of {args.rounds} round medians (speed ratio > 1: needle faster)")
    print(f"{'M x K x N':>18s}  {'needle ms':>9s} {'GFLOP/s':>8s}  {'mps ms':>9s} {'GFLOP/s':>8s}  "
          f"{'ratio':>6s}  spread(needle/mps)")
    for row in gemm_table:
        print(f"{row['M']:>5d}x{row['K']:>5d}x{row['N']:>5d}  {row['needle']['median_ms']:9.3f} "
              f"{row['needle']['gflops']:8.0f}  {row['mps']['median_ms']:9.3f} {row['mps']['gflops']:8.0f}  "
              f"{row['speed_ratio_needle_over_mps']:6.2f}  {row['needle']['spread']:.0%}/{row['mps']['spread']:.0%}")
    print(f"\nCausal attention forward ms, B=1 H={args.heads}, median of {args.rounds} round medians "
          "(ratio = mps ms / needle ms; > 1: needle faster; * = mps output FAILED its correctness check)")
    groups = [("FP32", "fp32_simt", ["sdpa_float32"]), ("FP16", "f16_wmma", ["sdpa_float16", "sdpa_float16_mask"]),
              ("BF16", "bf16_wmma", ["sdpa_bfloat16", "sdpa_bfloat16_mask"])]
    for label, ours, theirs_list in groups:
        print(f"{label}: {'T':>5s} {'D':>4s}  {ours:>10s}  " + "  ".join(f"{t:>19s} {'ratio':>6s}" for t in theirs_list))
        for row in attn_table:
            cells = []
            for theirs in theirs_list:
                mark = " " if row["tiers"][theirs]["correct"] else "*"
                cells.append(f"{row['tiers'][theirs]['median_ms']:18.3f}{mark} {row['ratios'][f'{ours}_vs_{theirs}']:6.2f}")
            print(f"      {row['T']:5d} {row['D']:4d}  {row['tiers'][ours]['median_ms']:10.3f}  " + "  ".join(cells))
    spreads = [s for row in gemm_table for s in (row["needle"]["spread"], row["mps"]["spread"])]
    spreads += [v["spread"] for row in attn_table for v in row["tiers"].values()]
    print(f"\nround-to-round spread: median {statistics.median(spreads):.1%}, max {max(spreads):.1%}")
    failures = [c for c in gemm_checks + attn_checks if not c["ok"]]
    print(f"correctness: {len(gemm_checks) + len(attn_checks) - len(failures)} ok, {len(failures)} failed"
          + "".join(f"\n  FAIL {c}" for c in failures))

    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    out = {
        "purpose": "outside reference only: FlashNeedle Metal kernels vs PyTorch MPS (PyTorch not in the model path)",
        "gpu": dev.device_name(), "macos": platform.mac_ver()[0], "platform": platform.platform(),
        "python": platform.python_version(), "torch_version": torch.__version__, "numpy_version": np.__version__,
        "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
        "needle_matmul_kernel": dev.mod.matmul_kernel() if hasattr(dev.mod, "matmul_kernel") else None,
        "needle_tiers": NEEDLE_TIERS,
        "needle_attention_note": ("needle flash_attention takes and returns FP32 tensors; 16-bit tiers pack "
                                  "Q/K/V inside the operator and that packing is included in the time. "
                                  "torch 16-bit SDPA takes 16-bit inputs already on device and returns 16-bit."),
        "sdpa_backend_caveat": SDPA_CAVEAT, "gemm_caveat": GEMM_CAVEAT,
        "timing": (f"warm-up {args.warmup} calls; then per sample: release previous output, gc, synchronize "
                   "(outside timer), start, one call, synchronize (needle dev.synchronize / "
                   "torch.mps.synchronize), stop; median of "
                   f"{args.repeats} samples per round; {args.rounds} rounds interleaving needle and torch per "
                   "shape; reported median_ms = median of round medians; spread = max/min round median - 1. "
                   "The GPU may have been shared with other jobs."),
        "tolerances": {"gemm": {"rtol": GEMM_RTOL, "atol": GEMM_ATOL, "a_scaled_by": "1/sqrt(K)"},
                       "attention_max_abs": ATTN_TOL},
        "sdpa_mask_variant": ("sdpa_<dtype>_mask rows: the same causal attention via attn_mask = boolean "
                              "lower-triangular T x T mask on device (reads the mask; PyTorch may route it to a "
                              "different MPS kernel); added because is_causal=True fails the correctness check "
                              "in float16/bfloat16 on this machine while float32 and the masked call pass."),
        "per_call_floor_ms": {lib: statistics.median(r[f"floor|{lib}"]["median_ms"] for r in rounds)
                              for lib in ("needle", "mps")},
        "checks": gemm_checks + attn_checks, "correctness_failures": len(failures),
        "gemm": gemm_table, "attention_causal": attn_table, "rounds": rounds,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
