"""Matched fp32 attention timings (dispatch, allocations and autodiff included).

Our portable simt kernel vs needle's existing dense attention.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import numpy as np
import needle as ndl
from needle import nn, ops
from foundation import command_output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cpu_numpy", "cuda", "metal"], default="cpu")
    parser.add_argument("--preset", choices=["smoke", "project"], default="smoke")
    parser.add_argument("--workloads",type=Path)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("use at least three repetitions")
    dev = getattr(ndl, args.device)()
    if not dev.enabled():
        raise SystemExit(f"{args.device} backend unavailable")
    shapes = [(1, 2, 33, 33, 32), (1, 2, 1, 129, 64)]
    if args.preset == "project":
        shapes += [(2, 4, 512, 512, 64), (1, 4, 2048, 2048, 64), (1, 4, 1, 2048, 64)]
    workload_hash=None
    if args.workloads:
        raw=args.workloads.read_bytes();workload_hash=hashlib.sha256(raw).hexdigest()
        shapes=[tuple(c['B_H_Tq_Tk_D']) for c in json.loads(raw)['cases']]
        if not shapes or any(len(s)!=5 or any(type(x) is not int or x<1 for x in s) for s in shapes):
            raise ValueError('invalid training workload shape')
    sync = dev.synchronize if args.device in ("cuda", "metal") else lambda: None
    rng = np.random.default_rng(812)
    results = []
    for b, h, tq, tk, d in shapes:
        data = [rng.normal(size=s).astype("float32") for s in
                [(b, h, tq, d), (b, h, tk, d), (b, h, tk, d)]]
        inputs = [ndl.Tensor(x, device=dev) for x in data]
        grad = ndl.Tensor(rng.normal(size=data[0].shape).astype("float32"), device=dev, requires_grad=False)
        dense = nn.MultiHeadAttention(causal=True, dropout=0, device=dev)
        dense.eval()
        functions = {"dense": lambda: dense(*inputs, need_weights=False)[0],
                     "flash_simt": lambda: ops.flash_attention(*inputs)}
        checked = {}
        for name, fn in functions.items():
            for x in inputs:
                x.grad = None
            y = fn()
            # first-order training only; keeping higher-order graphs makes cycles and peak
            # memory then depends on python's gc timing
            with ndl.no_grad():
                y.backward(grad)
            checked[name] = [x.numpy().copy() for x in [y]+[x.grad for x in inputs]]
        errors = []
        for actual, expected in zip(checked["flash_simt"], checked["dense"]):
            np.testing.assert_allclose(actual, expected, rtol=3e-3, atol=5e-5)
            errors.append(float(np.max(np.abs(actual-expected))))

        def run(name, training):
            if training:
                for x in inputs:
                    x.grad = None
                y = functions[name]()
                with ndl.no_grad():
                    y.backward(grad)
            else:
                with ndl.no_grad():
                    y = functions[name]()
            sync()
            return y

        timings = {}
        for training, mode in [(False, "forward_no_grad"), (True, "forward_backward")]:
            for _ in range(3):
                for name in functions:
                    run(name, training)
            samples = {name: [] for name in functions}
            for repeat in range(args.repeats):
                # alternate order to cancel warmup/thermal bias
                for name in list(functions)[::1 if repeat % 2 == 0 else -1]:
                    start = time.perf_counter()
                    output = run(name, training)
                    samples[name].append((time.perf_counter()-start)*1000)
            timings[mode] = {name: {"median_ms": statistics.median(values), "samples_ms": values}
                             for name, values in samples.items()}
            timings[mode]["dense_over_flash_ratio"] = statistics.median(samples["dense"]) / statistics.median(samples["flash_simt"])
        results.append({"B_H_Tq_Tk_D": [b,h,tq,tk,d], "causal": True,
                        "max_abs_error_O_dQ_dK_dV": errors,
                        "theoretical_bytes": {"one_dense_probability_matrix": 4*b*h*tq*tk,
                                              "flash_lse": 4*b*h*tq,
                                              "shared_output_O": 4*b*h*tq*d},
                        "timings": timings})
    sources = [(p.relative_to(ROOT).as_posix(), p.read_text())
               for folder in ["python", "src", "benchmarks"] for p in sorted((ROOT / folder).rglob("*"))
               if p.suffix in {".py", ".cc", ".cu", ".cuh", ".h"}]
    result = {"device": args.device, "platform": platform.platform(), "dtype": "float32",
              "all_checks_passed":True,"workload_sha256":workload_hash,
              "implementation": "portable SIMT correctness baseline; no Tensor Cores",
              "timing": "interleaved warm synchronized wall time including dispatch, allocations and forward graph construction; first-order training includes gradient reset and disables higher-order derivative graphs",
              "memory": "formula estimates only, not measured peak memory; Q/K/V and backward buffers excluded",
              "git_commit": command_output(["git", "rev-parse", "HEAD"]),
              "source_sha256": hashlib.sha256(json.dumps(sources).encode()).hexdigest(),
              "gpu": command_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]),
              "nvcc": command_output(["nvcc", "--version"]), "workloads": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({"saved": str(args.output), "workloads": [{"shape": x["B_H_Tq_Tk_D"],
                     "ratios": {mode: value["dense_over_flash_ratio"] for mode, value in x["timings"].items()}}
                    for x in results]}, indent=2))


if __name__ == "__main__":
    main()
