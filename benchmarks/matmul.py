"""fp32 matmul evaluator: custom vs legacy needle paths, optional torch cuda comparison.

torch is only used here, never by the needle backend.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--preset", choices=["smoke", "project"], default="smoke")
    parser.add_argument("--implementation-root", type=Path, default=ROOT)
    parser.add_argument("--torch-reference", action="store_true")
    parser.add_argument("--modes", nargs="+", choices=["custom","legacy","decode8","decode16","decode32","register","pipeline","skinny","skinny2","wide","wide-forced"],
                        default=["custom","legacy"])
    parser.add_argument("--workloads",type=Path)
    parser.add_argument("--role",choices=["tuning","validation","all"],default="tuning")
    parser.add_argument("--cases",nargs="+")
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("at least three repetitions required")
    implementation = args.implementation_root.resolve()
    sys.path.insert(0, str(implementation / "python"))
    import needle as ndl
    from needle.backend_ndarray import NDArray
    from kv_cache import source_hashes
    from foundation import command_output
    if not Path(ndl.__file__).resolve().is_relative_to(implementation / "python"):
        raise RuntimeError("wrong implementation imported")
    device = getattr(ndl, args.device)()
    if not device.enabled():
        raise RuntimeError("requested backend unavailable")
    if args.device == "cuda" and not getattr(device.mod, "__custom_matmul__", False):
        raise RuntimeError("custom CUDA build required")
    if len(set(args.modes)) != len(args.modes):
        parser.error("duplicate matmul modes")
    modes = list(args.modes) if args.device == "cuda" else ["cpu"]
    torch = None
    if args.torch_reference:
        if args.device != "cuda":
            parser.error("external reference is a CUDA comparison")
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch CUDA reference unavailable")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        modes.append("torch_fp32")
    sync = device.synchronize if args.device == "cuda" else lambda: None
    shapes = [
        ("decode_projection", (1, 1, 256, 256), False, False),
        ("batch_decode_projection", (1, 8, 256, 256), False, False),
        ("projection_tails", (2, 33, 65, 35), True, True),
    ]
    if args.preset == "project":
        shapes += [
            ("prefill_projection", (1, 1024, 512, 512), False, False),
            ("decode_mlp_up", (1, 1, 512, 2048), False, False),
            ("decode_mlp_down", (1, 8, 2048, 512), False, False),
            ("prefill_mlp_up", (1, 256, 512, 2048), False, False),
            ("attention_qk", (8, 128, 64, 128), False, True),
        ]
    workload_manifest=None
    if args.workloads:
        from workload_protocol import load_models,gemm_shapes
        cases,workload_manifest=load_models(args.workloads,args.role,args.cases)
        shapes=gemm_shapes(cases)
    pinned = source_hashes(implementation, ["src", "python"])
    evaluator = source_hashes(ROOT, ["benchmarks", "tests"])
    binary = Path(device.mod.__file__)
    binary_hash = hashlib.sha256(binary.read_bytes()).hexdigest()
    result = {
        "device": args.device, "dtype": "float32", "preset": args.preset,
        "repeats": args.repeats, "implementation_root": str(implementation),
        "workload_manifest":workload_manifest,
        "implementation_files": pinned, "evaluator_files": evaluator,
        "backend_sha256": binary_hash,
        "backend_implementation": getattr(device.mod, "__gemm_library__", None),
        "torch_version": torch.__version__ if torch else None,
        "torch_cuda_version": torch.version.cuda if torch else None,
        "torch_tf32_allowed": False if torch else None,
        "gpu": command_output(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"]),
        "timing": "Warm synchronized host wall time; inputs resident; dispatch/output allocation/required copies included.",
        "roofline": "FLOPs and minimum logical bytes are analytical estimates, not measured HBM traffic or peak utilization.",
        "all_checks_passed": False, "workloads": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    old_mode = os.environ.get("NEEDLE_CUDA_MATMUL")
    try:
        for case, (name, shape, at, bt) in enumerate(shapes):
            batch, m, k, n = shape
            rng = np.random.default_rng(810 + case)
            a = rng.normal(size=(batch, k, m) if at else (batch, m, k)).astype("float32")
            b = (rng.normal(size=(batch, n, k) if bt else (batch, k, n)) / np.sqrt(k)).astype("float32")
            av, bv = NDArray(a, device=device), NDArray(b, device=device)
            ta, tb = (torch.tensor(a, device="cuda"), torch.tensor(b, device="cuda")) if torch else (None, None)
            if at:
                av, a = av.permute((0, 2, 1)), a.swapaxes(-1, -2)
                if torch:
                    ta = ta.transpose(-1, -2)
            if bt:
                bv, b = bv.permute((0, 2, 1)), b.swapaxes(-1, -2)
                if torch:
                    tb = tb.transpose(-1, -2)
            expected = a.astype("float64") @ b.astype("float64")
            def call(mode):
                if mode == "torch_fp32":
                    return torch.bmm(ta, tb)
                os.environ["NEEDLE_CUDA_MATMUL"] = mode
                return av.batched_matmul(bv)
            errors, timings = {}, {mode: [] for mode in modes}
            for mode in modes:
                output = call(mode)
                observed = output.cpu().numpy() if mode == "torch_fp32" else output.numpy()
                np.testing.assert_allclose(observed, expected, rtol=3e-4, atol=5e-5)
                errors[mode] = float(np.max(np.abs(observed - expected)))
                for _ in range(3):
                    output = call(mode)
                sync()
            for repeat in range(args.repeats):
                for mode in modes[::1 if repeat % 2 == 0 else -1]:
                    # set dispatch outside the timer (needle's own lookup stays inside)
                    if mode != "torch_fp32":
                        os.environ["NEEDLE_CUDA_MATMUL"] = mode
                    output = None  # free the previous result outside timing
                    sync()
                    start = time.perf_counter()
                    output = torch.bmm(ta, tb) if mode == "torch_fp32" else av.batched_matmul(bv)
                    sync()
                    timings[mode].append((time.perf_counter() - start) * 1000)
            flops = 2 * batch * m * k * n
            logical_bytes = 4 * batch * (m * k + k * n + m * n)
            result["workloads"].append({
                "id": name, "B_M_K_N": shape, "transpose_a": at, "transpose_b": bt,
                "decode_candidate_eligible": m <= 8 and not bt,
                "flops": flops, "minimum_logical_bytes": logical_bytes,
                "arithmetic_intensity_flops_per_byte": flops / logical_bytes,
                "max_abs_errors": errors,
                "timings": {mode: {"median_ms": statistics.median(samples), "samples_ms": samples,
                    "effective_gflops_wall_time": flops / (statistics.median(samples) * 1e6)}
                    for mode, samples in timings.items()},
            })
            args.output.write_text(json.dumps(result, indent=2) + "\n")
        if (pinned != source_hashes(implementation, ["src", "python"])
                or evaluator != source_hashes(ROOT, ["benchmarks", "tests"])
                or binary_hash != hashlib.sha256(binary.read_bytes()).hexdigest()):
            raise RuntimeError("implementation/evaluator/backend changed during benchmark")
        result["all_checks_passed"] = True
    finally:
        if old_mode is None:
            os.environ.pop("NEEDLE_CUDA_MATMUL", None)
        else:
            os.environ["NEEDLE_CUDA_MATMUL"] = old_mode
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"saved": str(args.output), "all_checks_passed": True,
                      "cases": len(result["workloads"]), "device": args.device}))


if __name__ == "__main__":
    main()
