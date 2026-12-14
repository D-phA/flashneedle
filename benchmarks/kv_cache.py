"""Cached attention ablations: full append + attention + merge wall time, warm contexts.

fp64 oracle checks run before timing and after each measured incremental stream.
Not a bandwidth benchmark.
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
import numpy as np
from cache_workloads import load_workloads


def source_hashes(root, folders):
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in folders for p in sorted((root / folder).rglob("*"))
        if p.is_file() and p.suffix in {".py", ".cu", ".cc", ".h", ".cuh", ".json"}
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument(
        "--precision", choices=["float32", "float16", "bfloat16"], default="float16"
    )
    parser.add_argument("--preset", choices=["smoke", "project"], default="project")
    parser.add_argument("--workloads", type=Path, help="Fixed case/seed JSON; replaces preset shapes")
    parser.add_argument("--implementation-root", type=Path, default=ROOT,
                        help="Load Needle from this built checkout, keeping this evaluator/oracle fixed")
    parser.add_argument("--kernels", nargs="+", choices=["simt", "wmma", "sm100"])
    parser.add_argument("--layouts", nargs="+", choices=["contiguous", "paged"], default=["contiguous", "paged"])
    parser.add_argument("--splits", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--sm100", action="store_true")
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("at least three repeats required")
    if any(s < 1 or s > 128 for s in args.splits):
        parser.error("split counts must be between 1 and 128")
    for values in [args.layouts, args.splits, args.kernels or []]:
        if len(values) != len(set(values)):
            parser.error("duplicate layout/kernel/split choices are not allowed")
    implementation = args.implementation_root.resolve()
    if not (implementation / "python/needle/__init__.py").is_file():
        parser.error("implementation root must be a built FlashNeedle checkout")
    sys.path[:0] = [str(implementation / "python"), str(ROOT / "tests")]
    import needle as ndl
    from test_kv_cache import reference, assert_result, tensor
    from foundation import command_output
    if not Path(ndl.__file__).resolve().is_relative_to(implementation / "python"):
        raise RuntimeError("Needle was imported from a different implementation checkout")
    dev = getattr(ndl, args.device)()
    if not dev.enabled():
        raise RuntimeError("requested backend unavailable")
    capability = dev.compute_capability() if args.device == "cuda" else None
    use_sm100 = args.sm100 or "sm100" in (args.kernels or [])
    if use_sm100 and (capability != (10, 0) or not dev.__sm100_enabled__):
        raise RuntimeError("SM100 requires B200 and SM100a build")
    kernels = ["simt"]
    if (
        args.device == "cuda"
        and args.precision != "float32"
        and (args.precision == "float16" or capability[0] >= 8)
    ):
        kernels += ["wmma"]
    if use_sm100:
        if args.precision == "float32":
            parser.error("SM100 requires 16-bit precision")
        kernels += ["sm100"]
    if args.kernels:
        if not set(args.kernels).issubset(kernels):
            parser.error("requested kernels are unsupported by the device/build/precision")
        kernels = args.kernels
    shapes = [(2, 4, 2, 65, 17), (1, 4, 1, 1024, 64)]
    if args.preset == "project":
        shapes += [(1, 8, 2, 8192, 64), (4, 8, 2, 4096, 128)]
    cases = [{"id": f"{args.preset}-{i}", "shape": shape, "seed": None}
             for i, shape in enumerate(shapes)]
    workload_metadata = None
    if args.workloads:
        definition, workload_metadata = load_workloads(args.workloads)
        expected_capability = definition.get("required_cuda_capability")
        if expected_capability is not None and tuple(expected_capability) != capability:
            raise RuntimeError(f"Workload requires CUDA capability {expected_capability}; got {capability}")
        cases = definition["cases"]
    if any(kernel != "simt" for kernel in kernels) and any(case["shape"][4] > 128 for case in cases):
        parser.error("Tensor Core benchmark cases require D <= 128")
    implementation_files = source_hashes(implementation, ["python", "src", "apps"])
    evaluator_files = source_hashes(ROOT, ["benchmarks", "tests"])
    binary_path = Path(dev.mod.__file__).resolve()
    binary_hash = hashlib.sha256(binary_path.read_bytes()).hexdigest()
    sync = dev.synchronize if args.device == "cuda" else lambda: None
    rng = np.random.default_rng(490)
    results = []
    for case in cases:
        b, hq, hkv, tk, d = case["shape"]
        if case["seed"] is not None:
            rng = np.random.default_rng(case["seed"])
        steps = args.repeats + 3
        k = rng.normal(size=(b, hkv, tk + steps, d)).astype("float32")
        v = rng.normal(size=k.shape).astype("float32")
        q = rng.normal(size=(b, hq, 1, d)).astype("float32")
        qt = tensor(q, dev)
        updates = [
            (
                tensor(k[:, :, tk + i : tk + i + 1], dev),
                tensor(v[:, :, tk + i : tk + i + 1], dev),
            )
            for i in range(steps)
        ]
        modes = {}
        with ndl.no_grad():
            for layout in args.layouts:
                for kernel in kernels:
                    for splits in args.splits:
                        name = f"{layout}/{kernel}/split{splits}"
                        cache = ndl.KVCache(
                            b,
                            hkv,
                            d,
                            tk + steps,
                            device=dev,
                            precision=args.precision,
                            layout=layout,
                            page_size=16,
                        )
                        # two appends so physical pages interleave across batch slots
                        for a, z in [(0, 13), (13, tk)]:
                            cache.append(
                                tensor(k[:, :, a:z], dev), tensor(v[:, :, a:z], dev)
                            )
                        got = cache.attend(
                            qt, kernel=kernel, num_splits=splits, return_lse=True
                        )
                        assert_result(
                            got,
                            reference(
                                q,
                                k[:, :, :tk],
                                v[:, :, :tk],
                                [tk] * b,
                                [1] * b,
                                args.precision,
                            ),
                            args.precision,
                            kernel,
                        )
                        modes[name] = (cache, kernel, splits)
            timings = {}
            for append, label in [
                (False, "attention_only"),
                (True, "append_attention"),
            ]:
                samples = {name: [] for name in modes}
                for iteration in range(steps):
                    for name in list(modes)[:: 1 if iteration % 2 == 0 else -1]:
                        cache, kernel, splits = modes[name]
                        sync()
                        start = time.perf_counter()
                        if append:
                            cache.append(*updates[iteration])
                        out = cache.attend(qt, kernel=kernel, num_splits=splits)
                        sync()
                        elapsed = (time.perf_counter() - start) * 1000
                        if iteration >= 3:
                            samples[name].append(elapsed)
                timings[label] = {
                    name: {"median_ms": statistics.median(s), "samples_ms": s}
                    for name, s in samples.items()
                }
            checks = {}
            expected = reference(q, k, v, [tk + steps] * b, [1] * b, args.precision)
            for name, (cache, kernel, splits) in modes.items():
                got = cache.attend(
                    qt, kernel=kernel, num_splits=splits, return_lse=True
                )
                assert_result(got, expected, args.precision, kernel)
                checks[name] = {
                    "max_abs_error": float(
                        np.max(np.abs(got[0].numpy() - expected[0]))
                    ),
                    "storage_bytes": cache.storage_bytes,
                    "metadata_bytes": cache.metadata_bytes,
                    "split_workspace_bytes": cache.last_workspace_bytes,
                    "reserved_workspace_bytes": getattr(cache, "reserved_workspace_bytes", 0),
                    "workspace_mode": getattr(cache, "workspace_mode", "per_call"),
                    "final_lengths": cache.lengths,
                }
                cache.close()
        row = {
            "case_id": case["id"],
            "seed": case["seed"],
            "B_Hq_Hkv_initial_Tk_D": [b, hq, hkv, tk, d],
            "timings": timings,
            "checks": checks,
        }
        results.append(row)
        print(
            json.dumps(
                {
                    "shape": row["B_Hq_Hkv_initial_Tk_D"],
                    "median_ms": {
                        label: {n: v["median_ms"] for n, v in table.items()}
                        for label, table in timings.items()
                    },
                }
            ),
            flush=True,
        )
    if (implementation_files != source_hashes(implementation, ["python", "src", "apps"])
            or evaluator_files != source_hashes(ROOT, ["benchmarks", "tests"])
            or binary_hash != hashlib.sha256(binary_path.read_bytes()).hexdigest()):
        raise RuntimeError("Implementation/evaluator/backend changed during measurement")
    result = {
        "device": args.device,
        "capability": capability,
        "precision": args.precision,
        "gpu": command_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ]
        ),
        "git_commit": command_output(["git", "-C", str(implementation), "rev-parse", "HEAD"]),
        "git_status": command_output(["git", "-C", str(implementation), "status", "--porcelain"]),
        "implementation_root": str(implementation),
        "files": implementation_files,
        "evaluator_files": evaluator_files,
        "evaluator_git_commit": command_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
        "backend_binary": {"path": str(binary_path), "sha256": binary_hash},
        "workload_definition": workload_metadata,
        "requested_modes": {"layouts": args.layouts, "kernels": kernels, "splits": args.splits},
        "contract": {"query_length": 1, "causal": True, "page_size": 16,
                     "input_dtype": "float32", "output_dtype": "float32", "warmup_iterations": 3,
                     "repeats": args.repeats, "default_rng_seed": 490},
        "workloads": results,
        "all_checks_passed": True,
        "timing": "warm interleaved synchronized wall time, including query packing, allocations and merge; append_attention also includes append and host metadata uploads; no host input-tensor transfers",
        "cache": "persistent buffers; warm cache residency; not rotating 512MiB or measuring frontier bandwidth",
        "memory": "owned KV, device metadata and split-workspace bytes; not peak allocator/model memory",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
