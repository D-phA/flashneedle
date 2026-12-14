"""cuda switch sets for metal-vs-cuda parity runs.

FULL_DEFAULTS: nothing set, i.e. the library defaults (everything we built for cuda).
MATCHED_TO_METAL: cuda with only the features the metal backend also has. no new kernels,
just the existing switches flipped back to the general paths.

cli:  python benchmarks/parity_configs.py env matched          -> `export K=V` lines
      python benchmarks/parity_configs.py model-args full cuda -> model_comparison.py flags
model_comparison sets every switch itself per config, so it gets flags, not env.
"""
import sys

FULL_DEFAULTS = {}

MATCHED_TO_METAL = {
    # metal runs every decode step eagerly (no graph capture), and allocates per call,
    # so no cuda graph replay and no caching allocator / async uploads here either.
    "NEEDLE_DECODE_GRAPH": "off",
    "NEEDLE_CUDA_ALLOCATOR": "direct",
    "NEEDLE_CUDA_UPLOAD": "sync",
    # metal has one tiled gemm for every shape. "custom" is our general view-aware tiled
    # gemm on cuda: no skinny decode gemms, no wide prompt tiles, no grouped q/k/v launch,
    # no bias/relu/residual fused into the gemm store.
    "NEEDLE_CUDA_MATMUL": "custom",
    "NEEDLE_CUDA_QKV": "separate",
    "NEEDLE_LINEAR_EPILOGUE": "unfused",
    # metal: one fused layernorm per norm, warp(simdgroup)-per-row. so per-norm "fused" with
    # the warp kernel; no shared q/k/v stats, no cta-per-row kernel. note fused takes dim <= 1024,
    # wider rows fall back to composed ops on both gpus (as long as metal gets these flags too).
    "NEEDLE_LAYER_NORM": "fused",
    "NEEDLE_LAYER_NORM_KERNEL": "warp",
    # attention: the general simt cache kernel for decode and prompt (metal's design), no
    # row-group / single-query decode kernels, no tiled prefill. 32-bit strided fast path off too.
    "NEEDLE_CACHE_DECODE": "baseline",
    "NEEDLE_CACHE_PREFILL": "baseline",
    "NEEDLE_CUDA_STRIDED": "generic",
    # both backends have split-kv (fixed requested split count) and reuse the split workspace.
    "NEEDLE_CACHE_SPLITS": "requested",
    "NEEDLE_CACHE_WORKSPACE": "reuse",
}

CONFIGS = {"full": FULL_DEFAULTS, "matched": MATCHED_TO_METAL}


def model_args(env, device="cuda"):
    """the model_comparison.py flags that set the same switches (library defaults for unset ones)."""
    get = lambda key, default: env.get(key, default)
    norm = get("NEEDLE_LAYER_NORM", "shared") + ("-row" if get("NEEDLE_LAYER_NORM_KERNEL", "row") == "row" else "")
    variant = get("NEEDLE_CACHE_DECODE", "rows2") + "/" + get("NEEDLE_CACHE_SPLITS", "requested") + (
        "/tiled" if get("NEEDLE_CACHE_PREFILL", "tiled") == "tiled" else "")
    args = ["--modes", get("NEEDLE_CUDA_MATMUL", "wide"), "--workspaces", get("NEEDLE_CACHE_WORKSPACE", "reuse"),
            "--layernorms", norm, "--attention-variants", variant,
            "--decode-graphs", get("NEEDLE_DECODE_GRAPH", "replay"), "--strided", get("NEEDLE_CUDA_STRIDED", "fast"),
            "--epilogue", get("NEEDLE_LINEAR_EPILOGUE", "decode"), "--qkv", get("NEEDLE_CUDA_QKV", "auto")]
    if device == "cuda":   # allocator/upload modes only exist on cuda
        args += ["--runtimes", get("NEEDLE_CUDA_ALLOCATOR", "caching") + "/" + get("NEEDLE_CUDA_UPLOAD", "async")]
    return args


if __name__ == "__main__":
    what, name, *rest = sys.argv[1:]
    if what == "env":
        print("\n".join(f"export {k}={v}" for k, v in CONFIGS[name].items()))
    elif what == "model-args":
        print(" ".join(model_args(CONFIGS[name], rest[0] if rest else "cuda")))
    else:
        raise SystemExit("usage: parity_configs.py env|model-args full|matched [cuda|metal]")
