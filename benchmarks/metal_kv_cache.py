"""KV-cache decode benchmarks, our own kernels only; same script on metal and cuda.

1. component: one decode step = append one token + cached attention over 8,192 cached
   tokens (B=1, Hq=8, Hkv=2, D=64, page 16), contiguous and paged, 1/4/16/32 splits.
   same shape as the cuda split-KV experiment, so the two gpus run identical work.
2. model: cached Transformer decode step (forward_cached on one token) vs recomputing
   the whole sequence with forward, i.e. what generation costs without a cache.

--device metal|cuda, --precision float32|float16|bfloat16 (cache storage + attention
precision; default float32 = the original metal run). everything is checked vs an fp64
reference before it's timed. timing: median synchronized wall time, previous outputs
released before each timer starts.
"""
import argparse
import gc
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
sys.path.insert(0, str(ROOT / "benchmarks"))
import ml_dtypes  # noqa: E402
import numpy as np  # noqa: E402
import needle as ndl  # noqa: E402
from needle import nn  # noqa: E402
from foundation import command_output  # noqa: E402

SHAPE = dict(batch=1, query_heads=8, kv_heads=2, head_dim=64, page_size=16)
SPLITS = (1, 4, 16, 32)
# inputs are pre-rounded to the storage format, so what's left is fp32 accumulation over
# 8k keys; same 1e-4 for every precision (tests use 5e-5 on much shorter caches).
COMPONENT_TOL = {"float32": 1e-4, "float16": 1e-4, "bfloat16": 1e-4}
# cached vs full forward, both at the same attention precision (16-bit rounds p/outputs
# differently on the two paths); loosest of tests/test_kv_cache.py's model tolerances.
MODEL_TOL = {"float32": 1e-3, "float16": 0.008, "bfloat16": 0.06}


def rounded(x, precision):
    """round to the cache storage format and back to fp32 (like the tests)."""
    dtype = {"float32": np.float32, "float16": np.float16, "bfloat16": ml_dtypes.bfloat16}[precision]
    return np.asarray(x).astype(dtype).astype(np.float32)


def median_ms(fn, sync, warmup, repeats):
    for _ in range(warmup):
        fn()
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


def dense_decode_reference(q, k, v, scale):
    """FP64 attention of the newest query over all cached keys (GQA)."""
    b, hq, _, d = q.shape
    hkv = k.shape[1]
    out = np.zeros(q.shape)
    for h in range(hq):
        kh = h // (hq // hkv)
        s = (q[:, h, 0, :].astype(np.float64) @ k[:, kh].astype(np.float64).transpose(0, 2, 1)) * scale
        p = np.exp(s - s.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        out[:, h, 0, :] = (p[:, None, :] @ v[:, kh].astype(np.float64))[:, 0, :]
    return out


def bench_component(dev, length, repeats, precision):
    rng = np.random.default_rng(0)
    b, hq, hkv, d = (SHAPE[k] for k in ("batch", "query_heads", "kv_heads", "head_dim"))
    scale = 1 / np.sqrt(d)
    # q too: the kernels read q at the cache precision
    k_all = rounded(rng.standard_normal((b, hkv, length + 64, d)), precision)
    v_all = rounded(rng.standard_normal((b, hkv, length + 64, d)), precision)
    q_np = rounded(rng.standard_normal((b, hq, 1, d)), precision)
    ref = dense_decode_reference(q_np, k_all[:, :, :length], v_all[:, :, :length], scale)
    q = ndl.Tensor(q_np, device=dev, requires_grad=False)
    one_k = [ndl.Tensor(k_all[:, :, length + i:length + i + 1], device=dev, requires_grad=False) for i in range(64)]
    one_v = [ndl.Tensor(v_all[:, :, length + i:length + i + 1], device=dev, requires_grad=False) for i in range(64)]
    rows = []
    for layout in ("contiguous", "paged"):
        for splits in SPLITS:
            with ndl.no_grad():
                cache = ndl.KVCache(b, hkv, d, length + 64, device=dev, layout=layout,
                                    page_size=SHAPE["page_size"], precision=precision)
                for start in range(0, length, 2048):
                    stop = min(length, start + 2048)
                    cache.append(ndl.Tensor(k_all[:, :, start:stop], device=dev, requires_grad=False),
                                 ndl.Tensor(v_all[:, :, start:stop], device=dev, requires_grad=False))
                got = cache.attend(q, num_splits=splits).numpy()
                err = float(np.max(np.abs(got - ref)))
                assert err < COMPONENT_TOL[precision], (layout, splits, precision, err)
                step = {"i": 0}

                def decode_step():
                    i = step["i"]; step["i"] += 1
                    cache.append(one_k[i], one_v[i])
                    return cache.attend(q, num_splits=splits)

                med, samples = median_ms(decode_step, dev.synchronize, 3, repeats)
                cache.close()
            rows.append({"layout": layout, "splits": splits, "median_ms": med, "samples_ms": samples,
                         "max_abs_error_vs_fp64": err})
            print(f"component {layout:10s} splits={splits:2d}  {med:7.3f} ms  (max err {err:.1e})", flush=True)
    return rows


def bench_model(dev, prefix, steps, precision):
    np.random.seed(0)
    f = 256
    model = nn.Transformer(f, 1024, 4, num_head=8, dim_head=32, device=dev, batch_first=True,
                           attention_backend="flash", sequence_len=prefix + steps + 8,
                           attention_precision=precision)
    model.eval()
    rng = np.random.default_rng(1)
    data = rng.standard_normal((1, prefix + steps + 4, f)).astype("float32")
    with ndl.no_grad():
        cache = model.create_cache(1, max_seq_len=prefix + steps + 8, layout="paged", precision=precision)
        model.forward_cached(ndl.Tensor(data[:, :prefix], device=dev, requires_grad=False), cache)
        # correctness: cached last-token state equals a full forward over the same prefix
        out, cache = model.forward_cached(ndl.Tensor(data[:, prefix:prefix + 1], device=dev, requires_grad=False), cache)
        full = model(ndl.Tensor(data[:, :prefix + 1], device=dev, requires_grad=False))[0].numpy()[:, -1]
        err = float(np.max(np.abs(out.numpy()[:, -1] - full)))
        assert err < MODEL_TOL[precision], (precision, err)
        pos = {"t": prefix + 1}

        def cached_step():
            t = pos["t"]; pos["t"] += 1
            return model.forward_cached(ndl.Tensor(data[:, t:t + 1], device=dev, requires_grad=False), cache)[0]

        cached, cached_samples = median_ms(cached_step, dev.synchronize, 2, steps - 2)
        whole = ndl.Tensor(data[:, :prefix + 1], device=dev, requires_grad=False)
        recompute, recompute_samples = median_ms(lambda: model(whole)[0], dev.synchronize, 1, 5)
    print(f"model prefix={prefix}: cached decode step {cached:7.2f} ms, full recompute {recompute:8.2f} ms "
          f"-> {recompute / cached:.1f}x  (max err {err:.1e})", flush=True)
    return {"prefix_tokens": prefix, "precision": precision,
            "model": f"Transformer(256, 1024, 4 layers, 8 heads x 32), flash attention, {precision} cache/attention, fp32 weights",
            "cached_step_ms": cached, "recompute_ms": recompute, "speedup": recompute / cached,
            "max_abs_error_cached_vs_full": err, "cached_samples_ms": cached_samples,
            "recompute_samples_ms": recompute_samples}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["metal", "cuda"], default="metal")
    parser.add_argument("--precision", choices=["float32", "float16", "bfloat16"], default="float32",
                        help="kv cache storage / attention precision (weights stay fp32)")
    parser.add_argument("--length", type=int, default=8192)
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--prefix", type=int, default=1024)
    parser.add_argument("--skip-model", action="store_true", help="component benchmark only")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dev = getattr(ndl, args.device)()
    if not dev.enabled():
        raise SystemExit(f"{args.device} backend unavailable")
    if args.device == "metal":
        gpu = dev.device_name()
    else:
        gpu = command_output(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"])
    print(f"{args.device} ({gpu}), {args.precision}, {args.length} cached tokens", flush=True)
    result = {"device": args.device, "gpu": gpu, "platform": platform.platform(),
              "precision": args.precision, "dtype": args.precision, "cache_length": args.length,
              "shape": dict(SHAPE, splits=list(SPLITS), new_tokens_per_step=1),
              "tolerance_vs_fp64": COMPONENT_TOL[args.precision],
              "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("NEEDLE_")},
              "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
              "component": bench_component(dev, args.length, args.repeats, args.precision),
              "model": None if args.skip_model else bench_model(dev, args.prefix, 16, args.precision)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
