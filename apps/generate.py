"""Generate Shakespeare with the trained character model, with and without the KV cache.

    python apps/generate.py --device metal --prompt "ROMEO:" --new-tokens 300 \
        --bench-prompt-lens 64 256 --output result.json

(the model was trained on 320-character windows; text past position 320 degrades, speed does not)

--random-init: no checkpoint/data needed. seeded random weights, same architecture as the
CharTransformer defaults, TinyShakespeare's 65-char vocab, seeded random bench prompts, so
two machines time identical work (text is gibberish, the cached == uncached check still holds).

1. Sample: encode the prompt, prefill it once into a KV cache, then decode one character per
   ``forward_cached`` step with greedy or top-k/temperature sampling, and print the text.
2. Benchmark and check (greedy decoding, every mode on the same prompt):
   - cached, contiguous and paged cache layouts (optionally several ``--splits`` counts):
     prefill once, then one-token decode steps;
   - uncached: re-run the full sequence through ``forward`` for every new token, which is what
     generation costs without a KV cache.
   Every cached run must produce exactly the uncached greedy tokens, and the next-token logits at
   every step must agree within ``--tolerance`` (default 1e-4).

Timing: each mode is warmed up once (pipelines compiled, buffers allocated) and then repeated;
medians are reported with all samples. Reading a step's logits back to the host (needed to pick
the next token) synchronizes the device, and timers also synchronize explicitly before they stop.
Decode tokens/s counts the forward passes after the prefill, including sampling on the host.
"""
import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "apps"))
import numpy as np  # noqa: E402
import needle as ndl  # noqa: E402
from char_transformer import CharTransformer  # noqa: E402


# TinyShakespeare's 65 characters (what a trained checkpoint stores as its vocab)
SHAKESPEARE_CHARS = "\n !$&',-.3:;?" + "".join(map(chr, range(65, 91))) + "".join(map(chr, range(97, 123)))


def random_model(device, seed):
    """seeded random weights, CharTransformer defaults (d_model 192, 3 layers, 6x32 heads)."""
    np.random.seed(seed)   # needle's init draws from numpy's global rng
    model = CharTransformer(len(SHAKESPEARE_CHARS), device=device)
    meta = {"config": model.config, "vocab": SHAKESPEARE_CHARS, "step": None, "val_loss": None,
            "random_init_seed": seed}
    return model, meta


def synchronize(device):
    """Wait for queued GPU work; a no-op on the CPU backends."""
    if hasattr(device, "synchronize"):
        device.synchronize()


def token_tensor(ids, device):
    """A (1, len(ids)) batch of token ids (needle keeps ids as float32)."""
    return ndl.Tensor(np.asarray([ids], dtype="float32"), device=device, requires_grad=False)


class Sampler:
    """Pick the next token from a logits row: greedy (argmax) or top-k with temperature."""

    def __init__(self, strategy="greedy", top_k=10, temperature=1.0, seed=0):
        if strategy not in ("greedy", "topk"):
            raise ValueError("strategy must be 'greedy' or 'topk'")
        self.strategy, self.top_k, self.temperature = strategy, top_k, temperature
        self.rng = np.random.default_rng(seed)

    def __call__(self, logits):
        if self.strategy == "greedy":
            return int(np.argmax(logits))
        k = min(self.top_k, len(logits))
        top = np.argpartition(logits, -k)[-k:]          # indices of the k largest logits
        scaled = logits[top].astype(np.float64) / self.temperature
        probs = np.exp(scaled - scaled.max())
        return int(self.rng.choice(top, p=probs / probs.sum()))


def generate_cached(model, prompt_ids, n_new, sampler, device, *, layout="contiguous",
                    splits=1, page_size=16):
    """KV-cache generation: one prefill pass over the prompt, then ``n_new - 1`` one-token steps.

    Returns ``(new token ids, (n_new, vocab) next-token logits, timings)``; logits row ``i`` is the
    distribution that token ``i`` was chosen from.
    """
    cache = model.create_cache(1, max_seq_len=len(prompt_ids) + n_new, layout=layout,
                               page_size=page_size)
    try:
        synchronize(device)
        start = time.perf_counter()
        logits = model.step(token_tensor(prompt_ids, device), cache,
                            num_splits=splits).numpy()[0, -1]
        synchronize(device)
        prefilled = time.perf_counter()
        tokens, rows = [], [logits]
        for i in range(n_new):
            tokens.append(sampler(logits))
            if i == n_new - 1:
                break
            # Only the newest token goes through the network; earlier K/V come from the cache.
            logits = model.step(token_tensor(tokens[-1:], device), cache,
                                num_splits=splits).numpy()[0, -1]
            rows.append(logits)
        synchronize(device)
        done = time.perf_counter()
    finally:
        cache.close()
    return tokens, np.stack(rows), {"prefill_s": prefilled - start, "decode_s": done - prefilled}


def generate_uncached(model, prompt_ids, n_new, sampler, device):
    """Cache-free generation: every new token re-runs ``forward`` over the whole sequence."""
    ids = list(prompt_ids)
    synchronize(device)
    start = time.perf_counter()
    logits = model(token_tensor(ids, device)).numpy()[-1]   # (T, vocab) rows; last = next token
    synchronize(device)
    prefilled = time.perf_counter()
    tokens, rows = [], [logits]
    for i in range(n_new):
        tokens.append(sampler(logits))
        ids.append(tokens[-1])
        if i == n_new - 1:
            break
        logits = model(token_tensor(ids, device)).numpy()[-1]
        rows.append(logits)
    synchronize(device)
    done = time.perf_counter()
    return tokens, np.stack(rows), {"prefill_s": prefilled - start, "decode_s": done - prefilled}


def run_mode(model, mode, prompt_ids, n_new, device):
    """One greedy generation in ``mode`` = ("cached", layout, splits) or ("uncached",)."""
    if mode[0] == "cached":
        return generate_cached(model, prompt_ids, n_new, Sampler("greedy"), device,
                               layout=mode[1], splits=mode[2])
    return generate_uncached(model, prompt_ids, n_new, Sampler("greedy"), device)


def mode_name(mode):
    return f"cached_{mode[1]}_splits{mode[2]}" if mode[0] == "cached" else "uncached"


def benchmark_case(model, prompt_ids, n_new, modes, device, repeats, tolerance):
    """Time every mode on one prompt and check cached against uncached greedy decoding."""
    result = {"prompt_len": len(prompt_ids), "new_tokens": n_new, "modes": {}, "checks": {}}
    outputs = {}
    for mode in modes:
        run_mode(model, mode, prompt_ids, min(n_new, 8), device)          # warm-up
        runs = [run_mode(model, mode, prompt_ids, n_new, device) for _ in range(repeats)]
        tokens, logits, _ = runs[0]
        if any(r[0] != tokens for r in runs[1:]):
            raise RuntimeError(f"{mode_name(mode)}: greedy tokens changed between repeats")
        outputs[mode_name(mode)] = (tokens, logits)
        prefill_ms = [r[2]["prefill_s"] * 1e3 for r in runs]
        decode_tps = [(n_new - 1) / r[2]["decode_s"] for r in runs]
        result["modes"][mode_name(mode)] = {
            "prefill_ms_median": statistics.median(prefill_ms), "prefill_ms": prefill_ms,
            "decode_tokens_per_s_median": statistics.median(decode_tps),
            "decode_tokens_per_s": decode_tps}
        print(f"  {mode_name(mode):32s} prefill {statistics.median(prefill_ms):8.2f} ms   "
              f"decode {statistics.median(decode_tps):8.1f} tok/s   "
              f"(runs: {', '.join(f'{t:.1f}' for t in decode_tps)})", flush=True)
    reference_tokens, reference_logits = outputs["uncached"]
    for name, (tokens, logits) in outputs.items():
        if name == "uncached":
            continue
        diff = float(np.max(np.abs(logits - reference_logits)))
        result["checks"][name] = {"tokens_identical": tokens == reference_tokens,
                                  "max_abs_logit_diff": diff,
                                  "passed": tokens == reference_tokens and diff <= tolerance}
        uncached_tps = result["modes"]["uncached"]["decode_tokens_per_s_median"]
        result["modes"][name]["decode_speedup_vs_uncached"] = (
            result["modes"][name]["decode_tokens_per_s_median"] / uncached_tps)
        print(f"  check {name}: tokens identical={tokens == reference_tokens}, "
              f"max |logit diff| = {diff:.2e}", flush=True)
    result["greedy_tokens"] = reference_tokens  # the caller decodes these with its vocabulary
    return result


def git_commit():
    """HEAD, suffixed with "+dirty" when tracked files have uncommitted changes."""
    run = lambda *cmd: subprocess.run(["git", *cmd], cwd=ROOT, capture_output=True, text=True).stdout
    dirty = run("status", "--porcelain", "--untracked-files=no").strip()
    return run("rev-parse", "HEAD").strip() + ("+dirty" if dirty else "")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", choices=["metal", "cuda", "cpu"], default="metal")
    # a fresh train_shakespeare.py run if there is one, otherwise the trained weights that ship with the repo
    trained = ROOT / "artifacts" / "shakespeare" / "char_transformer.npz"
    p.add_argument("--weights", type=Path,
                   default=trained if trained.exists() else ROOT / "apps" / "weights" / "tinyshakespeare_char_transformer.npz")
    p.add_argument("--random-init", action="store_true",
                   help="seeded random weights + random bench prompts instead of --weights / --data-dir")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "tinyshakespeare",
                   help="TinyShakespeare location; benchmark prompts are taken from its val split")
    p.add_argument("--prompt", default="ROMEO:")
    p.add_argument("--new-tokens", type=int, default=300, help="characters to sample")
    p.add_argument("--sampling", choices=["greedy", "topk"], default="topk")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layouts", nargs="+", default=["contiguous", "paged"], choices=["contiguous", "paged"])
    p.add_argument("--splits", type=int, nargs="+", default=[1], help="split-KV counts for cached decode")
    p.add_argument("--bench-prompt-lens", type=int, nargs="*", default=[64, 256],
                   help="extra benchmark prompts of these lengths, cut from the val split "
                        "(keep prompt + --bench-tokens inside the trained window)")
    p.add_argument("--bench-tokens", type=int, default=128, help="greedy tokens per benchmark run")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--tolerance", type=float, default=1e-4)
    p.add_argument("--note", default="")
    p.add_argument("--output", type=Path)
    p.add_argument("--sample-output", type=Path, help="also write the sampled text here")
    args = p.parse_args()

    device = getattr(ndl, args.device)()
    if not device.enabled():
        raise SystemExit(f"{args.device} backend unavailable")
    if args.random_init:
        model, meta = random_model(device, args.seed)
        print(f"{args.device}: random init (seed {args.seed}), config {meta['config']}", flush=True)
    else:
        model, meta = CharTransformer.load(args.weights, device=device)
        print(f"{args.device}: loaded {args.weights} (step {meta.get('step')}, "
              f"val loss {meta.get('val_loss')})", flush=True)
    model.eval()
    vocab = ndl.data.CharVocab(meta["vocab"])
    assert len(vocab) == len(meta["vocab"]) == model.config["vocab_size"]
    max_len = meta["config"]["max_len"]

    result = {"script": "apps/generate.py", "device": args.device,
              "gpu": device.device_name() if hasattr(device, "device_name") else platform.processor(),
              "platform": platform.platform(), "git_commit": git_commit(), "note": args.note,
              "checkpoint": {"path": None if args.random_init else str(args.weights),
                             "random_init_seed": meta.get("random_init_seed"), "step": meta.get("step"),
                             "val_loss": meta.get("val_loss"), "config": meta["config"]},
              "timing": "median of --repeats runs after one warm-up; decode tok/s = forward "
                        "passes after prefill / their wall time, host sampling included; "
                        "prefill excludes cache allocation"}

    with ndl.no_grad():
        # 1. The sample: KV-cache generation with the requested sampling strategy.
        prompt_ids = vocab.encode(args.prompt)
        if len(prompt_ids) + args.new_tokens > max_len:
            raise SystemExit(f"prompt + new tokens exceeds the {max_len}-position table")
        sampler = Sampler(args.sampling, args.top_k, args.temperature, args.seed)
        tokens, _, timing = generate_cached(model, prompt_ids, args.new_tokens, sampler, device)
        text = args.prompt + vocab.decode(tokens)
        print("-" * 72 + "\n" + text + "\n" + "-" * 72, flush=True)
        result["sample"] = {"prompt": args.prompt, "new_tokens": args.new_tokens,
                            "sampling": {"strategy": args.sampling, "top_k": args.top_k,
                                         "temperature": args.temperature, "seed": args.seed},
                            "layout": "contiguous", "text": text,
                            "prefill_ms": timing["prefill_s"] * 1e3,
                            "decode_tokens_per_s": (args.new_tokens - 1) / timing["decode_s"],
                            "note": "single cold run; see bench for warmed-up timings"}
        if args.sample_output:
            args.sample_output.parent.mkdir(parents=True, exist_ok=True)
            args.sample_output.write_text(text + "\n")

        # 2. Benchmark + correctness: the user prompt and val-split prompts of fixed lengths.
        if args.random_init:
            # seeded random characters, identical on every machine (no dataset needed)
            rng = np.random.default_rng(args.seed)
            cases = [("prompt", prompt_ids)] + [
                (f"random_{n}", [int(i) for i in rng.integers(0, len(vocab), n)]) for n in args.bench_prompt_lens]
        else:
            val_text = ndl.data.ShakespeareDataset(args.data_dir, "val", seq_len=1).text
            cases = [("prompt", prompt_ids)] + [
                (f"val_{n}", vocab.encode(val_text[:n])) for n in args.bench_prompt_lens]
        modes = [("cached", layout, s) for layout in args.layouts for s in args.splits]
        modes.append(("uncached",))
        result["bench"] = []
        for name, ids in cases:
            if len(ids) + args.bench_tokens > max_len:
                raise SystemExit(f"case {name}: prompt + bench tokens exceeds {max_len} positions")
            print(f"[{name}] prompt {len(ids)} tokens, {args.bench_tokens} greedy tokens, "
                  f"{args.repeats} repeats", flush=True)
            case = benchmark_case(model, ids, args.bench_tokens, modes, device, args.repeats,
                                  args.tolerance)
            case["case"] = name
            case["greedy_text"] = vocab.decode(case.pop("greedy_tokens"))
            result["bench"].append(case)

    failures = [f"{c['case']}/{m}" for c in result["bench"]
                for m, check in c["checks"].items() if not check["passed"]]
    result["all_checks_passed"] = not failures
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(f"saved {args.output}")
    if failures:
        raise SystemExit(f"cached/uncached mismatch (tokens or logits > {args.tolerance}): {failures}")
    print("all cached == uncached greedy checks passed")


if __name__ == "__main__":
    main()
