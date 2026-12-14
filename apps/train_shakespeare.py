"""Train the character-level Transformer on TinyShakespeare, entirely in needle.

    python apps/train_shakespeare.py --device metal --minutes 15   # the report run

Model: apps/char_transformer.py (needle Embedding + nn.Transformer with flash attention + head).
Loss: nn.SoftmaxLoss; optimizer: needle's Adam with linear warmup and cosine decay. Training stops
when either ``--max-steps`` or the ``--minutes`` wall-clock budget is reached; the learning-rate
schedule follows whichever is further along, so a slower (shared) GPU still ends with a decayed LR.

Outputs: the weights as an .npz (gitignored ``artifacts/`` by default) and a JSON log with the
configuration, train/val loss curve, steps/s, device and git commit.
"""
import argparse
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "apps"))
import numpy as np  # noqa: E402
import needle as ndl  # noqa: E402
from needle import nn  # noqa: E402
from char_transformer import CharTransformer  # noqa: E402


def synchronize(device):
    """Wait for queued GPU work; a no-op on the CPU backends."""
    if hasattr(device, "synchronize"):
        device.synchronize()


def git_commit():
    """HEAD, suffixed with "+dirty" when tracked files have uncommitted changes."""
    run = lambda *cmd: subprocess.run(["git", *cmd], cwd=ROOT, capture_output=True, text=True).stdout
    dirty = run("status", "--porcelain", "--untracked-files=no").strip()
    return run("rev-parse", "HEAD").strip() + ("+dirty" if dirty else "")


def to_tensor(ids, device):
    """needle stores token ids as float32; Embedding gathers rows by these values."""
    return ndl.Tensor(ids.astype("float32"), device=device, requires_grad=False)


def count_flash_calls(model, x):
    """Run one forward pass and count calls to the fused attention op.

    This is the check that training really uses the flash kernel: MultiHeadAttention silently
    falls back to dense attention (materialized softmax) for unsupported settings, e.g. dropout.
    """
    original, calls = ndl.ops.flash_attention, []

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    ndl.ops.flash_attention = counting
    try:
        model(x)
    finally:
        ndl.ops.flash_attention = original
    return len(calls)


def learning_rate(progress, peak, warmup_fraction, final_fraction=0.1):
    """Linear warmup, then cosine decay from ``peak`` to ``final_fraction * peak``."""
    if progress < warmup_fraction:
        return peak * progress / warmup_fraction
    t = (progress - warmup_fraction) / (1 - warmup_fraction)
    return peak * (final_fraction + (1 - final_fraction) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


def evaluate(model, dataset, device, batch_size, batches, seed):
    """Mean next-character cross-entropy over a fixed set of random windows (same every call)."""
    loss_fn, rng, total = nn.SoftmaxLoss(), np.random.default_rng(seed), 0.0
    model.eval()
    with ndl.no_grad():
        for _ in range(batches):
            x, y = dataset.random_batch(batch_size, rng)
            total += float(loss_fn(model(to_tensor(x, device)),
                                   to_tensor(y.reshape(-1), device)).numpy())
    model.train()
    return total / batches


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", choices=["metal", "cuda", "cpu"], default="metal")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "tinyshakespeare")
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--seq-len", type=int, default=320,
                   help="training window; positions past it stay untrained, so keep it >= the "
                        "prompt + generated length you want good text for")
    p.add_argument("--max-len", type=int, default=1024, help="size of the position table")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--warmup", type=float, default=0.03, help="warmup fraction of training")
    p.add_argument("--max-steps", type=int, default=100000)
    p.add_argument("--minutes", type=float, default=15.0, help="wall-clock training budget")
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--final-eval-batches", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weights", type=Path, default=ROOT / "artifacts" / "shakespeare" / "char_transformer.npz")
    p.add_argument("--log", type=Path, default=ROOT / "artifacts" / "shakespeare" / "train_log.json")
    p.add_argument("--note", default="", help="free-form note stored in the log")
    args = p.parse_args()

    if args.seq_len > args.max_len:
        raise SystemExit(f"--seq-len ({args.seq_len}) must be <= --max-len ({args.max_len})")
    device = getattr(ndl, args.device)()
    if not device.enabled():
        raise SystemExit(f"{args.device} backend unavailable")
    np.random.seed(args.seed)  # needle's initializers draw from NumPy's global generator
    train = ndl.data.ShakespeareDataset(args.data_dir, "train", seq_len=args.seq_len)
    val = ndl.data.ShakespeareDataset(args.data_dir, "val", seq_len=args.seq_len)
    if args.d_model % args.heads:
        raise SystemExit("--d-model must be divisible by --heads")
    model = CharTransformer(len(train.vocab), d_model=args.d_model, num_layers=args.layers,
                            num_head=args.heads, dim_head=args.d_model // args.heads,
                            max_len=args.max_len, device=device)
    n_params = sum(int(np.prod(q.shape)) for q in model.parameters())
    optimizer = ndl.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.SoftmaxLoss()
    rng = np.random.default_rng(args.seed)

    flash_calls = count_flash_calls(model, to_tensor(train.random_batch(2, rng)[0], device))
    if flash_calls != args.layers:
        raise SystemExit(f"expected {args.layers} flash_attention calls per forward, got {flash_calls}")
    print(f"{args.device}: {n_params:,} parameters, vocab {len(train.vocab)}, "
          f"{len(train.ids):,} train / {len(val.ids):,} val chars; flash attention in every layer",
          flush=True)

    log = {
        "script": "apps/train_shakespeare.py", "device": args.device,
        "gpu": device.device_name() if hasattr(device, "device_name") else platform.processor(),
        "platform": platform.platform(), "git_commit": git_commit(),
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "parameters": n_params, "vocab_size": len(train.vocab),
        "train_chars": len(train.ids), "val_chars": len(val.ids),
        "attention": f"flash (fused), {flash_calls} calls per forward, dropout 0",
        "history": [],
    }

    # `paused` accumulates evaluation/checkpoint time, which does not count as training time.
    step, recent, paused, start = 0, [], 0.0, time.perf_counter()
    budget = args.minutes * 60
    while True:
        elapsed = time.perf_counter() - start - paused
        progress = max(step / args.max_steps, elapsed / budget)
        if progress >= 1:
            break
        optimizer.lr = learning_rate(progress, args.lr, args.warmup)
        x, y = train.random_batch(args.batch, rng)
        loss = loss_fn(model(to_tensor(x, device)), to_tensor(y.reshape(-1), device))
        optimizer.reset_grad()
        loss.backward()
        optimizer.step()
        recent.append(float(loss.numpy()))  # reading the loss also synchronizes the step
        step += 1
        if not math.isfinite(recent[-1]):
            raise SystemExit(f"loss diverged at step {step}")
        if step % args.eval_every == 0:
            pause_start = time.perf_counter()
            train_time = pause_start - start - paused
            val_loss = evaluate(model, val, device, args.batch, args.eval_batches, seed=1234)
            row = {"step": step, "time_s": round(train_time, 2), "lr": optimizer.lr,
                   "train_loss": float(np.mean(recent)), "val_loss": val_loss}
            log["history"].append(row)
            recent = []
            print(f"step {step:5d}  {train_time:6.1f}s  lr {optimizer.lr:.2e}  "
                  f"train {row['train_loss']:.4f}  val {val_loss:.4f}", flush=True)
            # Checkpoint as we go so an interrupted run still leaves usable weights.
            args.weights.parent.mkdir(parents=True, exist_ok=True)
            model.save(args.weights, train.vocab.chars, {"step": step})
            paused += time.perf_counter() - pause_start
    synchronize(device)
    train_time = time.perf_counter() - start - paused

    final_train = evaluate(model, train, device, args.batch, args.final_eval_batches, seed=99)
    final_val = evaluate(model, val, device, args.batch, args.final_eval_batches, seed=1234)
    args.weights.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.weights, train.vocab.chars, {"step": step, "val_loss": final_val})
    log.update({
        "steps": step, "train_time_s": train_time, "steps_per_s": step / train_time,
        "tokens_per_s": step * args.batch * args.seq_len / train_time,
        "final_train_loss": final_train, "final_val_loss": final_val,
        "final_eval": f"{args.final_eval_batches} random windows of {args.batch}x{args.seq_len}",
        "weights": str(args.weights),
    })
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text(json.dumps(log, indent=2) + "\n")
    print(f"done: {step} steps in {train_time:.0f}s ({step / train_time:.2f} steps/s); "
          f"train loss {final_train:.4f}, val loss {final_val:.4f}; saved {args.weights} and {args.log}")


if __name__ == "__main__":
    main()
