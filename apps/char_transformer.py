"""Character-level transformer LM built from needle modules.

    token ids -> nn.Embedding -> nn.Transformer (learned positions, causal flash attn)
              -> LayerNorm -> nn.Linear head -> next-char logits

`forward` is the full-sequence path (training); `step` runs the same weights incrementally
through a kv cache for generation.
"""
import json

import numpy as np

import needle as ndl
from needle import nn


class CharTransformer(nn.Module):
    def __init__(self, vocab_size, *, d_model=192, num_layers=3, num_head=6, dim_head=32,
                 hidden_size=None, max_len=1024, device=None, dtype="float32"):
        super().__init__()
        # kept so save/load can rebuild the same architecture
        self.config = {"vocab_size": vocab_size, "d_model": d_model, "num_layers": num_layers,
                       "num_head": num_head, "dim_head": dim_head,
                       "hidden_size": hidden_size or 4 * d_model, "max_len": max_len}
        self.embedding = nn.Embedding(vocab_size, d_model, device=device, dtype=dtype)
        # dropout=0 keeps us on the fused flash kernel (attn dropout falls back to dense)
        self.transformer = nn.Transformer(
            d_model, self.config["hidden_size"], num_layers, num_head=num_head,
            dim_head=dim_head, dropout=0.0, causal=True, batch_first=True,
            sequence_len=max_len, attention_backend="flash", device=device, dtype=dtype)
        # layers are pre-norm and end on a residual add, so one more norm before the head
        self.final_norm = nn.LayerNorm1d(d_model, device=device, dtype=dtype)
        self.head = nn.Linear(d_model, vocab_size, device=device, dtype=dtype)

    def _logits(self, hidden):
        """(B, T, d_model) hidden states -> (B*T, vocab) logits."""
        b, t, d = hidden.shape
        return self.head(self.final_norm(hidden.reshape((b * t, d))))

    def forward(self, x):
        """Full-sequence pass. ``x``: (B, T) float32 token ids. Returns (B*T, vocab) logits."""
        hidden, _ = self.transformer(self.embedding(x))
        return self._logits(hidden)

    def create_cache(self, batch_size, *, max_seq_len, layout="contiguous", page_size=16):
        """One KV cache per layer, contiguous or paged (python/needle/kv_cache.py)."""
        return self.transformer.create_cache(batch_size, max_seq_len=max_seq_len, layout=layout,
                                             page_size=page_size)

    def step(self, x, cache, *, num_splits=1):
        """Incremental pass: only the new tokens x (B, t) run, earlier k/v come from the cache.
        prefill: t = prompt length, decode: t = 1. returns (B, t, vocab) logits.
        needs eval() + ndl.no_grad()."""
        b, t = x.shape
        hidden, _ = self.transformer.forward_cached(self.embedding(x), cache,
                                                    num_splits=num_splits)
        return self._logits(hidden).reshape((b, t, self.config["vocab_size"]))

    # checkpoint = .npz of parameters (in parameters() order) + arch/vocab as a json string, no pickle
    def save(self, path, vocab_chars, extra=None):
        arrays = {f"param_{i:03d}": p.numpy() for i, p in enumerate(self.parameters())}
        meta = {"config": self.config, "vocab": "".join(vocab_chars), **(extra or {})}
        np.savez(path, __meta__=np.array(json.dumps(meta)), **arrays)

    @classmethod
    def load(cls, path, device=None):
        """Return ``(model, meta)`` with the saved weights on ``device``."""
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["__meta__"]))
            model = cls(device=device, **meta["config"])
            params = model.parameters()
            names = sorted(k for k in data.files if k.startswith("param_"))
            if len(names) != len(params):
                raise ValueError(f"checkpoint has {len(names)} arrays, model {len(params)}")
            for p, name in zip(params, names):
                if data[name].shape != p.shape:
                    raise ValueError(f"{name}: shape {data[name].shape} != {p.shape}")
                p.data = ndl.Tensor(data[name], device=device, dtype="float32",
                                    requires_grad=False)
        return model, meta
