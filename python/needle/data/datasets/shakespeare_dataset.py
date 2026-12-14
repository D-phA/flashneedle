"""char-level tinyshakespeare for the generation demo.

~1.1M chars (karpathy's char-rnn input.txt), downloaded once into a gitignored
data dir. one token per char. first 90% = train, last 10% = val (no overlap).
"""
import os
import urllib.request

import numpy as np

from ..data_basic import Dataset

__all__ = ["TINY_SHAKESPEARE_URL", "download_tinyshakespeare", "CharVocab", "ShakespeareDataset"]

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt")


def download_tinyshakespeare(data_dir):
    """path to data_dir/input.txt; downloads on first use."""
    path = os.path.join(data_dir, "input.txt")
    if not os.path.exists(path):
        os.makedirs(data_dir, exist_ok=True)
        partial = path + ".part"
        urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, partial)
        os.replace(partial, path)  # no truncated file on a failed download
    return path


class CharVocab:
    """char <-> id table, sorted by code point (reproducible)."""

    def __init__(self, chars):
        self.chars = sorted(set(chars))
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    def __len__(self):
        return len(self.chars)

    def encode(self, text):
        unknown = sorted(set(text) - set(self.stoi))
        if unknown:
            raise ValueError(f"characters not in the vocabulary: {unknown!r}")
        return [self.stoi[c] for c in text]

    def decode(self, ids):
        return "".join(self.chars[int(i)] for i in ids)


class ShakespeareDataset(Dataset):
    """next-char windows: item i = (x, y), x = seq_len chars at offset i, y = x shifted by one.

    random_batch draws (B, T) windows at random offsets (what the trainer uses).
    """

    def __init__(self, data_dir, split="train", seq_len=128, train_fraction=0.9):
        if split not in ("train", "val"):
            raise ValueError("split must be 'train' or 'val'")
        super().__init__()
        with open(download_tinyshakespeare(data_dir), encoding="utf-8") as f:
            text = f.read()
        # vocab over the whole corpus so train/val share ids
        self.vocab = CharVocab(text)
        cut = int(len(text) * train_fraction)
        self.text = text[:cut] if split == "train" else text[cut:]
        self.ids = np.array(self.vocab.encode(self.text), dtype=np.int64)
        self.seq_len = seq_len
        if len(self.ids) <= seq_len + 1:
            raise ValueError("split is shorter than one training window")

    def __len__(self):
        return len(self.ids) - self.seq_len

    def __getitem__(self, index):
        window = self.ids[index:index + self.seq_len + 1]
        return window[:-1], window[1:]

    def random_batch(self, batch_size, rng):
        """int64 x, y of shape (batch_size, seq_len) from random offsets."""
        starts = rng.integers(0, len(self), size=batch_size)
        rows = np.stack([self.ids[s:s + self.seq_len + 1] for s in starts])
        return rows[:, :-1], rows[:, 1:]
