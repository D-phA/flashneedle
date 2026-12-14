"""Generation demo: KV-cache greedy decoding must equal cache-free decoding.

Tiny random-weight CharTransformer on every native device (cpu/cuda/metal; KVCache has no
cpu_numpy). Contiguous or paged cache, with/without split-KV: same tokens as re-running the full
sequence, next-token logits within 1e-4 every step.
"""
import os

import numpy as np
import pytest

import needle as ndl
from char_transformer import CharTransformer
from generate import Sampler, generate_cached, generate_uncached

VOCAB, NEW_TOKENS = 13, 20
PROMPT = [1, 5, 2, 7, 3, 3, 9]  # 7 tokens: with page_size=4 the prompt already spans two pages


@pytest.fixture(params=["cpu", "cuda", "metal"])
def cache_device(request):
    device = getattr(ndl, request.param)()
    if not device.enabled():
        if os.environ.get(f"NEEDLE_REQUIRE_{request.param.upper()}") == "1":
            pytest.fail(f"{request.param} validation required but backend unavailable")
        pytest.skip(f"{request.param} backend unavailable")
    return device


def tiny_model(device):
    np.random.seed(0)
    model = CharTransformer(VOCAB, d_model=16, num_layers=2, num_head=2, dim_head=8,
                            max_len=48, device=device)
    model.eval()
    return model


@pytest.mark.parametrize("splits", [1, 3])
@pytest.mark.parametrize("layout", ["contiguous", "paged"])
def test_cached_greedy_generation_matches_uncached(cache_device, layout, splits):
    device = cache_device
    model = tiny_model(device)
    with ndl.no_grad():
        ref_tokens, ref_logits, _ = generate_uncached(model, PROMPT, NEW_TOKENS, Sampler("greedy"), device)
        tokens, logits, _ = generate_cached(model, PROMPT, NEW_TOKENS, Sampler("greedy"), device,
                                            layout=layout, splits=splits, page_size=4)
    assert logits.shape == ref_logits.shape == (NEW_TOKENS, VOCAB)
    assert tokens == ref_tokens
    np.testing.assert_allclose(logits, ref_logits, rtol=0, atol=1e-4)


def test_topk_sampler_is_seeded_and_stays_in_top_k():
    logits = np.array([0.1, 3.0, -1.0, 2.5, 0.0, 2.9], dtype=np.float32)
    draws = [Sampler("topk", top_k=3, temperature=0.8, seed=7)(logits) for _ in range(2)]
    assert draws[0] == draws[1]                      # same seed, same first draw
    sampler = Sampler("topk", top_k=3, temperature=0.8, seed=0)
    assert {sampler(logits) for _ in range(200)} <= {1, 3, 5}
    assert Sampler("greedy")(logits) == 1


def test_checkpoint_round_trip(tmp_path):
    device = ndl.cpu()
    model = tiny_model(device)
    path = tmp_path / "tiny.npz"
    model.save(path, "abcdefghijklm", {"step": 3})
    loaded, meta = CharTransformer.load(path, device=device)
    assert meta["vocab"] == "abcdefghijklm" and meta["step"] == 3
    for a, b in zip(model.parameters(), loaded.parameters()):
        np.testing.assert_array_equal(a.numpy(), b.numpy())


def test_char_vocab_round_trip():
    vocab = ndl.data.CharVocab("To be, or not to be")
    assert vocab.decode(vocab.encode("not to be")) == "not to be"
    with pytest.raises(ValueError):
        vocab.encode("Z")
