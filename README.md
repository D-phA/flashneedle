# FlashNeedle

Fused attention, a paged KV cache and a fast decode step for *needle*, the small deep learning library students build
in CMU's 10-414/714 Deep Learning Systems. Runs on CUDA and Apple Metal, with no cuBLAS, cuDNN, MPS or Accelerate.

By Daphne Avkarogullari and Matthew Wei, Fall 2026. The full write-up is in [docs/report.md](docs/report.md).

**This repo is here to be read, not used.** All rights are reserved (see [LICENSE](LICENSE)), and some parts are left out
on purpose: see [What is not here, and why](#what-is-not-here-and-why).

![Complete-model latency and one decode step on an NVIDIA B200](docs/figures/b200_model_latency.png)

Generating 128 tokens with 2-layer transformers on an NVIDIA B200:

| | width, batch, prompt | FlashNeedle | PyTorch 2.8 + FlashAttention | our needle before the decode work |
|---|---|---|---|---|
| short-single | 1024, 1, 128 | **20.3 ms** | 71.8 ms | 324 ms |
| short-batch | 1024, 8, 128 | **27.8 ms** | 79.8 ms | 339 ms |
| wide-batch | 2048, 8, 128 | **49.7 ms** | 98.3 ms | 571 ms |
| long-prefill | 2048, 1, 2048 | **40.3 ms** | 83.4 ms | 600 ms |

PyTorch runs eagerly here, so it pays a launch cost per operation that our replayed step avoids; PyTorch with CUDA graphs
would be a closer race. Its prompt processing is still 1.5 to 1.9× faster than ours.

## What's in it

- **Fused attention, forward and backward** (`attention_cuda.cuh`, `ops_attention.py`): online softmax, so the T × T matrix
  is never stored. Gradients recompute it tile by tile from one saved number per row, and are deterministic.
- **KV cache** (`kv_cache.h`, `kv_cache.py`): contiguous or paged, 32/16-bit or INT8, ragged batches, and attention split
  over key ranges with an exact log-sum-exp merge. 16 splits make a decode step over 8,192 tokens 12× faster.
- **Attention kernels for one query and for prompts** (`attention_decode.cuh`, `attention_prefill.cuh`).
- **Matrix multiplies for 1 to 8 rows and for prompts** (`matmul_skinny.cuh`, `matmul_wide.cuh`), with bias, ReLU and
  residual folded into the store (`matmul_epilogue.cuh`).
- **Replayed decode steps** (`decode_graph.py`, `decode_graph.cuh`): each step is captured once as a CUDA graph and then
  launched with one call, with bit-identical output.
- **A caching allocator with asynchronous uploads** (`cuda_runtime.cuh`): no allocations in a warm step.
- **Fused LayerNorm** (`layernorm_cuda.cuh`).
- **A Metal backend** (`ndarray_backend_metal.mm`, `metal_*.h`), described next.

## What we did on Metal

The CUDA work is the main project. We ported part of it to Apple GPUs to learn Metal and to see which ideas carry over.

- **Attention, forward and backward,** with the same online softmax and the same two-pass gradients. On an M5 Max it is 5×,
  14× and 17× faster than needle's original attention at 512, 2,048 and 4,096 tokens, and the memory kept for the backward
  pass at 2,048 tokens drops from 900 MiB to 4 MiB.
- **The paged KV cache with split attention.** 16 splits take one decode step over 8,192 tokens from 4.1 to 0.45 ms.
- **Matrix multiply and 16-bit attention on Apple's matrix units** (`simdgroup_matrix`), and a fused LayerNorm.
- **Scheduling.** Metal records work into command buffers and the GPU only starts once one is handed over, so we hand them
  over early whenever the GPU is about to run dry.

Tiling, the online softmax and the exact split-and-merge carried over almost unchanged. Replaying a decode step did not: we
found no drop-in equivalent of CUDA graphs, so on Metal every step still launches its kernels one by one from Python.

![Fused and original attention on an Apple M5 Max: time and memory](docs/figures/metal_attention.png)

## What is not here, and why

| Left out | Why |
|---|---|
| needle itself: autograd, the NDArray class, modules, optimizers, the CPU backend and the base CUDA file | It is coursework. Publishing it would publish homework answers, which the course does not allow. |
| The layers' own cached forward passes | They follow the homework's transformer closely. |
| Our general CUDA matrix multiplies, and our strided copy, elementwise and reduction kernels | We wrote them for the project, but they do the same job as a homework question, so they could serve as an answer to it. |
| The Metal versions of those basic operations: fill, copy, assignment, elementwise, reductions, row lookup and the plain matrix multiply | No homework asks for Metal, but the logic is the same as in the CUDA homework, so we are holding them back too. |

So the code here does not run by itself. `link.py` is how we join it with our private copy of needle, and
[docs/needle-interface.md](docs/needle-interface.md) describes the seam between the two:

```sh
python link.py --needle ../path/to/private/needle --metal    # or --cuda; no flag = CPU only
```

The measurements were taken before we split the code into these two parts. The CPU and Metal tests pass on the joined
version; the CUDA build has not been rerun since the split.

## Layout

| | |
|---|---|
| `src/` | CUDA (`*.cuh`), Metal (`metal_*`, `*.mm`) and shared C++ |
| `python/needle/` | only the files we added to needle |
| `apps/` | TinyShakespeare training and generation |
| `tests/` | checks against 64-bit NumPy references, finite differences, and bit-for-bit comparisons between kernels |
| `benchmarks/` | attention, KV cache, matrix multiply and whole-model timing |

## Rights

Copyright (c) 2026 Daphne Avkarogullari and Matthew Wei. All rights reserved. No license is granted to use, copy, modify or
redistribute this code. If you are taking 10-414/714, please do your own work.

## References

[FlashAttention](https://arxiv.org/abs/2205.14135), [FlashAttention-2](https://arxiv.org/abs/2307.08691),
[Flash-Decoding](https://crfm.stanford.edu/2023/10/12/flashdecoding.html),
[PagedAttention](https://arxiv.org/abs/2309.06180), [FlashInfer](https://arxiv.org/abs/2501.01005). Full list in the report.
