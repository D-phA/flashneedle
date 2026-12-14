# FlashNeedle: FlashAttention, a Paged KV Cache and Fast Decoding in needle, on CUDA and Apple Metal

Daphne Avkarogullari and Matthew Wei. Final project for CMU 10-414/714 Deep Learning Systems, Fall 2026.

needle is the deep learning library students build in the course. Its source is coursework and is not part of this repository.

## Introduction

When a transformer generates text, most of the time goes to two things: attention over a context that keeps growing, and a long string of tiny decode steps, one per token. needle, as we finished it in Homework 4, is slow at both. Its attention builds the full T × T score matrix, a softmax and a second product as separate ops (about 23 kernel launches per attention call). With four unfused LayerNorms and the projections, one transformer layer takes about 100 launches, and at 2,048 tokens with 8 heads each T × T intermediate is 128 MiB. needle also has no KV cache, so producing token t+1 re-runs the model over all t previous tokens.

**Why we picked this, and what we wanted to learn.** Our Homework 4 transformer worked but was slow and memory-hungry, and making a real model fast on real hardware is the systems half of this course: tiling and shared memory (Lectures 10–13), attention and KV caching (17–18), memory budgets (19) and operator fusion (23–24). We wanted to understand three things: how much of transformer inference is limited by memory traffic and kernel launches rather than arithmetic, whether kernels we write ourselves inside needle can get anywhere near PyTorch on the same GPU, and what actually matters when a model generates text one token at a time. We treated the project as an exploration: every idea was measured against the version it replaced and kept only if it helped.

Our proposal promised four CUDA kernels inside needle to fix this. The table below shows where each piece ended up:

| Proposed | What we built |
|---|---|
| K1: strided batched matmul | `ops.batched_matmul`, plus our own tiled GEMMs for every matmul in the CUDA backend (cuBLAS was our original plan there, but the course doesn't allow vendor libraries) |
| K2: fused softmax and LayerNorm | softmax fused into the attention kernel itself (online softmax) rather than a standalone op, and fused LayerNorm kernels for inference (warp-per-row, then row-parallel); training still uses the composed LayerNorm |
| K3: FlashAttention forward | `ops.flash_attention`, forward **and** backward (a stretch goal), with FP16/BF16 Tensor Core forwards (WMMA, another stretch goal) |
| K4: KV cache and decode attention | `ndl.KVCache` and `Transformer.forward_cached`, with split-KV decode attention and a **paged** layout (a stretch goal) |
| model switch `attn_impl` | `attention_backend="dense"` or `"flash"` on `nn.MultiHeadAttention` and `nn.Transformer` |
| stretch: INT8 weight-only decode kernel | not built; we added opt-in INT8 *KV-cache* storage instead |
| measured on a Colab GPU | final results on a rented NVIDIA B200 |

Two things weren't in the proposal. The big one is the **decode-step work on CUDA**. Once the kernels worked, our TA suggested trying to beat PyTorch, so we went after the whole decode step: skinny GEMMs for 1–8 rows, row-parallel LayerNorm, a caching allocator, faster decode attention and CUDA-graph replay of each step. That's where most of our speedup comes from. The small one is a **port of the attention and cache operators to Apple Metal** (`ndl.metal()`), which we did mostly to learn Metal.

We train a small character-level transformer on TinyShakespeare in needle and generate text with it through the KV cache. Every kernel in the execution path is ours: no cuBLAS, cuDNN, CUTLASS, Metal Performance Shaders or Accelerate. PyTorch only appears as an outside reference.

Our main result: on an NVIDIA B200, complete 2-layer models generating 128 tokens take 20.3–49.7 ms per request with our final defaults. This is 2.0–3.5× faster than PyTorch 2.8 eager with FlashAttention, and 11–16× faster than our earlier needle stack (which already had the caching allocator and single-query decode attention, but none of the later decode-step work).

## Background

**Why attention is memory-bound.** Attention [8] is O = softmax(QKᵀ/√d)V. The textbook version (and needle's) materializes S = QKᵀ and P = softmax(S), both T × T per head, so memory and DRAM traffic grow with T² even though the output is only T × d.

**FlashAttention** [1, 2] gets the exact same answer one tile of keys at a time. A row's softmax needs two things: the row's largest score (so exp() doesn't overflow) and its denominator Σⱼ exp(sⱼ − max). The online softmax [3] keeps both as running values: the largest score seen so far and the denominator so far. When a new tile has a bigger score, the old denominator and the partial weighted sum of V get rescaled by exp(old max − new max). At the end, weighted sum ÷ denominator is exactly standard softmax attention. Only O and each row's log-sum-exp (LSE) are saved, and backward recomputes P from them.

**Decoding.** During generation each new token attends to every earlier key and value. Caching K and V means a step only projects the new token, but what's left is one query row per head: memory-bound, and too little work to fill a big GPU. **Flash-Decoding** [4] splits the cached sequence across thread blocks and merges the partial results exactly using their LSEs. **PagedAttention** [5] stores the cache in fixed-size pages from a shared pool, found through a per-sequence page table, so requests of different lengths share memory without fragmenting it.

**How PyTorch and JAX do it.** PyTorch's `scaled_dot_product_attention` dispatches to fused FlashAttention-2, memory-efficient or cuDNN kernels (with an unfused fallback). Core PyTorch has no KV cache; serving engines like vLLM [5] and FlashInfer [6] add paged caches and decode kernels. JAX has `jax.nn.dot_product_attention` and Pallas FlashAttention kernels. We built the equivalent pieces directly in needle.

## Architecture and design

### Building the system step by step

We started from our own Homework 4 Extra needle (its transformer and CUDA backend) and first built the two things everything else leaned on: tests against FP64 NumPy references and a timing harness (warm-up, synchronization, medians). From then on every step followed the same loop: build it, test it, then benchmark it against the version before.

Fused attention came first, as an opt-in FP32 forward and backward checked against the dense path, then as the transformer's `flash` backend, and later with 16-bit storage and Tensor Core forwards. The KV cache followed the same path: a contiguous cache and `forward_cached`, checked token for token against full recomputation, then split-KV decode with the LSE merge, then the paged layout. Our first GEMMs and tests used cuBLAS; when we found out vendor libraries weren't allowed, we replaced every GEMM with our own kernels.

With everything correct, our TA suggested aiming to beat PyTorch, which turned into the decode-step loop below: profile, test one hypothesis at a time, and keep a change only if the tests pass and the whole model gets faster. In order, that gave us the caching allocator, single-query decode attention, skinny decode GEMMs, row LayerNorm and CUDA-graph replay, then row-group decode attention, tiled prompt attention and a wide GEMM, and finally the fused epilogue and grouped Q/K/V projections.

Metal grew in two steps. By the video we had the backend with fused attention and the paged split-KV cache, but only plain kernels that didn't use Apple's matrix units, so we could benchmark attention and the prompt but not generation. We didn't go further then because we weren't yet familiar with Metal's tooling and had to learn how to do these things there. After the video we added the `simdgroup_matrix` GEMM and 16-bit attention and command-buffer batching, and then trained and generated with the TinyShakespeare model on Metal.

### The fused attention op

`ops.flash_attention(q, k, v, *, causal=True, scale=None, precision="float32", kernel="simt")` returns the attention output O. Inside, it's a needle `TensorTupleOp` (`_FlashAttention`) that computes `(O, LSE)`; LSE stays on the graph node for the backward kernel. `nn.MultiHeadAttention(attention_backend="flash")` and `nn.Transformer` use it, and the dense path stays as the reference and for dropout or returned attention weights. The contract:
- `(B, H, T, d)` inputs with d from 1 to 256;
- grouped-query attention [7] (Hq a multiple of Hkv);
- strided views read in place, with no `compact()`;
- a bottom-right causal mask (key j visible to query i when j ≤ i + Tk − Tq), so one op serves both the prompt and decode.

General storage stays FP32. `precision="float16"/"bfloat16"` packs Q/K/V into real two-byte storage, with FP32 accumulation, output and gradients, and `kernel="wmma"` or `"sm100"` picks a Tensor Core forward. Nothing silently lowers precision.

On CUDA the portable kernel gives each query row one warp: keys and values are staged in shared memory 32 at a time, each score is a warp-wide dot product, and causal tiles above the diagonal are skipped. The Tensor Core forward (WMMA FP16/BF16) [9] works on 64 query rows × 16 keys per step. The Blackwell version uses `tcgen05` for FlashAttention-4's core tile loop, not its full asynchronous pipeline.

Backward recomputes each tile's probabilities from the saved LSE in two kernels: one accumulates dQ per query block, the other dK and dV per key block. That split avoids floating-point atomics, so gradients are deterministic, and grouped-query gradients get reduced onto the shared KV heads. Higher-order gradients raise an error instead of returning something wrong.

### The KV cache

`ndl.KVCache(batch_size, num_kv_heads, head_dim, max_seq_len, *, precision, layout, page_size, quantization)` reserves its pool once: either `[B, Hkv, max_seq_len, d]` or `[pages, Hkv, page_size, d]` plus a logical-to-physical page table. Attention loads tiles straight through the page table, without gathering the cache first, and resetting a slot puts its pages back on a free list.

`cache.attend(q, num_splits=S)` runs S producer blocks per head over disjoint parts of the cache, each writing a normalized partial output Oₛ and its LSE. A merge kernel then computes m = maxₛ LSEₛ, wₛ = exp(LSEₛ − m) and O = Σ wₛOₛ / Σ wₛ; empty splits contribute zero, and S = 1 skips the merge. Appends round FP16/BF16 storage once on the way in, so the cache never silently drifts in precision, and there's an opt-in grouped INT8 format (absmax/127 per group of 64, one FP32 scale each). Positions are tracked per slot, so one batch can hold requests of different lengths:

```python
model = nn.Transformer(256, 1024, 4, num_head=8, dim_head=32, device=ndl.cuda(),
                       batch_first=True, attention_backend="flash", sequence_len=4096)
model.eval()
with ndl.no_grad():
    cache = model.create_cache(1, max_seq_len=4096, layout="paged")
    hidden, cache = model.forward_cached(prompt, cache)       # prompt: fused attention
    hidden, cache = model.forward_cached(next_token, cache)   # decode: one new token against the cache
```

### Getting the decode step fast on CUDA

Because the course does not allow vendor libraries such as cuBLAS, we replaced every library GEMM with our own FP32 kernels:
- a view-aware tiled kernel;
- register-blocked and pipelined variants;
- a 128 × 128 tile for long prompts;
- a split-K "skinny" kernel for the 1–8 rows of a decode step.

At that point the model was correct but not fast, so we tuned the whole decode step. We wrote each idea down as a hypothesis with a fixed numerical tolerance and made it switchable. This showed that the decode step was limited mostly by host time and launch gaps, not math: in an eager step on the B200 the GPU was busy only 28–34% of the wall time, and the rest went to Python dispatch and about 40 kernel launches. That is why graph replay [9] ended up being the single biggest win. After replay, the decode GEMMs became the largest cost (50–69% of a step). They still reached only 1.8–4.1 TB/s of the B200's ~8 TB/s, because a GEMM with 1–8 rows does not give the GPU enough independent work:

| Step | What we tried | What happened | Decision |
|---|---|---|---|
| allocator | cache GPU blocks instead of `cudaMalloc` per op; async metadata upload | no allocations in a warm step | default |
| decode attention | single-query kernel, then row groups with several cache loads in flight | 10.7× faster than the general kernel (B200) | default |
| decode GEMMs | split-K skinny GEMM for 1–8 rows | 2.1–2.4× faster GEMMs, −24 to −35% model latency (B200) | default |
| LayerNorm | one block per row, Q/K/V share one set of statistics | 7.7–8.5× faster LayerNorm (B200) | default |
| replay | capture each decode step as a CUDA graph, replay it | −17 to −53% model latency, identical outputs (B200) | default |
| prompt | tiled prompt attention, 128 × 128 GEMM tiles | on by default in the B200 results | default |
| decode epilogue, Q/K/V | bias/ReLU/residual in the GEMM store; Q, K, V projections in one launch | −1.5 to −5% and −4 to −13% (B200) | default at decode sizes |
| one-launch GEMM, INT8 cache | one-launch skinny GEMM; INT8 KV storage | GEMM slower everywhere; INT8 roughly halves the FP16 cache but is slower | rejected / opt-in |

Replay lives in `python/needle/decode_graph.py`: `Transformer.forward_cached` captures one decode step (one new token per row) as a CUDA graph with fixed input buffers and a private memory pool. Each replay advances the cache lengths and page tables on the host, copies the new token in and launches the graph, which runs the same kernels in the same order as the eager step, so the output is bit-identical; anything the graph can't handle (more than one new token, INT8 storage, non-CUDA devices) falls back to eager.

### Alternatives we tried

- **One fixed split count:** doesn't fit both short and long caches, so it stays a parameter.
- **Paged-only:** paging costs a page-table lookup per tile, so we kept both layouts.
- **Tensor Cores for decode:** the B200 `tcgen05` kernel was slower than SIMT on 3 of 4 one-row decode shapes, so it stays an opt-in for the prompt.
- **Library GEMMs (cuBLAS, MPS):** not allowed, so we wrote our own.

### A side addition: Apple Metal

The Metal backend (`ndl.metal()`) is an Objective-C++ module with the same contract as the CUDA one, so needle's Python code runs on it unchanged. It has the fused attention forward and two-pass backward, the paged split-KV cache, a fused inference LayerNorm, and a GEMM and 16-bit attention on Apple's matrix units (`simdgroup_matrix`, the counterpart of Tensor Cores). It doesn't have the CUDA decode-step work: no replay, skinny GEMMs, row LayerNorm or decode-attention kernels. We did the port to get experience with Metal and to see how it, and the resources available for learning it, differ from CUDA. Running locally and for free on a Mac is a real advantage, but we also hit its limits: we didn't find a drop-in equivalent of CUDA graphs (indirect command buffers are the closest), so on Metal every decode step still launches its kernels one at a time from Python.

## Evaluation

### Correctness

Every operator is tested against independent FP64 NumPy references, never against another of our kernels.
- **Attention:** outputs and Q/K/V gradients (including finite differences) over odd head widths, lengths that aren't tile multiples, Tq ≠ Tk, grouped-query attention, strided views and huge logits. 16-bit paths are checked against an FP64 reference computed on inputs already rounded to FP16/BF16, so the tolerance only has to cover accumulation, not storage rounding.
- **Cache:** cached decoding against a full forward over the same prefix, across both layouts, ragged batches, recycled pages and every storage format.
- **B200:** the CUDA code passed 2,909 tests, and compute-sanitizer memcheck and synccheck were clean over 1,093 tests each, plus racecheck on the new kernels. Most of the decode-step kernels we made default (row-group decode attention, 32-bit index arithmetic for strided views, the fused epilogue, grouped Q/K/V) are also tested bit for bit against the kernel they replaced, so turning them on can't quietly change results.
- **Mac:** with Metal required, the full suite passes 1,961 tests (797 of them on the Metal device), and the Metal tests also pass with Apple's API and shader validation layers on.

### Using it in a model

We trained a character-level transformer on TinyShakespeare entirely in needle (`apps/train_shakespeare.py`): 2.0M parameters (4 layers, width 192, 6 heads), with fused attention in forward and backprop. It reached a validation loss of 1.68 nats per character after 15 minutes on our Apple M5 Max laptop (the Metal backend; the same script runs with `--device cuda`). `apps/generate.py` samples from it through the KV cache:

```text
ROMEO:
You may mestle that in thy heart man,
I have my lords and like with shall hence.
```

With greedy decoding, cached generation in both the contiguous and paged layouts (1 or 4 splits) picks exactly the same tokens as full recomputation, and the logits agree within 5.5 × 10⁻⁵.

### Performance

**Method.** Timings are medians of synchronized wall-clock samples after warm-up; our NVIDIA model timings are the median of three processes (PyTorch and legacy ran only in the first process). Every timed run is first checked against a reference. The model workloads are 2-layer transformers (MLP 4× wider, BF16 KV cache, FP32 otherwise, TF32 off) generating 128 tokens:

| Case | Width / heads × head dim | Batch | Prompt → output tokens |
|---|---|---|---|
| short-single | 1024 / 16 × 64 | 1 | 128 → 128 |
| short-batch | 1024 / 8 × 128 | 8 | 128 → 128 |
| wide-batch | 2048 / 32 × 64 | 8 | 128 → 128 |
| long-prefill | 2048 / 16 × 128 | 1 | 2048 → 128 |

The baselines:
- **PyTorch 2.8:** runs the same architecture eagerly, with SDPA forced to FlashAttention on BF16.
- **"Legacy":** our needle stack right before the decode-step work.

![Complete-model latency and one decode step on an NVIDIA B200](figures/b200_model_latency.png)

*Figure 1. Complete-model latency and one decode step on an NVIDIA B200.*

**Complete models on Blackwell (Figure 1).** On the B200 our defaults take 20.3–49.7 ms per request, against PyTorch's 71.8–98.3 ms and legacy's 324–600 ms. We also win on four larger held-out cases (45–73% less time). Almost all of that comes from decoding: a replayed step costs 148–342 µs, against 559–741 µs for PyTorch's eager step. PyTorch still processes the prompt 1.5–1.9× faster, mostly because of our FP32 GEMMs.

The margin also depends on the machine. On a second B200 host, PyTorch's eager decode step was 1.5–2.1× faster than on the host used for Figure 1, and with the same older defaults our held-out margins were 29–63% on one host but only 9–34% on another.

![Split-KV decode time against the number of splits](figures/split_kv_decode.png)

*Figure 2. Split-KV decode time against the number of splits.*

**Split-KV decode (Figure 2).** For one new token over an 8,192-token paged cache, using 16 KV splits per head cuts append + attention + merge from 4.01 to 0.34 ms on the B200 (12×). The Metal port shows the same shape with an FP32 cache (4.1 to 0.45 ms on the M5 Max, 9×), and there 32 splits are no faster than 16: once the GPU has enough work, extra splits only add merge cost.

### Metal results (the side addition)

![Fused and original attention on an Apple M5 Max: time and memory](figures/metal_attention.png)

*Figure 3. Fused and original attention on an Apple M5 Max: time and memory.*

**Fused vs needle's original attention (Figure 3).** On the M5 Max, for causal attention with 8 heads of width 64, the fused forward is 5×, 14× and 17× faster than needle's original attention at 512, 2,048 and 4,096 tokens, and memory kept for backprop at 2,048 tokens drops from 900 MiB to 4 MiB. The KV cache makes a 4-layer model 1.9–4.0× faster per token than recomputing the prefix.

![The same models on Metal and CUDA](figures/parity_models.png)

*Figure 4. The same models on Metal and CUDA.*

**Metal vs CUDA on the same work (Figure 4).** We ran the same benchmark suite on both GPUs. In the matched configuration CUDA skips what Metal lacks: graph replay and the decode-step kernels. One decode step:

| Case | Metal, M5 Max (matched) | CUDA, B200 (matched) | CUDA, B200 (defaults) | PyTorch, B200 |
|---|---|---|---|---|
| short-single | 2.43 ms | 2.63 ms | 0.15 ms | 0.57 ms |
| short-batch | 2.65 ms | 2.79 ms | 0.20 ms | 0.72 ms |
| wide-batch | 5.00 ms | 6.53 ms | 0.34 ms | 0.76 ms |
| long-prefill | 4.91 ms | 7.67 ms | 0.22 ms | 0.60 ms |

With the same features, a step takes 2.43–5.00 ms on the M5 Max and 2.63–7.67 ms on the B200, so the laptop GPU keeps up with the B200 and is faster on the two larger cases: an eager step is dominated by per-kernel overhead rather than by the hardware. CUDA's decode-step work removes that overhead and makes the B200 step another 14–34× faster. Both GPUs also train the TinyShakespeare model in needle: validation loss 1.67–1.68 after 15 minutes on the M5 Max (two runs; 13,329 tokens/s) and 1.54 after 15 minutes on the B200 (35,921 tokens/s). Generating from the trained model through the paged cache, the M5 Max produces 889 tokens/s (592 without the cache) and the B200 4,339 (514 without), with cached tokens identical to full recomputation on both.

## Discussion and limitations

**What works.** Exact fused attention with deterministic gradients, a paged split-KV cache that matches full recomputation, and a decode step that beats eager PyTorch on every workload we tried.

**What doesn't work yet.**
- **PyTorch baseline:** it's eager, so it pays per-launch host costs that our replay removes; PyTorch with CUDA graphs would narrow the gap.
- **Where PyTorch is still faster:** PyTorch is still faster at the prompt, and FlashInfer beat us on single-layer attention.
- **Our simplest fused kernel on the B200:** in an attention-only microbenchmark, the portable FP32 fused kernel (one warp per query row, no Tensor Cores) is no faster than needle's unfused attention from 1,024 tokens up (0.8–0.9×), because the unfused path now runs on our fast GEMMs and the B200's bandwidth makes storing the T × T matrices cheap. The model uses the tiled prompt and decode kernels instead.
- **Testing gaps:** racecheck only covers selected kernels, and we never timed the original homework code on these models.
- **NaN handling:** GPU `maximum` and the decode merge treat NaN as missing rather than propagating it.
- **Demo model:** small and briefly trained, so its text is Shakespeare-shaped but misspelled.

**What we learned.**
- **Speed was mostly about bytes and launches, not math.** Fusing attention cut memory by orders of magnitude, and the biggest decode win (graph replay) didn't touch a single FLOP.
- **Measuring is half the work.** Results shifted enough between machines that we only trust comparisons made on the same machine in the same run, against a checked reference.
- **The ideas transfer, the details don't.** Porting to Metal reused tiling, online softmax and split-KV directly, but scheduling (command buffers, hazard tracking) had to be rethought for a different GPU.

**With more time:**
- time PyTorch with CUDA graphs;
- speed up the prompt GEMMs;
- port the decode-step work (skinny GEMMs, row LayerNorm and a replay mechanism) to Metal.

## References

1. T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* NeurIPS 2022. https://arxiv.org/abs/2205.14135
2. T. Dao. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.* ICLR 2024. https://arxiv.org/abs/2307.08691
3. M. Milakov, N. Gimelshein. *Online normalizer calculation for softmax.* 2018. https://arxiv.org/abs/1805.02867
4. T. Dao, D. Haziza, F. Massa, G. Sizov. *Flash-Decoding for long-context inference.* 2023. https://crfm.stanford.edu/2023/10/12/flashdecoding.html
5. W. Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP 2023. https://arxiv.org/abs/2309.06180
6. Z. Ye et al. *FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving.* 2025. https://arxiv.org/abs/2501.01005
7. J. Ainslie et al. *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* EMNLP 2023. https://arxiv.org/abs/2305.13245
8. A. Vaswani et al. *Attention Is All You Need.* NeurIPS 2017. https://arxiv.org/abs/1706.03762
9. NVIDIA. *CUDA C++ Programming Guide* (CUDA Graphs; Warp Matrix Functions). https://docs.nvidia.com/cuda/cuda-c-programming-guide/
10. Apple. *Metal Shading Language Specification*, version 4.1. https://developer.apple.com/metal/resources/
11. Apple. *Metal developer documentation* (Metal framework, compute and Metal Shading Language guides). https://developer.apple.com/documentation/metal
12. G. Ostrobrod. *Apple Metal* (Medium article series). https://medium.com/@gostrobrod
13. Source studied for algorithms only; no code copied: FlashAttention-4 sources (Dao-AILab/flash-attention), FlashInfer, vLLM, CUTLASS, llm.c, NVIDIA Apex.
