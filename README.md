<p align="center"><img src="docs/banner.svg" width="100%" alt="servelab"></p>

# servelab: an LLM inference engine from scratch

[![tests](https://github.com/mmd607/llm-inference-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/mmd607/llm-inference-engine/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Licence](https://img.shields.io/badge/licence-MIT-2f7a54)

[Exactness first](#1-exactness-first) · [Static vs continuous batching](#4-static-vs-continuous-batching) · [Speculative decoding](#5-speculative-decoding) · [Caveats](#caveats) · [Run it](#run-it)

Serving a language model fast is mostly not about the model. It is about what happens around it: caching keys and values instead of recomputing them, laying that cache out in memory so it does not waste space, batching requests that arrive at different times, and spending a cheap model's guesses to save an expensive model's steps.

This repository builds those pieces from scratch in PyTorch, on a 14 M-parameter GPT and a 0.43 M-parameter draft model trained on a synthetic language. Every optimisation is first checked to give the **same output** as the naive implementation, then measured.

| Piece | File | What it is |
|---|---|---|
| Model | `src/servelab/model.py` | GPT (RMSNorm, RoPE, SwiGLU) whose attention reads and writes a pluggable KV cache, so prefill, decode and speculative verification are one code path |
| KV caches | `src/servelab/kvcache.py` | a contiguous per-request slab, and a PagedAttention-style pool (Kwon et al. 2023): fixed-size blocks, a block table per sequence, reference counts for shared prefixes, copy-on-write, optional int8 storage |
| Generation | `src/servelab/engine.py` | naive recomputation, KV-cached decoding, speculative sampling (Leviathan et al. 2023; Chen et al. 2023), and a serving loop with static or continuous (iteration-level) batching |
| Workload | `src/servelab/data.py` | a mixture of four synthetic domains that differ in how predictable they are (below) |

**The language.** Each training sequence mixes four domains, chosen so that a draft model will agree with the target more on some than on others:

| Domain | Example | Predictability |
|---|---|---|
| markov | an order-1 chain over 16 symbols, 3 random successors each | uncertain continuations |
| addition | `abc+def=` then the sum, least-significant digit first, then `\|` | the answer is fully determined |
| reverse | `>` 3–8 letters `:` the same letters reversed `;` | the second half is fully determined |
| dyck | a stream of two kinds of balanced brackets, depth ≤ 4 | partly determined |

**The models.** Target: 8 layers, d = 384, 14.2 M parameters, held-out loss 1.129 nats/token. Draft: 2 layers, d = 128, 0.43 M parameters, held-out loss 1.064. Both trained for 3,000 steps of 64 × 256 tokens. Yes, the draft scores *better* than the target: see the caveats.

All timings: one RTX 4050 laptop GPU, fp32, PyTorch eager mode, nothing else running.

![Benchmark](docs/benchmark.png)

## 1. Exactness first

Before anything is timed, every fast path is checked against naive recomputation (re-running the whole prefix for every new token) on 8 prompts × 128 greedy tokens:

| Path | Same tokens as naive? |
|---|---|
| KV-cached decoding | yes |
| speculative decoding (greedy, k = 4) | yes |
| paged cache + continuous batching | yes |

The largest logit difference between paths is 2.2 × 10⁻⁴: float rounding from a different order of operations, never enough to change an argmax here.

The unit tests (`tests/test_servelab.py`, 10 tests) go further. The ragged-batch paged cache must match a full forward pass. Prefix forks must share blocks, and copy-on-write must not corrupt the other sequence. One speculative step must reproduce the target's distribution exactly, computed analytically over all outcomes, not sampled.

## 2. KV cache: when does it pay?

Time to generate n tokens after a 16-token prompt (median of 3 runs):

| Batch | Tokens | Naive | KV cache | Speed-up |
|---|---|---|---|---|
| 1 | 64 | 0.76 s | 0.51 s | ×1.5 |
| 1 | 512 | 6.08 s | 6.46 s | ×0.9 |
| 16 | 64 | 0.71 s | 0.67 s | ×1.1 |
| 16 | 256 | 5.23 s | 3.54 s | ×1.5 |
| 16 | 512 | 19.42 s | 7.08 s | **×2.7** |

- **At batch 1 the cache buys nothing.** A 14 M-parameter model on a GPU is launch-bound: each step costs about the same 10 ms whether it processes 1 token or 500, so recomputing the prefix is almost free. The cache's bookkeeping (writing into it, building masks) even makes it slightly slower.
- **It pays once there is real work to save.** At batch 16 and 512 tokens, naive recomputation processes 16 × ~270 tokens per step on average and becomes compute-bound. Cost grows quadratically with length, and the cache wins ×2.7. With a large model, every case would be compute-bound and the gap would be much larger.

## 3. Paged KV memory and prefix sharing

64 requests (output lengths uniform in 16–256), at most 16 running at once. Peak KV memory:

| Workload | Contiguous slabs | Paged | Paged + prefix sharing |
|---|---|---|---|
| no shared prefix (16-token prompts) | 102 MiB | **44 MiB** | — |
| every prompt starts with the same 96 tokens | 138 MiB | 74 MiB | **46 MiB** |

- A contiguous cache must reserve the *maximum* length for every request up front. Paging allocates 16-token blocks only as tokens arrive and frees them when a request ends, so it holds only what is in use: **57% less memory**.
- With a shared system prompt, reference-counted blocks hold the prefix once instead of 16 times. That is **another 37% off** the paged figure, and 66% less than contiguous. A partly filled last prefix block is copied on the first write (copy-on-write), which the tests check.
- Memory saved is batch size gained: the same GPU budget fits two to three times as many concurrent requests.

## 4. Static vs continuous batching

The same 64 requests through the serving loop. Static batching waits for a batch of 16 (or the last requests), then runs it until *all* of them finish before admitting more, with contiguous KV slabs. Continuous batching (Yu et al. 2022, "Orca") admits new requests at every decode step, as soon as a slot frees up. Arrivals are Poisson at the given rate, or all at t = 0:

| Arrivals | Batching | Throughput | Mean latency | p95 latency | Mean time to first token |
|---|---|---|---|---|---|
| all at t = 0 | static | 647 tok/s | 10.6 s | 20.4 s | 8.6 s |
| all at t = 0 | continuous | **766 tok/s** | 10.0 s | 17.6 s | 7.4 s |
| 2 req/s | static | 280 tok/s | 5.3 s | 10.2 s | 3.8 s |
| 2 req/s | continuous | 277 tok/s | **2.3 s** | 4.1 s | **0.03 s** |
| 4 req/s | static | 510 tok/s | 4.2 s | 7.3 s | 2.0 s |
| 4 req/s | continuous | 520 tok/s | **2.5 s** | 4.9 s | **0.22 s** |
| 8 req/s | static | 605 tok/s | 7.5 s | 12.6 s | 5.4 s |
| 8 req/s | continuous | 622 tok/s | **5.4 s** | 9.2 s | 2.9 s |

- **Under a steady arrival stream the win is latency, not throughput.** At 2 req/s both deliver whatever tokens arrive (about 280 tok/s), but static batching makes a new request wait for the whole current batch to drain. Continuous batching starts it within one step: time to first token falls from 3.8 s to 0.03 s, and mean latency more than halves.
- **When everything arrives at once, the win is throughput** (+18%). Static batches spend their tails running a few long requests while short ones sit finished. Continuous batching refills those slots, so the mean batch is 13.5 instead of 9.1.

## 5. Speculative decoding

The draft proposes k tokens, and the target checks all of them in one forward pass. Accepted tokens are free. At the first rejection, a corrected token is sampled from the residual distribution, so the output is distributed **exactly** as the target alone would produce. Batch 1, 128 tokens, speed-up over plain KV-cached decoding of the target:

| Domain | Greedy, k = 4: acceptance | Speed-up | T = 1, k = 8: acceptance | Speed-up |
|---|---|---|---|---|
| markov | 1.00 | ×2.17 | 0.96 | ×2.30 |
| reverse | 0.70 | ×1.51 | 0.97 | ×2.18 |
| dyck | 0.61 | ×1.32 | 0.95 | ×2.39 |
| addition | **0.14** | **×0.50** | 0.48 | ×1.31 |

(The full sweep over k = 1–8 is in panels e and f and in `docs/results.json`.)

- **Up to ×2.5 faster at no cost in quality** where the draft agrees with the target: ×2.53 greedy on markov at k = 8, ×2.39 sampled on dyck.
- **A bad draft makes it slower, not wrong.** On addition, the greedy draft is accepted 14% of the time at k = 4. Every round then pays for k draft steps plus a target pass to gain about 1.5 tokens, so speculative decoding runs at half the plain speed. Acceptance falls as k grows, and so does the speed-up. A real engine would choose k adaptively, or turn drafting off when acceptance drops.
- **Exactness is proven by a unit test, not by the sampled distribution test.** The benchmark also compares the empirical joint distribution of the first two sampled tokens (4,000 samples, 25 outcomes): total variation speculative-vs-target 0.017, target-vs-target 0.017. But draft-vs-target is 0.011, so this test cannot distinguish even the *draft* from the target here, and it has no power. The real check is `test_speculative_step_preserves_the_target_distribution_exactly`. It computes the output distribution of one speculative step analytically, over every draft outcome, and matches the target's to float precision.

## 6. int8 KV cache

Keys and values stored as int8 with one fp32 scale per (token, head):

| | fp32 cache | int8 cache |
|---|---|---|
| KV bytes per token (8 layers, K + V) | 24,576 | **6,336** (−74%) |
| held-out loss | 1.12940 | 1.12940 (+5 × 10⁻⁶) |
| greedy generations identical to fp32 (16 × 128 tokens) | — | 14 of 16 |
| mean tokens before the first difference | — | 120 of 128 |

A fourfold memory cut at no measurable loss. Greedy outputs still diverge eventually: a tiny logit change flips a near-tie, and from then on the continuation differs. So int8 KV is "the same model" statistically, but it is not bit-identical.

## A bug worth recording

The first full serving run grew past 19 GB of GPU memory and crashed. The engine's `serve` loop ran without `torch.no_grad()`. Because each step writes new keys and values *in place* into the shared KV pool, autograd chained every step's graph onto the previous one, and nothing could be freed. It went unnoticed on short test workloads and only blew up on long ones. The fix is one decorator, and `test_serving_builds_no_autograd_graph` now guards it.

## Caveats

- **The target model is weaker than the draft** on held-out loss (1.129 vs 1.064). The 14 M-parameter target sees each of its 15 M training tokens about three times and overfits; the 0.43 M draft cannot. This does not affect any correctness result, since every path is exact with respect to whatever the target is. But the acceptance rates describe this particular pair, not a typical well-trained target with a smaller draft. In particular, the low greedy acceptance on addition means the two models disagree there, not that the draft is worse.
- **Small model, small GPU, eager PyTorch.** No CUDA graphs, fused kernels or FlashAttention, so a decode step is dominated by kernel launches. Absolute numbers are far from a production engine like vLLM. The relative effects (memory saved by paging, latency won by continuous batching, acceptance-driven speed-ups) are the point, and they are measured, not modelled.
- **Speculative decoding is batch 1 only**, which is where it is usually used. Batched speculation needs ragged acceptance handling.
- **Timings are medians of 3 runs** on a laptop. Expect a few percent of run-to-run noise, and more at the shortest settings.

## Run it

```bash
pip install -e .
python -m pytest -q                       # 10 tests, CPU is fine
python -m servelab benchmark --quick      # a few minutes on CPU
python -m servelab benchmark --out docs   # full run: about 40 minutes on a laptop GPU
python -m servelab benchmark --only serving speculative   # rerun stages, merging into docs/results.json
```

## References

- Pope et al. (2022), *Efficiently Scaling Transformer Inference*.
- Yu et al. (2022), *Orca: A Distributed Serving System for Transformer-Based Generative Models*.
- Kwon et al. (2023), *Efficient Memory Management for Large Language Model Serving with PagedAttention*.
- Leviathan, Kalman & Matias (2023), *Fast Inference from Transformers via Speculative Decoding*.
- Chen et al. (2023), *Accelerating Large Language Model Decoding with Speculative Sampling*.

## License

MIT
