"""The benchmark behind the README.

    models       train the target (8 layers, d = 384) and the draft (2 layers, d = 128)
    exactness    every decoding path produces the same greedy tokens as naive recomputation
    kv_cache     naive recomputation vs KV-cached decoding, by generated length and batch size
    memory       KV memory: contiguous per-request slabs vs a paged pool, with and without prefix sharing
    serving      static vs continuous batching under Poisson arrivals: throughput, latency, time to first token
    speculative  acceptance rate and speed-up by draft length and domain; a distribution test at T = 1
    int8         int8 KV cache: memory saved and what it costs in loss and in greedy agreement
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch

from .data import DOMAINS, Generator
from .engine import Request, generate_cached, generate_naive, generate_speculative, serve
from .kvcache import PagedCache
from .model import GPT, n_params
from .train import DRAFT, TARGET, device_default, eval_loss, train_lm

STAGES = ["models", "exactness", "kv_cache", "memory", "serving", "speculative", "int8"]


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def prompts(n, length, seed, domains=None):
    X, d = Generator(seed).batch(n, length, domains=domains)
    return torch.as_tensor(X), d


def workload(n, rate, prompt_len, seed, out_min=16, out_max=256, prefix=None):
    """n requests with Poisson arrivals (rate per second; None = all at t = 0) and uniform output lengths."""
    rng = np.random.default_rng(seed)
    P, _ = prompts(n, prompt_len, seed + 1)
    t = np.zeros(n) if rate is None else np.cumsum(rng.exponential(1 / rate, n))
    outs = rng.integers(out_min, out_max + 1, n)
    pre = list(prefix) if prefix else []
    return [Request(i, pre + P[i].tolist(), int(outs[i]), float(t[i])) for i in range(n)]


def summarise(done, stats):
    lat = np.array([r.t_done - r.arrival for r in done])
    ttft = np.array([r.t_first - r.arrival for r in done])
    toks = sum(len(r.out) for r in done)
    return dict(throughput=toks / stats["wall"], latency_mean=float(lat.mean()), latency_p95=float(np.percentile(lat, 95)),
                ttft_mean=float(ttft.mean()), ttft_p95=float(np.percentile(ttft, 95)), wall=stats["wall"], tokens=toks,
                mean_batch=float(np.mean(stats["batch_sizes"])) if stats["batch_sizes"] else 0.0,
                kv_bytes_peak=float(stats["kv_bytes_peak"]))


def run(quick=False, device=None, log=print, only=None, ckpt_dir=None):
    dev = device or device_default()
    stages = only or STAGES
    res = dict(config=dict(device=str(dev), quick=quick), seconds={})
    t_all = time.time()

    # models are always needed
    t0 = time.time()
    steps = 30 if quick else 3000
    log("== models")
    ckpt = os.path.join(ckpt_dir, f"models_{'quick' if quick else 'full'}.pt") if ckpt_dir else None
    if ckpt and os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=dev)
        target, draft = GPT(TARGET).to(dev), GPT(DRAFT).to(dev)
        target.load_state_dict(st["target"]); draft.load_state_dict(st["draft"])
        target.eval(); draft.eval()
        ti, di = st["ti"], st["di"]
        log("  loaded trained models from " + ckpt)
    else:
        target, ti = train_lm(TARGET, dev, steps=steps, n_seq=2000 if quick else 60_000, log=log, label="target")
        draft, di = train_lm(DRAFT, dev, steps=steps, n_seq=2000 if quick else 60_000, log=log, label="draft")
        if ckpt:
            os.makedirs(ckpt_dir, exist_ok=True)
            torch.save(dict(target=target.state_dict(), draft=draft.state_dict(), ti=ti, di=di), ckpt)
    res["models"] = dict(target=dict(params=n_params(target), train_seconds=ti["seconds"], loss=eval_loss(target, dev, n_seq=64 if quick else 512)),
                         draft=dict(params=n_params(draft), train_seconds=di["seconds"], loss=eval_loss(draft, dev, n_seq=64 if quick else 512)))
    log(f"  target {res['models']['target']['params'] / 1e6:.1f}M params, loss {res['models']['target']['loss']:.4f}; "
        f"draft {res['models']['draft']['params'] / 1e6:.2f}M, loss {res['models']['draft']['loss']:.4f}")
    res["seconds"]["models"] = time.time() - t0
    N_NEW = 16 if quick else 128

    def free():
        if dev.type == "cuda":
            torch.cuda.synchronize(); torch.cuda.empty_cache()

    if "exactness" in stages:
        t0 = time.time(); log("== exactness")
        P, _ = prompts(8, 32, 11)
        P = P.to(dev)
        ref = generate_naive(target, P, N_NEW)
        cached = generate_cached(target, P, N_NEW)
        spec = torch.stack([generate_speculative(target, draft, P[i:i + 1], N_NEW, k=4, temperature=0.0)[0] for i in range(len(P))]).to(dev)
        reqs = [Request(i, P[i].tolist(), N_NEW, 0.0) for i in range(len(P))]
        done, _ = serve(target, reqs, mode="continuous", max_batch=4, block_size=16)
        paged = torch.tensor([r.out for r in sorted(done, key=lambda r: r.rid)], device=dev)
        full = target(torch.cat([P, ref], 1))[:, 31:-1]
        from .kvcache import ContiguousCache
        c = ContiguousCache(target.c, len(P), 32 + N_NEW, dev)
        inc = torch.cat([target(P, c.lens.clone(), c)[:, -1:]] + [target(ref[:, i:i + 1], c.lens.clone(), c) for i in range(N_NEW - 1)], 1)
        res["exactness"] = dict(cached_equal=bool(torch.equal(ref, cached)), speculative_equal=bool(torch.equal(ref, spec)),
                                paged_continuous_equal=bool(torch.equal(ref, paged)),
                                max_abs_logit_diff=float((full - inc).abs().max()), tokens_checked=int(ref.numel()))
        log(f"  {res['exactness']}")
        res["seconds"]["exactness"] = time.time() - t0

    free()
    if "kv_cache" in stages:
        t0 = time.time(); log("== kv_cache")
        rows = []
        for B in (1, 16):
            for n in ((16, 32) if quick else (64, 128, 256, 512)):
                P, _ = prompts(B, 16, 3)
                P = P.to(dev)
                row = dict(batch=B, n_new=n)
                for name, fn in (("naive", generate_naive), ("cached", generate_cached)):
                    fn(target, P, 4); _sync(dev)
                    ts = []
                    for _ in range(1 if quick else 3):                   # median of 3: single runs are noisy
                        t = time.perf_counter(); fn(target, P, n); _sync(dev)
                        ts.append(time.perf_counter() - t)
                    row[f"{name}_seconds"] = float(np.median(ts))
                row["speedup"] = row["naive_seconds"] / row["cached_seconds"]
                log(f"  B={B:2d} n={n:4d}  naive {row['naive_seconds']:.2f}s  cached {row['cached_seconds']:.2f}s  x{row['speedup']:.1f}")
                rows.append(row)
        res["kv_cache"] = rows
        res["seconds"]["kv_cache"] = time.time() - t0

    free()
    if "memory" in stages:
        t0 = time.time(); log("== memory")
        n = 16 if quick else 64
        rows = []
        for name, kw, pre in (("no shared prefix", {}, None), ("shared 96-token prefix", {}, Generator(99).sequence(2, 96))):
            reqs = workload(n, None, 16, seed=5, out_max=64 if quick else 256, prefix=pre)
            per_tok = target.c.n_layer * target.c.n_head * target.c.head_dim * 2 * 4
            slab = max(len(r.prompt) + r.max_new for r in reqs)
            contiguous = 16 * slab * per_tok                 # 16 concurrent slots, each sized for the longest request
            for share in ((False, True) if pre else (False,)):
                done, st = serve(target, workload(n, None, 16, seed=5, out_max=64 if quick else 256, prefix=pre), mode="continuous",
                                 max_batch=16, block_size=16, prefix=pre if share else None)
                need_tokens = np.mean([len(r.prompt) + r.max_new for r in reqs])
                rows.append(dict(workload=name, prefix_shared=share, contiguous_bytes=contiguous, paged_peak_bytes=st["kv_bytes_peak"],
                                 paged_peak_blocks=st["peak_blocks"], mean_tokens_per_request=float(need_tokens),
                                 throughput=summarise(done, st)["throughput"]))
                log(f"  {name:24s} shared={share!s:5s}  contiguous {contiguous / 2**20:.1f} MiB  paged peak {st['kv_bytes_peak'] / 2**20:.1f} MiB")
        res["memory"] = rows
        res["seconds"]["memory"] = time.time() - t0

    free()
    if "serving" in stages:
        t0 = time.time(); log("== serving")
        n = 16 if quick else 96
        rows = []
        for rate in ((None,) if quick else (None, 2.0, 4.0, 8.0)):
            for mode in ("static", "continuous"):
                done, st = serve(target, workload(n, rate, 32, seed=7, out_max=64 if quick else 256), mode=mode, max_batch=16, block_size=16)
                s = summarise(done, st)
                rows.append(dict(rate=rate, mode=mode, **s))
                log(f"  rate {str(rate):5s} {mode:10s}  {s['throughput']:6.0f} tok/s  latency mean {s['latency_mean']:.2f}s p95 {s['latency_p95']:.2f}s  "
                    f"TTFT {s['ttft_mean']:.2f}s  mean batch {s['mean_batch']:.1f}")
        res["serving"] = rows
        res["seconds"]["serving"] = time.time() - t0

    free()
    if "speculative" in stages:
        t0 = time.time(); log("== speculative")
        n_new = 16 if quick else 128
        rows = []
        base = {}
        for temp in (0.0, 1.0):
            for d in range(len(DOMAINS)):
                P, _ = prompts(2 if quick else 6, 32, 21 + d, domains=[d] * (2 if quick else 6))
                P = P.to(dev)
                g = torch.Generator(device=dev).manual_seed(0)
                generate_cached(target, P[:1], 8, temperature=temp, gen=g); generate_speculative(target, draft, P[:1], 8, k=2, temperature=temp, gen=g)
                ts = []
                for _ in range(1 if quick else 3):                       # median of 3 baseline timings
                    _sync(dev); t = time.perf_counter()
                    for i in range(len(P)):
                        generate_cached(target, P[i:i + 1], n_new, temperature=temp, gen=g)
                    _sync(dev)
                    ts.append((time.perf_counter() - t) / (len(P) * n_new))
                base[(temp, d)] = float(np.median(ts))
                for k in ((2,) if quick else (1, 2, 3, 4, 6, 8)):
                    acc, tpr = [], []
                    _sync(dev); t = time.perf_counter()
                    for i in range(len(P)):
                        _, st = generate_speculative(target, draft, P[i:i + 1], n_new, k=k, temperature=temp, gen=g)
                        acc.append(st["acceptance"]); tpr.append(st["tokens_per_round"])
                    _sync(dev)
                    per_tok = (time.perf_counter() - t) / (len(P) * n_new)
                    rows.append(dict(temperature=temp, domain=DOMAINS[d], k=k, acceptance=float(np.mean(acc)),
                                     tokens_per_round=float(np.mean(tpr)), ms_per_token=1000 * per_tok,
                                     baseline_ms_per_token=1000 * base[(temp, d)], speedup=base[(temp, d)] / per_tok))
                    log(f"  T={temp} {DOMAINS[d]:9s} k={k}  acceptance {np.mean(acc):.2f}  tokens/round {np.mean(tpr):.2f}  speed-up x{base[(temp, d)] / per_tok:.2f}")
        # distribution test: joint distribution of the first two sampled tokens after a markov prompt
        P, _ = prompts(1, 32, 31, domains=[0])
        P = P.to(dev)
        N = 200 if quick else 4000
        g = torch.Generator(device=dev).manual_seed(1)
        def hist(fn):
            h = {}
            for _ in range(N):
                o = tuple(int(v) for v in fn())
                h[o] = h.get(o, 0) + 1
            return h
        h_spec = hist(lambda: generate_speculative(target, draft, P, 2, k=4, temperature=1.0, gen=g)[0])
        h_t1 = hist(lambda: generate_cached(target, P, 2, temperature=1.0, gen=g)[0])
        h_t2 = hist(lambda: generate_cached(target, P, 2, temperature=1.0, gen=g)[0])
        h_dr = hist(lambda: generate_cached(draft, P, 2, temperature=1.0, gen=g)[0])
        keys = set(h_spec) | set(h_t1) | set(h_t2) | set(h_dr)
        tv = lambda a, b: 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in keys) / N  # noqa: E731
        res["speculative"] = dict(rows=rows, distribution=dict(samples=N, outcomes=len(keys), tv_spec_vs_target=tv(h_spec, h_t1),
                                                               tv_target_vs_target=tv(h_t2, h_t1), tv_draft_vs_target=tv(h_dr, h_t1)))
        log(f"  distribution test: {res['speculative']['distribution']}")
        res["seconds"]["speculative"] = time.time() - t0

    free()
    if "int8" in stages:
        t0 = time.time(); log("== int8")
        nseq = 64 if quick else 512
        out = {}
        for int8 in (False, True):
            f = lambda B, q=int8: PagedCache(target.c, B * 17 + 1, 16, dev, int8=q)  # noqa: E731
            out[int8] = eval_loss(target, dev, n_seq=nseq, cache_fn=f)
        P, _ = prompts(16, 32, 41)
        P = P.to(dev)
        agree = []
        for i in range(len(P)):
            r_fp = serve(target, [Request(0, P[i].tolist(), N_NEW, 0.0)], mode="continuous", max_batch=1)[0][0].out
            c = PagedCache(target.c, 64, 16, dev, int8=True)
            c.add(0)
            lg = target(P[i:i + 1], c.prepare([0], 32), c)[:, -1]
            o = []
            for _ in range(N_NEW):
                tok = int(lg.argmax())
                o.append(tok)
                lg = target(torch.tensor([[tok]], device=dev), c.prepare([0], 1), c)[:, -1]
            same = [a == b for a, b in zip(o, r_fp)]
            agree.append(N_NEW if all(same) else same.index(False))      # tokens before the first divergence
        pc = PagedCache(target.c, 2, 16, dev)
        pq = PagedCache(target.c, 2, 16, dev, int8=True)
        res["int8"] = dict(loss_fp32_cache=out[False], loss_int8_cache=out[True], loss_no_cache=res["models"]["target"]["loss"],
                           bytes_per_token_fp32=pc.bytes_per_block() / 16, bytes_per_token_int8=pq.bytes_per_block() / 16,
                           identical_generations=int(sum(a == N_NEW for a in agree)), generations=len(agree),
                           mean_tokens_before_divergence=float(np.mean(agree)))
        log(f"  {res['int8']}")
        res["seconds"]["int8"] = time.time() - t0

    res["total_seconds"] = sum(res["seconds"].values())
    return res
