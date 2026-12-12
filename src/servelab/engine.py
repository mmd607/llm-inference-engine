"""Generation: naive recomputation, KV-cached decoding, speculative sampling, and a serving loop with static
or continuous (iteration-level) batching over a paged KV cache."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from .kvcache import ContiguousCache, PagedCache


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def sample(logits, temperature=1.0, gen=None):
    """logits (B, V) -> (B,). temperature 0 = greedy."""
    if temperature == 0:
        return logits.argmax(-1)
    p = torch.softmax(logits.float() / temperature, -1)
    return torch.multinomial(p, 1, generator=gen).squeeze(-1)


@torch.no_grad()
def generate_naive(model, prompt, n_new, temperature=0.0, gen=None):
    """Recompute the whole prefix for every new token: O(T^2) work per sequence."""
    x = prompt.clone()
    for _ in range(n_new):
        nxt = sample(model(x)[:, -1], temperature, gen)
        x = torch.cat([x, nxt[:, None]], 1)
    return x[:, prompt.shape[1]:]


@torch.no_grad()
def generate_cached(model, prompt, n_new, temperature=0.0, gen=None, cache=None, dtype=torch.float32):
    B, P = prompt.shape
    cache = cache or ContiguousCache(model.c, B, P + n_new, prompt.device, dtype)
    logits = model(prompt, cache.lens.clone(), cache)[:, -1]
    out = []
    for i in range(n_new):
        nxt = sample(logits, temperature, gen)
        out.append(nxt)
        if i < n_new - 1:
            logits = model(nxt[:, None], cache.lens.clone(), cache)[:, -1]
    return torch.stack(out, 1)


# ---------------------------------------------------------------- speculative sampling
def accept_or_resample(p, q, x, u):
    """One speculative step (Leviathan et al. 2023; Chen et al. 2023): accept draft token x ~ q with
    probability min(1, p(x)/q(x)); otherwise the caller samples from norm(max(0, p - q)).
    The resulting token is distributed exactly as p."""
    return u < torch.clamp(p[x] / q[x], max=1.0)


def residual(p, q):
    r = torch.clamp(p - q, min=0)
    s = r.sum()
    return r / s if s > 0 else p


@torch.no_grad()
def generate_speculative(target, draft, prompt, n_new, k=4, temperature=1.0, gen=None, dtype=torch.float32):
    """Batch size 1. Returns (tokens (n_new,), stats)."""
    dev = prompt.device
    P = prompt.shape[1]
    tc = ContiguousCache(target.c, 1, P + n_new + k + 2, dev, dtype)
    dc = ContiguousCache(draft.c, 1, P + n_new + k + 2, dev, dtype)
    # both caches hold everything except the last token; `pending` lists tokens the draft has not seen
    target(prompt[:, :-1], tc.lens.clone(), tc)
    draft(prompt[:, :-1], dc.lens.clone(), dc)
    cur = int(prompt[0, -1])
    pending = [cur]
    out, n_rounds, n_acc, n_drafted = [], 0, 0, 0

    def probs(logits):
        if temperature == 0:
            return torch.nn.functional.one_hot(logits.argmax(-1), logits.shape[-1]).float()
        return torch.softmax(logits.float() / temperature, -1)

    while len(out) < n_new:
        kk = min(k, n_new - len(out))
        base = int(tc.lens[0])
        xs, qs = [], []
        logits = draft(torch.tensor([pending], device=dev), dc.lens.clone(), dc)[0, -1]
        for j in range(kk):
            q = probs(logits)
            x = int(torch.multinomial(q, 1, generator=gen)) if temperature else int(q.argmax())
            xs.append(x); qs.append(q)
            if j < kk - 1:
                logits = draft(torch.tensor([[x]], device=dev), dc.lens.clone(), dc)[0, -1]
        tl = target(torch.tensor([[cur] + xs], device=dev), tc.lens.clone(), tc)[0]      # (kk+1, V)
        ps = probs(tl)
        n = 0
        new = None
        for j in range(kk):
            u = torch.rand((), device=dev, generator=gen)
            if accept_or_resample(ps[j], qs[j], xs[j], u):
                n += 1
            else:
                r = residual(ps[j], qs[j])
                new = int(torch.multinomial(r, 1, generator=gen)) if temperature else int(r.argmax())
                break
        if new is None:
            new = int(torch.multinomial(ps[kk], 1, generator=gen)) if temperature else int(ps[kk].argmax())
        accepted = xs[:n]
        out += accepted + [new]
        n_rounds += 1; n_acc += n; n_drafted += kk
        # target cache now holds base + 1 + kk entries; keep base + 1 + n (cur and the accepted drafts)
        tc.truncate(base + 1 + n)
        # draft cache holds base + len(pending) + kk - 1 entries; keep those matching accepted tokens
        d_keep = base + 1 + min(n, kk - 1)
        dc.truncate(d_keep)
        pending = ([xs[kk - 1]] if n == kk else []) + [new]
        cur = new
    return torch.tensor(out[:n_new]), dict(rounds=n_rounds, accepted=n_acc, drafted=n_drafted,
                                          acceptance=n_acc / max(n_drafted, 1), tokens_per_round=len(out) / n_rounds)


# ---------------------------------------------------------------- serving
@dataclass
class Request:
    rid: int
    prompt: list
    max_new: int
    arrival: float
    out: list = field(default_factory=list)
    t_first: float = None
    t_done: float = None


@torch.no_grad()
def serve(model, requests, mode="continuous", max_batch=16, block_size=16, n_blocks=None, temperature=0.0,
          seed=0, dtype=torch.float32, prefix=None):
    """Replay `requests` (with arrival times in seconds) against the model in real time.

    continuous: iteration-level scheduling (Orca; vLLM). New requests join the running batch as soon as there
                is a free slot and enough KV blocks; finished ones leave immediately. KV in a paged pool.
    static:     wait for a full batch (or the last requests), run it until its longest request finishes;
                KV in contiguous per-sequence slabs sized for the longest request.
    prefix:     optional list of tokens shared by every prompt; continuous mode prefills it once and forks it
                (copy-on-write) into each request instead of recomputing and storing it per request.
    """
    dev = next(model.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed)
    reqs = sorted(requests, key=lambda r: r.arrival)
    t0 = time.perf_counter()
    now = lambda: time.perf_counter() - t0  # noqa: E731
    stats = dict(decode_steps=0, batch_sizes=[], kv_bytes_peak=0)

    if mode == "static":
        i = 0
        while i < len(reqs):
            batch = reqs[i:i + max_batch]
            i += len(batch)
            wait = batch[-1].arrival - now()
            if wait > 0:
                time.sleep(wait)
            T = max(len(r.prompt) + r.max_new for r in batch)
            cache = ContiguousCache(model.c, len(batch), T, dev, dtype)
            stats["kv_bytes_peak"] = max(stats["kv_bytes_peak"], cache.bytes_reserved())
            P = max(len(r.prompt) for r in batch)
            assert all(len(r.prompt) == P for r in batch), "static mode assumes equal prompt lengths"
            logits = model(torch.tensor([r.prompt for r in batch], device=dev), cache.lens.clone(), cache)[:, -1]
            for step in range(max(r.max_new for r in batch)):
                nxt = sample(logits, temperature, gen)
                _sync(dev)
                t = now()
                for r, tok in zip(batch, nxt.tolist()):
                    if len(r.out) < r.max_new:
                        r.out.append(tok)
                        if r.t_first is None:
                            r.t_first = t
                        if len(r.out) == r.max_new:
                            r.t_done = t
                stats["batch_sizes"].append(sum(len(r.out) < r.max_new for r in batch))
                if all(len(r.out) == r.max_new for r in batch):
                    break
                logits = model(nxt[:, None], cache.lens.clone(), cache)[:, -1]
                stats["decode_steps"] += 1
        stats["wall"] = now()
        return reqs, stats

    # continuous batching
    if n_blocks is None:
        n_blocks = sum(-(-(len(r.prompt) + r.max_new) // block_size) for r in reqs[:max_batch]) + 8
    cache = PagedCache(model.c, n_blocks, block_size, dev, dtype)
    if prefix:
        cache.add("prefix")
        cache.prepare(["prefix"], len(prefix))
        model(torch.tensor([prefix], device=dev), cache._lens, cache)
    prefix_blocks = cache.blocks_in_use()
    waiting, running, reserved = list(reqs), [], 0
    last_logits = {}

    def need(r):
        return -(-(len(r.prompt) + r.max_new) // block_size)

    while waiting or running:
        t = now()
        admitted = []
        while waiting and waiting[0].arrival <= t and len(running) + len(admitted) < max_batch and \
                reserved + need(waiting[0]) <= n_blocks - prefix_blocks:
            r = waiting.pop(0)
            reserved += need(r)
            admitted.append(r)
        for r in admitted:                       # prefill, one request at a time
            toks = r.prompt
            if prefix:
                cache.fork("prefix", r.rid)
                toks = r.prompt[len(prefix):]
            else:
                cache.add(r.rid)
            lens = cache.prepare([r.rid], len(toks))
            last_logits[r.rid] = model(torch.tensor([toks], device=dev), lens, cache)[0, -1]
            running.append(r)
        if not running:
            if waiting:
                time.sleep(max(0.0, waiting[0].arrival - now()))
            continue
        logits = torch.stack([last_logits[r.rid] for r in running])
        nxt = sample(logits, temperature, gen)
        _sync(dev)
        t = now()
        still = []
        for r, tok in zip(running, nxt.tolist()):
            r.out.append(tok)
            if r.t_first is None:
                r.t_first = t
            if len(r.out) == r.max_new:
                r.t_done = t
                cache.release(r.rid)
                reserved -= need(r)
                del last_logits[r.rid]
            else:
                still.append((r, tok))
        stats["kv_bytes_peak"] = max(stats["kv_bytes_peak"], cache.peak * cache.bytes_per_block())
        running = [r for r, _ in still]
        if running:
            stats["batch_sizes"].append(len(running))
            lens = cache.prepare([r.rid for r in running], 1)
            lg = model(torch.tensor([[tok] for _, tok in still], device=dev), lens, cache)[:, -1]
            for j, r in enumerate(running):
                last_logits[r.rid] = lg[j]
            stats["decode_steps"] += 1
    stats["wall"] = now()
    stats["peak_blocks"] = cache.peak
    return reqs, stats
