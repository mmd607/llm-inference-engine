"""Train the target model and the small draft model that the engine serves."""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

from .data import Generator
from .model import GPT, Config

TARGET = Config(d_model=384, n_layer=8, n_head=6, d_ff=1024)
DRAFT = Config(d_model=128, n_layer=2, n_head=4, d_ff=384)


def device_default():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_lm(cfg: Config, device, steps=3000, batch=64, seq_len=256, lr=1e-3, n_seq=60_000, seed=0, log=print, label=""):
    X, _ = Generator(seed).batch(n_seq, seq_len + 1)
    X = torch.as_tensor(X, device=device)
    torch.manual_seed(seed)
    model = GPT(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    g = torch.Generator(device=device).manual_seed(seed)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
    t0, warm = time.time(), max(1, steps // 20)
    for s in range(steps):
        f = s / warm if s < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
        for gr in opt.param_groups:
            gr["lr"] = lr * f
        x = X[torch.randint(0, len(X), (batch,), device=device, generator=g)]
        with amp:
            logits = model(x[:, :-1])
        loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if log and (s + 1) % max(1, steps // 5) == 0:
            log(f"    {label} step {s + 1}/{steps}  loss {loss.item():.4f}  ({time.time() - t0:.0f}s)")
    model.eval()
    return model, dict(seconds=time.time() - t0, final_loss=float(loss))


@torch.no_grad()
def eval_loss(model, device, n_seq=512, seq_len=256, seed=123, cache_fn=None, chunk=32):
    """Mean next-token loss on fresh sequences. With cache_fn (batch size -> PagedCache) the sequences are fed
    `chunk` tokens at a time through that cache, so every prediction reads its keys and values back from the
    cache: this measures what the cache's storage format (e.g. int8) costs in quality."""
    X, doms = Generator(seed).batch(n_seq, seq_len + 1)
    X = torch.as_tensor(X, device=device)
    tot, n = 0.0, 0
    for i in range(0, n_seq, 64):
        x = X[i:i + 64]
        if cache_fn is None:
            logits = model(x[:, :-1])
        else:
            cache, parts = cache_fn(len(x)), []
            ids = list(range(len(x)))
            for sid in ids:
                cache.add(sid)
            for j in range(0, seq_len, chunk):
                lens = cache.prepare(ids, min(chunk, seq_len - j))
                parts.append(model(x[:, j:j + chunk][:, :seq_len - j], lens, cache))
            logits = torch.cat(parts, 1)
        tot += float(F.cross_entropy(logits.float().reshape(-1, model.c.vocab), x[:, 1:].reshape(-1), reduction="sum"))
        n += x[:, 1:].numel()
    return tot / n
