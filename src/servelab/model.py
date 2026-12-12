"""A GPT (RMSNorm, RoPE, SwiGLU) whose attention reads keys and values from a pluggable KV cache.

`forward(idx, pos, cache)`: idx (B, n) new tokens, pos (B,) the absolute position of the first one.
Without a cache it is ordinary causal self-attention over idx. With a cache, each layer writes the new keys and
values into it and attends over everything the cache holds for that sequence, so prefill (n = prompt length)
and decode (n = 1, or n = k + 1 when verifying a speculative draft) are the same code path.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int = 36
    d_model: int = 256
    n_layer: int = 6
    n_head: int = 8
    d_ff: int = 768
    max_len: int = 1024

    @property
    def head_dim(self):
        return self.d_model // self.n_head


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope(x, cos, sin):
    """x (B, H, n, hd); cos/sin (B, n, hd/2)."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[:, None], sin[:, None]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, c: Config, li: int):
        super().__init__()
        self.c, self.li = c, li
        self.n1, self.n2 = RMSNorm(c.d_model), RMSNorm(c.d_model)
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model, bias=False)
        self.o = nn.Linear(c.d_model, c.d_model, bias=False)
        self.w13 = nn.Linear(c.d_model, 2 * c.d_ff, bias=False)
        self.w2 = nn.Linear(c.d_ff, c.d_model, bias=False)

    def forward(self, x, cos, sin, cache):
        B, n, D = x.shape
        H, hd = self.c.n_head, self.c.head_dim
        q, k, v = self.qkv(self.n1(x)).view(B, n, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        if cache is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            K, V, mask = cache.update(self.li, k, v)          # (B, H, L, hd) x2; mask (B, 1, n, L), None or "causal"
            if isinstance(mask, str):
                y = F.scaled_dot_product_attention(q, K.to(q.dtype), V.to(q.dtype), is_causal=True)
            else:
                y = F.scaled_dot_product_attention(q, K.to(q.dtype), V.to(q.dtype), attn_mask=mask)
        x = x + self.o(y.transpose(1, 2).reshape(B, n, D))
        a, b = self.w13(self.n2(x)).chunk(2, -1)
        return x + self.w2(F.silu(a) * b)


class GPT(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.d_model)
        self.blocks = nn.ModuleList(Block(c, i) for i in range(c.n_layer))
        self.norm = RMSNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab, bias=False)
        self.head.weight = self.emb.weight
        nn.init.normal_(self.emb.weight, std=0.02)
        inv = 1.0 / 10000 ** (torch.arange(0, c.head_dim, 2).float() / c.head_dim)
        ang = torch.outer(torch.arange(c.max_len).float(), inv)
        self.register_buffer("cos", ang.cos(), persistent=False)
        self.register_buffer("sin", ang.sin(), persistent=False)

    def forward(self, idx, pos=None, cache=None):
        B, n = idx.shape
        if pos is None:
            pos = torch.zeros(B, dtype=torch.long, device=idx.device)
        p = pos[:, None] + torch.arange(n, device=idx.device)[None]          # (B, n) absolute positions
        cos, sin = self.cos[p], self.sin[p]
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x, cos, sin, cache)
        if cache is not None:
            cache.commit(n)
        return self.head(self.norm(x))


def n_params(m):
    return sum(p.numel() for p in m.parameters())
