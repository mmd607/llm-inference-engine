"""KV caches.

ContiguousCache   one (max_len) slab per sequence, allocated up front: the simple layout, and the reference.
PagedCache        PagedAttention-style (Kwon et al. 2023): a shared pool of fixed-size blocks, a block table per
                  sequence, blocks allocated on demand and freed when a sequence finishes; reference-counted
                  so sequences can share a prompt prefix (copy-on-write for a partly filled last block);
                  optional int8 storage with one scale per (token, head).

Both expose the same interface to the model:
    update(layer, k_new, v_new) -> K, V, mask     write the new keys/values, return everything to attend over
    commit(n)                                     advance the lengths after all layers ran
"""
from __future__ import annotations

import torch


def _mask(lens, n, L, device):
    """(B, 1, n, L) boolean: query i of sequence b (at position lens[b] + i) may see keys j <= lens[b] + i."""
    j = torch.arange(L, device=device)[None, None, :]
    lim = lens[:, None, None] + torch.arange(n, device=device)[None, :, None]
    return (j <= lim)[:, None]


class ContiguousCache:
    """All sequences in the batch have the same length (prompts of equal length, decoded in lockstep), so
    the length is a Python int: no device synchronisation, and single-token decoding needs no mask at all."""

    def __init__(self, cfg, batch, max_len, device, dtype=torch.float32):
        shape = (cfg.n_layer, batch, cfg.n_head, max_len, cfg.head_dim)
        self.K = torch.zeros(shape, device=device, dtype=dtype)
        self.V = torch.zeros(shape, device=device, dtype=dtype)
        self.lens = torch.zeros(batch, dtype=torch.long, device=device)
        self.L = 0
        self.max_len = max_len
        self._m = None

    def update(self, li, k, v):
        n = k.shape[2]
        L0, L = self.L, self.L + n
        self.K[li][:, :, L0:L] = k.to(self.K.dtype)
        self.V[li][:, :, L0:L] = v.to(self.V.dtype)
        if n == 1:
            mask = None                           # one new token sees everything cached
        elif L0 == 0:
            mask = "causal"
        else:                                     # n new tokens after L0 cached ones (speculative verification)
            if li == 0 or self._m is None:
                self._m = _mask(self.lens, n, L, k.device)
            mask = self._m
        return self.K[li][:, :, :L], self.V[li][:, :, :L], mask

    def commit(self, n):
        self.lens += n
        self.L += n

    def truncate(self, length):
        self.lens[:] = length
        self.L = length

    def bytes_reserved(self):
        return self.K.numel() * self.K.element_size() * 2


class PagedCache:
    def __init__(self, cfg, n_blocks, block_size, device, dtype=torch.float32, int8=False):
        self.cfg, self.bs, self.n_blocks, self.int8 = cfg, block_size, n_blocks, int8
        shape = (cfg.n_layer, n_blocks, cfg.n_head, block_size, cfg.head_dim)
        store = torch.int8 if int8 else dtype
        self.K = torch.zeros(shape, device=device, dtype=store)
        self.V = torch.zeros(shape, device=device, dtype=store)
        if int8:
            self.Ks = torch.zeros(shape[:-1], device=device, dtype=torch.float16)
            self.Vs = torch.zeros(shape[:-1], device=device, dtype=torch.float16)
        self.dtype, self.device = dtype, device
        self.free = list(range(n_blocks - 1, -1, -1))
        self.ref = [0] * n_blocks
        self.tables: dict = {}
        self.lens: dict = {}
        self.peak = 0
        self.ids = None

    # ---- block management -------------------------------------------------
    def blocks_in_use(self):
        return self.n_blocks - len(self.free)

    def can_allocate(self, n_tokens):
        return len(self.free) >= -(-n_tokens // self.bs)

    def _alloc(self):
        if not self.free:
            raise MemoryError("KV pool exhausted")
        b = self.free.pop()
        self.ref[b] = 1
        self.peak = max(self.peak, self.blocks_in_use())
        return b

    def _copy_block(self, src, dst):
        for t in ([self.K, self.V] + ([self.Ks, self.Vs] if self.int8 else [])):
            t[:, dst] = t[:, src]

    def add(self, sid):
        self.tables[sid], self.lens[sid] = [], 0

    def fork(self, parent, child):
        """child starts with parent's tokens; full blocks are shared, a partly filled last block is copied."""
        tab, n = self.tables[parent], self.lens[parent]
        new = []
        for i, b in enumerate(tab):
            if (i + 1) * self.bs <= n:
                self.ref[b] += 1
                new.append(b)
            else:
                nb = self._alloc()
                self._copy_block(b, nb)
                new.append(nb)
        self.tables[child], self.lens[child] = new, n

    def release(self, sid):
        for b in self.tables.pop(sid):
            self.ref[b] -= 1
            if self.ref[b] == 0:
                self.free.append(b)
        del self.lens[sid]

    def prepare(self, ids, n):
        """Make room for n new tokens in each sequence and build the index tensors for this forward pass."""
        self.ids, self.n = list(ids), n
        blk, off = [], []
        for sid in self.ids:
            tab, L = self.tables[sid], self.lens[sid]
            while len(tab) * self.bs < L + n:
                tab.append(self._alloc())
            # copy-on-write: never write into a block another sequence still uses
            first = L // self.bs
            for i in range(first, len(tab)):
                if self.ref[tab[i]] > 1:
                    nb = self._alloc()
                    self._copy_block(tab[i], nb)
                    self.ref[tab[i]] -= 1
                    tab[i] = nb
            pos = list(range(L, L + n))
            blk.append([tab[p // self.bs] for p in pos])
            off.append([p % self.bs for p in pos])
        dev = self.device
        self._blk = torch.tensor(blk, device=dev)
        self._off = torch.tensor(off, device=dev)
        self._lens = torch.tensor([self.lens[s] for s in self.ids], device=dev)
        nb = max(len(self.tables[s]) for s in self.ids)
        self._tab = torch.tensor([self.tables[s] + [0] * (nb - len(self.tables[s])) for s in self.ids], device=dev)
        self._mask = _mask(self._lens, n, nb * self.bs, dev)
        return self._lens

    # ---- model interface --------------------------------------------------
    def _q(self, x):
        s = x.abs().amax(-1).clamp_min(1e-8) / 127.0
        return torch.round(x / s[..., None]).clamp(-127, 127).to(torch.int8), s.half()

    def update(self, li, k, v):
        B, H, n, hd = k.shape
        kk, vv = k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3)        # (B, n, H, hd)
        if self.int8:
            (kq, ks), (vq, vs) = self._q(kk.float()), self._q(vv.float())
            self.K[li][self._blk, :, self._off] = kq
            self.V[li][self._blk, :, self._off] = vq
            self.Ks[li][self._blk, :, self._off] = ks
            self.Vs[li][self._blk, :, self._off] = vs
        else:
            self.K[li][self._blk, :, self._off] = kk.to(self.K.dtype)
            self.V[li][self._blk, :, self._off] = vv.to(self.V.dtype)
        tab = self._tab
        nb = tab.shape[1]
        Kg = self.K[li][tab].permute(0, 2, 1, 3, 4).reshape(B, H, nb * self.bs, hd)
        Vg = self.V[li][tab].permute(0, 2, 1, 3, 4).reshape(B, H, nb * self.bs, hd)
        if self.int8:
            Kg = Kg.to(self.dtype) * self.Ks[li][tab].permute(0, 2, 1, 3).reshape(B, H, nb * self.bs, 1).to(self.dtype)
            Vg = Vg.to(self.dtype) * self.Vs[li][tab].permute(0, 2, 1, 3).reshape(B, H, nb * self.bs, 1).to(self.dtype)
        return Kg, Vg, self._mask

    def commit(self, n):
        for sid in self.ids:
            self.lens[sid] += n

    def bytes_per_block(self):
        c = self.cfg
        per = c.n_layer * c.n_head * self.bs * c.head_dim * 2
        return per * (1 + 2 / c.head_dim) if self.int8 else per * self.K.element_size()
