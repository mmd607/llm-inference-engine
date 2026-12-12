"""A synthetic language to serve: a mixture of four domains that differ in how predictable they are.

    markov     order-1 chain over 16 symbols, 3 random successors each   (uncertain continuations)
    addition   "abc+def=" then the sum least-significant digit first, "|"  (answers fully determined)
    reverse    ">" 3-8 letters ":" the same letters reversed ";"          (second half fully determined)
    dyck       a two-bracket Dyck stream, maximum depth 4                (partly determined)

The mix matters for speculative decoding: a small draft model agrees with the target on determined tokens
and disagrees on uncertain ones, so the acceptance rate depends on the domain.
"""
from __future__ import annotations

import numpy as np

LET = list(range(10, 26))
PLUS, EQ, BAR, GT, COLON, SEMI = 26, 27, 28, 29, 30, 31
OPEN, CLOSE = (32, 33), (34, 35)
VOCAB = 36
DOMAINS = ["markov", "addition", "reverse", "dyck"]


class Generator:
    def __init__(self, seed=0, table_seed=7):
        self.rng = np.random.default_rng(seed)
        t = np.random.default_rng(table_seed)
        P = np.zeros((16, 16))
        for i in range(16):
            P[i, t.choice(16, 3, replace=False)] = t.dirichlet(np.ones(3) * 2)
        self.cum = np.cumsum(P, 1)

    def sequence(self, domain, n):
        r, out = self.rng, []
        if domain == 0:
            s = int(r.integers(16))
            out.append(LET[s])
            while len(out) < n:
                s = min(int(np.searchsorted(self.cum[s], r.random())), 15)
                out.append(LET[s])
        elif domain == 1:
            while len(out) < n:
                a, b = r.integers(0, 1000, 2)
                out += [int(c) for c in f"{a:03d}"] + [PLUS] + [int(c) for c in f"{b:03d}"] + [EQ]
                out += [int(c) for c in f"{a + b:04d}"[::-1]] + [BAR]
        elif domain == 2:
            while len(out) < n:
                s = [LET[int(i)] for i in r.integers(0, 16, int(r.integers(3, 9)))]
                out += [GT] + s + [COLON] + s[::-1] + [SEMI]
        else:
            stack = []
            while len(out) < n:
                if not stack or (len(stack) < 4 and r.random() < 0.5):
                    t = int(r.integers(2)); stack.append(t); out.append(OPEN[t])
                else:
                    out.append(CLOSE[stack.pop()])
        return out[:n]

    def batch(self, n_seq, seq_len, domains=None):
        doms = self.rng.integers(0, 4, n_seq) if domains is None else np.asarray(domains)
        return np.array([self.sequence(int(d), seq_len) for d in doms], np.int64), doms
