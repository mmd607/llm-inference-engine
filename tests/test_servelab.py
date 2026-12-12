import torch

from servelab.data import VOCAB, Generator
from servelab.engine import (Request, accept_or_resample, generate_cached, generate_naive, generate_speculative,
                             residual, serve)
from servelab.kvcache import ContiguousCache, PagedCache
from servelab.model import GPT, Config

CPU = torch.device("cpu")


def tiny(seed=0, **kw):
    torch.manual_seed(seed)
    c = Config(**{**dict(d_model=48, n_layer=2, n_head=4, d_ff=96, max_len=256), **kw})
    m = GPT(c).eval()
    with torch.no_grad():                        # sharpen the random model so its argmax is not a coin flip
        m.emb.weight.mul_(20)
    return m


def test_data_domains():
    X, d = Generator(0).batch(8, 40, domains=[0, 1, 2, 3] * 2)
    assert X.shape == (8, 40) and X.max() < VOCAB
    add = list(X[1])
    a, b = int("".join(map(str, add[0:3]))), int("".join(map(str, add[4:7])))
    assert int("".join(map(str, add[8:12]))[::-1]) == a + b


def test_kv_cache_matches_naive_recomputation():
    m = tiny()
    p = torch.randint(0, VOCAB, (3, 10))
    assert torch.equal(generate_naive(m, p, 12), generate_cached(m, p, 12))
    # logits at every position agree
    full = m(p)
    c = ContiguousCache(m.c, 3, 10, CPU)
    inc = torch.cat([m(p[:, i:i + 1], c.lens.clone(), c) for i in range(10)], 1)
    assert torch.allclose(full, inc, atol=1e-5)


def test_paged_cache_with_ragged_batch_matches_full_forward():
    m = tiny()
    cache = PagedCache(m.c, n_blocks=32, block_size=4, device=CPU)
    seqs = [torch.randint(0, VOCAB, (1, n)) for n in (7, 13)]
    for i, s in enumerate(seqs):              # prefill each separately (different lengths)
        cache.add(i)
        lens = cache.prepare([i], s.shape[1])
        m(s, lens, cache)
    nxt = torch.randint(0, VOCAB, (2, 1))
    lens = cache.prepare([0, 1], 1)            # one batched decode step across both
    out = m(nxt, lens, cache)[:, -1]
    for i, s in enumerate(seqs):
        ref = m(torch.cat([s, nxt[i:i + 1]], 1))[:, -1]
        assert torch.allclose(out[i], ref[0], atol=1e-5)
    cache.release(0); cache.release(1)
    assert cache.blocks_in_use() == 0


def test_prefix_fork_shares_blocks_and_copy_on_write_is_correct():
    m = tiny()
    cache = PagedCache(m.c, n_blocks=32, block_size=4, device=CPU)
    prefix = torch.randint(0, VOCAB, (1, 10))         # 2 full blocks + 2 tokens
    cache.add("p"); m(prefix, cache.prepare(["p"], 10), cache)
    used = cache.blocks_in_use()
    outs = []
    for j in range(2):
        cache.fork("p", j)
        suf = torch.randint(0, VOCAB, (1, 5), generator=torch.Generator().manual_seed(j))
        outs.append((suf, m(suf, cache.prepare([j], 5), cache)))
    assert cache.blocks_in_use() < 3 * used          # full prefix blocks are shared, not copied
    for suf, o in outs:
        ref = m(torch.cat([prefix, suf], 1))[:, 10:]
        assert torch.allclose(o, ref, atol=1e-5)
    # the children wrote into their (copied) last block, so a later fork still sees the original prefix
    cache.fork("p", "late")
    suf = torch.randint(0, VOCAB, (1, 3))
    o = m(suf, cache.prepare(["late"], 3), cache)
    assert torch.allclose(o, m(torch.cat([prefix, suf], 1))[:, 10:], atol=1e-5)


def test_int8_kv_is_close_to_full_precision():
    m = tiny()
    x = torch.randint(0, VOCAB, (2, 24))
    outs = []
    for int8 in (False, True):
        c = PagedCache(m.c, 16, 8, CPU, int8=int8)
        for i in range(2):
            c.add(i)
        outs.append(m(x, c.prepare([0, 1], 24), c))
    assert torch.allclose(outs[0], m(x), atol=1e-5)
    rel = (outs[1] - outs[0]).norm() / outs[0].norm()
    assert 0 < rel < 0.02


def test_speculative_step_preserves_the_target_distribution_exactly():
    torch.manual_seed(0)
    for _ in range(20):
        p = torch.rand(9) ** 3; p /= p.sum()
        q = torch.rand(9) ** 3; q /= q.sum()
        acc = q * torch.clamp(p / q, max=1)              # P(draft x and accepted)
        out = acc + (1 - acc.sum()) * residual(p, q)
        assert torch.allclose(out, p, atol=1e-6)
    assert bool(accept_or_resample(torch.tensor([0.5, 0.5]), torch.tensor([0.25, 0.75]), 0, torch.tensor(0.99)))


def test_greedy_speculative_decoding_equals_target_greedy():
    t, d = tiny(0), tiny(1, d_model=32, n_layer=1)
    p = torch.randint(0, VOCAB, (1, 8))
    ref = generate_cached(t, p, 30)[0]
    for k in (1, 3, 5):
        out, st = generate_speculative(t, d, p, 30, k=k, temperature=0.0)
        assert torch.equal(out, ref)
    out, st = generate_speculative(t, t, p, 30, k=4, temperature=0.0)   # draft == target: everything accepted
    assert st["acceptance"] == 1.0 and torch.equal(out, ref)


def test_speculative_sampling_matches_target_sampling_empirically():
    t, d = tiny(0), tiny(1, d_model=32, n_layer=1)
    with torch.no_grad():
        t.emb.weight.div_(20); d.emb.weight.div_(20)      # flatter distributions
    p = torch.randint(0, VOCAB, (1, 6))
    probs = torch.softmax(t(p)[0, -1], -1)
    g = torch.Generator().manual_seed(0)
    N = 3000
    cnt = torch.zeros(VOCAB)
    for _ in range(N):
        out, _ = generate_speculative(t, d, p, 1, k=3, temperature=1.0, gen=g)
        cnt[out[0]] += 1
    tv = 0.5 * (cnt / N - probs).abs().sum()
    assert tv < 0.06


def test_serving_continuous_and_static_complete_every_request_correctly():
    m = tiny()
    g = torch.Generator().manual_seed(0)
    def reqs():
        return [Request(i, torch.randint(0, VOCAB, (8,), generator=torch.Generator().manual_seed(i)).tolist(),
                        max_new=4 + 3 * i, arrival=0.0) for i in range(6)]
    for mode in ("continuous", "static"):
        done, st = serve(m, reqs(), mode=mode, max_batch=4, block_size=4)
        for r in done:
            assert len(r.out) == r.max_new and r.t_done is not None
            ref = generate_cached(m, torch.tensor([r.prompt]), r.max_new)[0].tolist()
            assert r.out == ref, mode


def test_serving_builds_no_autograd_graph():
    """Regression: without no_grad, in-place writes into the KV pool chain every step's graph to the next and
    GPU memory grows without bound over a long serving run."""
    m = tiny()
    seen = []
    m.register_forward_hook(lambda mod, inp, out: seen.append(out.requires_grad))
    reqs = [Request(i, [1, 2, 3, 4], max_new=5, arrival=0.0) for i in range(3)]
    for mode in ("continuous", "static"):
        serve(m, reqs if mode == "continuous" else [Request(i, [1, 2, 3, 4], max_new=5, arrival=0.0) for i in range(3)],
              mode=mode, max_batch=4, block_size=4)
    assert seen and not any(seen)
