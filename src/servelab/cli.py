"""servelab: an LLM inference engine from scratch, every optimisation checked for exactness and measured.

    python -m servelab benchmark [--quick] [--out docs]
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .data import DOMAINS  # noqa: E402
from .experiments import STAGES  # noqa: E402
from .experiments import run  # noqa: E402


def plot(res, path):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    ax = axes[0, 0]
    for B, c in ((1, "#2563eb"), (16, "#dc2626")):
        rows = [r for r in res["kv_cache"] if r["batch"] == B]
        n = [r["n_new"] for r in rows]
        ax.plot(n, [r["naive_seconds"] for r in rows], "o--", color=c, label=f"naive recomputation, batch {B}")
        ax.plot(n, [r["cached_seconds"] for r in rows], "o-", color=c, label=f"KV cache, batch {B}")
    ax.set(xscale="log", yscale="log", xlabel="tokens generated", ylabel="seconds", title="(a) KV cache vs recomputing the prefix")
    ax.set_xticks(n, [str(x) for x in n]); ax.xaxis.set_minor_formatter(plt.NullFormatter()); ax.legend(fontsize=7)

    ax = axes[0, 1]
    mem = res["memory"]
    labels, vals, cols = [], [], []
    for w in dict.fromkeys(r["workload"] for r in mem):
        rows = [r for r in mem if r["workload"] == w]
        short = "no shared\nprefix" if w.startswith("no") else "96-token\nshared prefix"
        labels.append(f"{short}\ncontiguous"); vals.append(rows[0]["contiguous_bytes"]); cols.append("#9ca3af")
        for r in rows:
            labels.append(f"{short}\npaged" + ("\n+ sharing" if r["prefix_shared"] else ""))
            vals.append(r["paged_peak_bytes"]); cols.append("#16a34a" if r["prefix_shared"] else "#2563eb")
    ax.bar(range(len(vals)), np.array(vals) / 2**20, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v / 2**20, f"{v / 2**20:.0f} MiB", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(vals)), labels, fontsize=8)
    ax.set(ylabel="peak KV-cache memory (MiB)", title="(b) KV memory: 64 requests, at most 16 at a time")

    ax = axes[0, 2]
    sv = res["serving"]
    rates = sorted({r["rate"] for r in sv if r["rate"] is not None})
    xs = np.arange(len(rates) + 1)
    lab = ["all at t=0"] + [f"{r:g} req/s" for r in rates]
    for j, (mode, c) in enumerate((("static", "#9ca3af"), ("continuous", "#2563eb"))):
        rows = [next(r for r in sv if r["mode"] == mode and r["rate"] is None)] + [next(r for r in sv if r["mode"] == mode and r["rate"] == q) for q in rates]
        ax.bar(xs + (j - 0.5) * 0.4, [r["throughput"] for r in rows], 0.4, color=c, label=f"{mode} batching")
    ax.set_xticks(xs, lab); ax.set(ylabel="generated tokens / s", title="(c) Throughput: static vs continuous batching")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for j, (mode, c) in enumerate((("static", "#9ca3af"), ("continuous", "#2563eb"))):
        rows = [next(r for r in sv if r["mode"] == mode and r["rate"] is None)] + [next(r for r in sv if r["mode"] == mode and r["rate"] == q) for q in rates]
        ax.bar(xs + (j - 0.5) * 0.4, [r["latency_mean"] for r in rows], 0.4, color=c, label=f"{mode}: mean latency")
        ax.scatter(xs + (j - 0.5) * 0.4, [r["ttft_mean"] for r in rows], color="black", marker="_", s=200, zorder=3,
                   label="mean time to first token" if j == 1 else None)
    ax.set_xticks(xs, lab); ax.set(ylabel="seconds", title="(d) Request latency and time to first token")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    sp = [r for r in res["speculative"]["rows"] if r["temperature"] == 0.0]
    cols = dict(zip(DOMAINS, ["#dc2626", "#2563eb", "#16a34a", "#7c3aed"]))
    for d in DOMAINS:
        rr = [r for r in sp if r["domain"] == d]
        kr = min(rr, key=lambda r: abs(r["k"] - 4))
        ax.plot([r["k"] for r in rr], [r["speedup"] for r in rr], "o-", color=cols[d], label=f"{d} (acceptance at k={kr['k']}: {kr['acceptance']:.2f})")
    ax.axhline(1, color="black", lw=0.8)
    ax.set(xlabel="draft length k", ylabel="speed-up over plain decoding (batch 1)", title="(e) Speculative decoding, greedy, by domain")
    ax.legend(fontsize=7)

    ax = axes[1, 2]
    sp1 = [r for r in res["speculative"]["rows"] if r["temperature"] == 1.0]
    for d in DOMAINS:
        rr = [r for r in sp1 if r["domain"] == d]
        ax.plot([r["k"] for r in rr], [r["acceptance"] for r in rr], "o-", color=cols[d], label=d)
    dist = res["speculative"]["distribution"]
    ax.set(xlabel="draft length k", ylabel="fraction of draft tokens accepted", ylim=(0, 1.05),
           title=f"(f) Acceptance at T = 1.  Distribution test ({dist['samples']} samples):\n"
                 f"TV(spec, target) {dist['tv_spec_vs_target']:.3f}, TV(target, target) {dist['tv_target_vs_target']:.3f}, "
                 f"TV(draft, target) {dist['tv_draft_vs_target']:.3f}")
    ax.title.set_fontsize(9)
    ax.legend(fontsize=7)

    fig.suptitle("An LLM inference engine from scratch (target 8 layers d = 384, draft 2 layers d = 128; RTX 4050 laptop GPU, fp32)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(prog="servelab")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark")
    b.add_argument("--quick", action="store_true")
    b.add_argument("--out", default="docs")
    b.add_argument("--only", nargs="+", choices=STAGES)
    b.add_argument("--ckpt", default=".ckpt", help="where trained models are cached between stage runs")
    a = p.parse_args(argv)
    res = run(quick=a.quick, only=a.only, ckpt_dir=a.ckpt)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "results.json")
    if a.only and os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        for st in a.only:
            old[st] = res[st]
            old["seconds"][st] = res["seconds"][st]
        old["models"], old["config"] = res["models"], res["config"]
        old["total_seconds"] = sum(old["seconds"].values())
        res = old
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    try:
        plot(res, os.path.join(a.out, "benchmark.png"))
    except (KeyError, StopIteration, ValueError) as e:     # partial results while running stage by stage
        if not a.only:
            raise
        print(f"plot skipped until all stages exist ({e!r})")
    print(f"total {res['total_seconds']:.0f}s")


if __name__ == "__main__":
    main()
