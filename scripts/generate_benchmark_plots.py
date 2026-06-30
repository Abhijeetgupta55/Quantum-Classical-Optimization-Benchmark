"""
Publication-ready plots for the statistical benchmark and depth scaling.

Reads the most recent results/benchmarks/*.json and results/depth_scaling/*.json
and renders:
  - approximation ratio per method, per cell, with bootstrap 95% CI error bars
  - approximation ratio vs QAOA depth p, per mixer, vs the classical optimum line

Usage:  python scripts/generate_benchmark_plots.py
"""

import sys
import json
import glob
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
PLOTS = ROOT / "results" / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)


def _latest(pattern):
    files = sorted(glob.glob(str(ROOT / pattern)))
    return files[-1] if files else None


def plot_benchmark():
    f = _latest("results/benchmarks/benchmark_*.json")
    if not f:
        print("No benchmark JSON found; run scripts/run_benchmark.py first.")
        return
    cells = json.load(open(f))
    methods, order = {}, ["greedy", "sa", "cpsat", "qaoa_x", "qaoa_xy"]
    labels = [f"d={c['config']['density']}\nnoise={c['config']['noise']}" for c in cells]

    fig, ax = plt.subplots(figsize=(max(7, 1.6 * len(cells) * 2), 5))
    present = [m for m in order if any(m in c["methods"] for c in cells)]
    width = 0.8 / len(present)
    x = np.arange(len(cells))
    for j, m in enumerate(present):
        means = [c["methods"].get(m, {}).get("mean_ratio", np.nan) for c in cells]
        los = [c["methods"].get(m, {}).get("ci95_lo", np.nan) for c in cells]
        his = [c["methods"].get(m, {}).get("ci95_hi", np.nan) for c in cells]
        yerr = [np.array(means) - np.array(los), np.array(his) - np.array(means)]
        ax.bar(x + j * width, means, width, label=m,
               yerr=yerr, capsize=3, edgecolor="black", linewidth=0.4)
    ax.set_xticks(x + width * (len(present) - 1) / 2)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Normalised approximation ratio  (1.0 = exact optimum)")
    ax.set_ylim(0.85, 1.01)
    ax.axhline(1.0, color="gray", ls="--", lw=0.8)
    ax.set_title("Approximation ratio vs ground truth (bootstrap 95% CI)")
    ax.legend(ncol=len(present), fontsize=8)
    fig.tight_layout()
    out = PLOTS / "benchmark_approximation_ratio.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def plot_depth():
    f = _latest("results/depth_scaling/depth_*.json")
    if not f:
        print("No depth_scaling JSON found; run scripts/run_depth_scaling.py first.")
        return
    rows = json.load(open(f))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for mixer in sorted(set(r["mixer"] for r in rows)):
        rs = [r for r in rows if r["mixer"] == mixer]
        ps = [r["p"] for r in rs]
        means = [r["mean_ratio"] for r in rs]
        los = [r["mean_ratio"] - r["ci95_lo"] for r in rs]
        his = [r["ci95_hi"] - r["mean_ratio"] for r in rs]
        ax.errorbar(ps, means, yerr=[los, his], marker="o", capsize=3, label=mixer)
    classical = rows[0].get("classical_ratio")
    if classical is not None:
        ax.axhline(classical, color="green", ls="--", lw=1, label="classical (SA)")
    ax.set_xlabel("QAOA depth p")
    ax.set_ylabel("Normalised approximation ratio")
    ax.set_title("Approximation ratio vs circuit depth")
    ax.set_xticks(sorted(set(r["p"] for r in rows)))
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = PLOTS / "depth_scaling.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_benchmark()
    plot_depth()
