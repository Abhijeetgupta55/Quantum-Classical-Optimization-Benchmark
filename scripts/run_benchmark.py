"""
Statistical Benchmark (Tier 1)
==============================

Runs >=30 independent instances per cell, computes true normalised
approximation ratios against exact ground truth, and reports mean ratios with
bootstrap 95% CIs plus QAOA variance decomposition.

Usage
-----
    python scripts/run_benchmark.py --quick          # fast, fewer instances
    python scripts/run_benchmark.py --instances 30   # full statistical power
"""

import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
from benchmark import run_cell


def main():
    ap = argparse.ArgumentParser(description="Statistical benchmark with ground truth")
    ap.add_argument("--instances", type=int, default=30, help="instances per cell")
    ap.add_argument("--qaoa-seeds", type=int, default=3)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--p", type=int, default=1, help="QAOA depth")
    ap.add_argument("--maxiter", type=int, default=100)
    ap.add_argument("--densities", type=float, nargs="+", default=[0.2, 0.4, 0.6])
    ap.add_argument("--noises", type=float, nargs="+", default=[0.0, 0.2])
    ap.add_argument("--methods", nargs="+",
                    default=["greedy", "sa", "cpsat", "qaoa_xy", "qaoa_x"])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.instances = 8
        args.densities = [0.2, 0.5]
        args.noises = [0.0]

    cells = []
    print("=" * 78)
    print("STATISTICAL BENCHMARK — normalised approximation ratio vs ground truth")
    print("=" * 78)
    for density in args.densities:
        for noise in args.noises:
            print(f"\nCell: n={args.n} k={args.k} density={density} noise={noise} "
                  f"({args.instances} instances x {args.qaoa_seeds} QAOA seeds)")
            agg = run_cell(
                n=args.n, k=args.k, density=density, noise=noise,
                n_instances=args.instances, qaoa_seeds=args.qaoa_seeds,
                p=args.p, qaoa_maxiter=args.maxiter, methods=args.methods,
            )
            cells.append(agg)
            for m, v in agg["methods"].items():
                extra = ""
                if "mean_cardinality_rate" in v:
                    extra = (f"  card={v['mean_cardinality_rate']:.2f}"
                             f"  var(inst/seed)={v['fraction_variance_from_instance']:.2f}")
                print(f"  {m:9s} ratio={v['mean_ratio']:.3f} "
                      f"95%CI=[{v['ci95_lo']:.3f},{v['ci95_hi']:.3f}]{extra}")
            if "effect_size_qaoa_vs_classical" in agg:
                e = agg["effect_size_qaoa_vs_classical"]
                print(f"  -> {e['comparison']}: d={e['cohens_d']:+.2f} "
                      f"gap={e['mean_gap']:+.3f} "
                      f"QAOA-beats-classical={e['qaoa_beats_classical_instance_rate']:.0%}")

    # Persist
    out = Path(__file__).parent.parent / "results" / "benchmarks"
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Strip heavy per-instance records for the summary JSON.
    slim = []
    for c in cells:
        c2 = {kk: vv for kk, vv in c.items() if kk != "records"}
        slim.append(c2)
    (out / f"benchmark_{ts}.json").write_text(json.dumps(slim, indent=2))

    rows = []
    for c in cells:
        for m, v in c["methods"].items():
            rows.append({
                "n": c["config"]["n"], "k": c["config"]["k"],
                "density": c["config"]["density"], "noise": c["config"]["noise"],
                "method": m, "mean_ratio": v["mean_ratio"],
                "ci95_lo": v["ci95_lo"], "ci95_hi": v["ci95_hi"],
                "cardinality_rate": v.get("mean_cardinality_rate", ""),
            })
    pd.DataFrame(rows).to_csv(out / f"benchmark_{ts}.csv", index=False)
    print(f"\nSaved: results/benchmarks/benchmark_{ts}.json / .csv")


if __name__ == "__main__":
    main()
