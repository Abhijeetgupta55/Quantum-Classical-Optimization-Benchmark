"""
QAOA Depth Scaling (Tier 2)
===========================

Approximation ratio vs circuit depth p = 1..P, for both mixers. The
p-dependence is where QAOA's behaviour actually lives; a single shallow run
reads as a tutorial.

Usage:  python scripts/run_depth_scaling.py --max-p 4 --instances 10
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-p", type=int, default=4)
    ap.add_argument("--instances", type=int, default=10)
    ap.add_argument("--qaoa-seeds", type=int, default=3)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--density", type=float, default=0.5)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--mixers", nargs="+", default=["qaoa_xy", "qaoa_x"])
    args = ap.parse_args()

    print("=" * 70)
    print(f"DEPTH SCALING  n={args.n} k={args.k} density={args.density} noise={args.noise}")
    print("=" * 70)

    rows = []
    for mixer in args.mixers:
        print(f"\nMixer: {mixer}")
        for p in range(1, args.max_p + 1):
            agg = run_cell(
                n=args.n, k=args.k, density=args.density, noise=args.noise,
                n_instances=args.instances, qaoa_seeds=args.qaoa_seeds, p=p,
                methods=["sa", mixer], verbose=False,
            )
            v = agg["methods"][mixer]
            print(f"  p={p}: ratio={v['mean_ratio']:.4f} "
                  f"95%CI=[{v['ci95_lo']:.4f},{v['ci95_hi']:.4f}] "
                  f"card={v['mean_cardinality_rate']:.2f}")
            rows.append({"mixer": mixer, "p": p, "mean_ratio": v["mean_ratio"],
                         "ci95_lo": v["ci95_lo"], "ci95_hi": v["ci95_hi"],
                         "cardinality_rate": v["mean_cardinality_rate"],
                         "classical_ratio": agg["methods"]["sa"]["mean_ratio"]})

    out = Path(__file__).parent.parent / "results" / "depth_scaling"
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    pd.DataFrame(rows).to_csv(out / f"depth_{ts}.csv", index=False)
    (out / f"depth_{ts}.json").write_text(json.dumps(rows, indent=2))
    print(f"\nSaved: results/depth_scaling/depth_{ts}.csv / .json")


if __name__ == "__main__":
    main()
