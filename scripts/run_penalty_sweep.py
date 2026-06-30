"""
Penalty Sensitivity Analysis (Tier 2)
=====================================

For the PENALTY (X-mixer) formulation, sweep the cardinality-penalty strength P
and plot feasibility-vs-penalty. This kills the "magic-number penalty" critique
and justifies the suggested_penalty() heuristic empirically.

Usage:  python scripts/run_penalty_sweep.py --instances 10
"""

import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
from data_generator import generate_problem_instance
from exact_solver import feasible_value_range
from qubo_builder import suggested_penalty
from qaoa import solve_qaoa
from metrics import calculate_objective_value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=int, default=10)
    ap.add_argument("--qaoa-seeds", type=int, default=3)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--density", type=float, default=0.5)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--penalties", type=float, nargs="+",
                    default=[0.5, 1.0, 2.0, 4.0, 8.0, 16.0])
    args = ap.parse_args()

    print("=" * 70)
    print("PENALTY SENSITIVITY (X-mixer / penalty formulation)")
    print("=" * 70)

    rows = []
    # Report the suggested penalty for reference (averaged over instances).
    sugg = []
    for i in range(args.instances):
        b, c = generate_problem_instance(n=args.n, k=args.k,
                                         conflict_density=args.density,
                                         noise_level=args.noise, seed=2000 + i)
        sugg.append(suggested_penalty(b, c))
    print(f"suggested_penalty() mean = {np.mean(sugg):.2f}\n")

    for P in args.penalties:
        feas_rates, ratios = [], []
        for i in range(args.instances):
            b, c = generate_problem_instance(n=args.n, k=args.k,
                                             conflict_density=args.density,
                                             noise_level=args.noise, seed=2000 + i)
            worst, best = feasible_value_range(b, c, args.k)
            for s in range(args.qaoa_seeds):
                sol, obj, info = solve_qaoa(b, c, args.k, p=1, mixer="x",
                                            penalty_strength=P, maxiter=100,
                                            seed=(2000 + i) * 10 + s)
                feas_rates.append(info["feasible_sampled_fraction"])
                r = 1.0 if best - worst < 1e-12 else (obj - worst) / (best - worst)
                ratios.append(r)
        print(f"  P={P:5.1f}: feasible_fraction={np.mean(feas_rates):.3f} "
              f"approx_ratio={np.mean(ratios):.3f}")
        rows.append({"penalty": P, "feasible_fraction": float(np.mean(feas_rates)),
                     "approx_ratio": float(np.mean(ratios))})

    out = Path(__file__).parent.parent / "results" / "penalty_sweep"
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    pd.DataFrame(rows).to_csv(out / f"penalty_{ts}.csv", index=False)
    (out / f"penalty_{ts}.json").write_text(json.dumps(
        {"suggested_penalty_mean": float(np.mean(sugg)), "sweep": rows}, indent=2))
    print(f"\nSaved: results/penalty_sweep/penalty_{ts}.csv / .json")


if __name__ == "__main__":
    main()
