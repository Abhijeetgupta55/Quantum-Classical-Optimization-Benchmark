"""
Noise & Error-Mitigation Study (Tier 4)
=======================================

Approximation-ratio degradation under a realistic device noise model, with and
without measurement-error mitigation. The smart, queue-free substitute for a
hardware run: ~80% of the "how does it behave on hardware" signal locally.

Usage:  python scripts/run_noise_study.py --instances 8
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
from qaoa import solve_qaoa
from noise import device_noise_model


def _ratio(obj, worst, best):
    return 1.0 if best - worst < 1e-12 else (obj - worst) / (best - worst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=int, default=8)
    ap.add_argument("--qaoa-seeds", type=int, default=2)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--density", type=float, default=0.5)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--p", type=int, default=1)
    ap.add_argument("--shots", type=int, default=4096)
    args = ap.parse_args()

    nm = device_noise_model()
    print("=" * 70)
    print(f"NOISE STUDY  (model={type(nm).__name__})  n={args.n} k={args.k} p={args.p}")
    print("=" * 70)

    conditions = [
        ("ideal", None, False),
        ("noisy", nm, False),
        ("noisy+mitigation", nm, True),
    ]
    rows = []
    for label, model, mitig in conditions:
        ratios, card, feas = [], [], []
        for i in range(args.instances):
            b, c = generate_problem_instance(n=args.n, k=args.k,
                                             conflict_density=args.density,
                                             noise_level=args.noise, seed=3000 + i)
            worst, best = feasible_value_range(b, c, args.k)
            for s in range(args.qaoa_seeds):
                sol, obj, info = solve_qaoa(
                    b, c, args.k, p=args.p, mixer="xy", maxiter=60,
                    seed=(3000 + i) * 10 + s, shots=args.shots,
                    noise_model=model, measurement_mitigation=mitig)
                ratios.append(_ratio(obj, worst, best))
                card.append(info["cardinality_satisfied"])
                feas.append(info["feasible_sampled_fraction"])
        # feasible_fraction is the honest noise signal: post-selecting the best
        # feasible sample hides degradation, but the RAW feasible rate does not.
        print(f"  {label:18s}: post-selected_ratio={np.mean(ratios):.3f} "
              f"sampled_feasible_fraction={np.mean(feas):.3f} "
              f"returned_card_ok={np.mean(card):.2f}")
        rows.append({"condition": label, "approx_ratio": float(np.mean(ratios)),
                     "sampled_feasible_fraction": float(np.mean(feas)),
                     "cardinality_rate": float(np.mean(card))})

    out = Path(__file__).parent.parent / "results" / "noise_study"
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    pd.DataFrame(rows).to_csv(out / f"noise_{ts}.csv", index=False)
    (out / f"noise_{ts}.json").write_text(json.dumps(rows, indent=2))
    print(f"\nSaved: results/noise_study/noise_{ts}.csv / .json")


if __name__ == "__main__":
    main()
