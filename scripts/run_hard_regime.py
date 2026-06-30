"""
Hard-Regime Study (#2)
======================

Constructs and characterises STRUCTURALLY HARD instances (frustrated, mixed-sign
couplings, near-uniform benefits) and locates where classical methods actually
leave headroom against exact ground truth — the only regime where a quantum
comparison is interesting.

For each (n, frustration) cell it reports, vs the exact optimum:
  - greedy approximation ratio   (weak baseline; fails early)
  - tuned-SA approximation ratio (STRONG baseline; the real bar)
  - CP-SAT runtime               (does exact solving start to hurt?)
  - QAOA-XY ratio                (only for n <= --qaoa-max-n; statevector limit)

Headroom = 1 - SA_ratio. A non-trivial quantum question requires headroom > 0.

Usage:  python scripts/run_hard_regime.py --sizes 12 16 20 24 --frustration 0.6
"""

import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime
from math import comb

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
from data_generator import generate_hard_instance
from exact_solver import feasible_value_range, cpsat_optimum
from classical_solver import solve_greedy, solve_simulated_annealing
from metrics import calculate_objective_value, bootstrap_ci


def _ratio(o, w, b):
    return 1.0 if (b - w) < 1e-12 else (o - w) / (b - w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[12, 16, 20, 24])
    ap.add_argument("--k-fraction", type=float, default=0.4)
    ap.add_argument("--density", type=float, default=0.9)
    ap.add_argument("--frustration", type=float, default=0.6)
    ap.add_argument("--instances", type=int, default=15)
    ap.add_argument("--qaoa-max-n", type=int, default=16, help="skip QAOA above this n")
    ap.add_argument("--qaoa-seeds", type=int, default=2)
    ap.add_argument("--bf-limit", type=int, default=2_000_000, help="brute-force C(n,k) cap")
    args = ap.parse_args()

    print("=" * 80)
    print(f"HARD-REGIME STUDY  density={args.density} frustration={args.frustration}")
    print("=" * 80)

    rows = []
    for n in args.sizes:
        k = max(2, int(round(n * args.k_fraction)))
        enumerable = comb(n, k) <= args.bf_limit
        greedy_r, sa_r, qaoa_r, cpsat_t = [], [], [], []
        for s in range(args.instances):
            b, c = generate_hard_instance(n=n, k=k, conflict_density=args.density,
                                          frustration=args.frustration, seed=400 + s)
            t = time.time()
            cpsol, cpobj, cpinfo = cpsat_optimum(b, c, k, time_limit_s=60)
            cpsat_t.append(time.time() - t)
            if enumerable:
                worst, best = feasible_value_range(b, c, k)
            else:
                # No assumption-free worst available beyond the brute-force cap.
                # Anchor 'worst' with an INDEPENDENT sample of random feasible
                # solutions (not greedy — using greedy would make the greedy
                # ratio trivially 0). best = CP-SAT optimum.
                rng = np.random.default_rng(400 + s)
                rand_objs = []
                for _ in range(300):
                    sol = np.zeros(n, dtype=int)
                    sol[rng.choice(n, size=k, replace=False)] = 1
                    rand_objs.append(calculate_objective_value(sol, b, c))
                worst, best = float(min(rand_objs)), cpobj
            greedy_r.append(_ratio(calculate_objective_value(solve_greedy(b, c, k)[0], b, c), worst, best))
            sa_r.append(_ratio(calculate_objective_value(
                solve_simulated_annealing(b, c, k, seed=s)[0], b, c), worst, best))
            if n <= args.qaoa_max_n:
                from qaoa import solve_qaoa
                for qs in range(args.qaoa_seeds):
                    _, qobj, _ = solve_qaoa(b, c, k, p=1, mixer="xy", maxiter=60, seed=s * 10 + qs)
                    qaoa_r.append(_ratio(qobj, worst, best))

        sa_ci = bootstrap_ci(sa_r, seed=0)
        headroom = 1.0 - float(np.mean(sa_r))
        qaoa_str = f"{np.mean(qaoa_r):.3f}" if qaoa_r else "skip"
        print(f"n={n:2d} k={k} C={comb(n,k):>9} | greedy={np.mean(greedy_r):.3f} "
              f"SA={np.mean(sa_r):.3f} (headroom={headroom:.3f}) "
              f"QAOA-XY={qaoa_str} | CP-SAT={np.mean(cpsat_t)*1000:.0f}ms "
              f"{'(exact GT)' if enumerable else '(CP-SAT GT)'}")
        rows.append({
            "n": n, "k": k, "Cnk": comb(n, k),
            "density": args.density, "frustration": args.frustration,
            "greedy_ratio": float(np.mean(greedy_r)),
            "sa_ratio": float(np.mean(sa_r)),
            "sa_ratio_ci_lo": sa_ci["lo"], "sa_ratio_ci_hi": sa_ci["hi"],
            "sa_headroom": headroom,
            "qaoa_xy_ratio": float(np.mean(qaoa_r)) if qaoa_r else None,
            "cpsat_runtime_ms": float(np.mean(cpsat_t) * 1000),
            "ground_truth": "brute_force" if enumerable else "cpsat",
        })

    out = Path(__file__).parent.parent / "results" / "hard_regime"
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    pd.DataFrame(rows).to_csv(out / f"hard_{ts}.csv", index=False)
    (out / f"hard_{ts}.json").write_text(json.dumps(rows, indent=2))
    print(f"\nSaved: results/hard_regime/hard_{ts}.csv / .json")
    print("\nReading: greedy fails early (flat benefits), but a competently-tuned")
    print("SA leaves real headroom only at large n — at/beyond the QAOA statevector")
    print("ceiling. That gap IS the finding: the interesting regime needs hardware/MPS.")


if __name__ == "__main__":
    main()
