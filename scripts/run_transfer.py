"""
QAOA Angle Transferability Study (#3)
=====================================

Learns transfer angles on small donor instances and tests whether they work,
un-modified, on larger unseen targets — vs re-optimised (ceiling) and random
(floor). A positive finding ("angles transfer up to n=X") stands on its own,
independent of any quantum-advantage claim.

Usage:
    python scripts/run_transfer.py --donor-n 8 --sizes 8 10 12 14 16 --p 1
    python scripts/run_transfer.py --kind hard --density 0.85 --frustration 0.6
"""

import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
from transfer import learn_transfer_angles, transfer_curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor-n", type=int, default=8)
    ap.add_argument("--sizes", type=int, nargs="+", default=[8, 10, 12, 14, 16])
    ap.add_argument("--k-fraction", type=float, default=0.375)
    ap.add_argument("--density", type=float, default=0.5)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--p", type=int, default=1)
    ap.add_argument("--mixer", default="xy", choices=["xy", "x"])
    ap.add_argument("--donors", type=int, default=8)
    ap.add_argument("--targets", type=int, default=10)
    ap.add_argument("--kind", default="standard", choices=["standard", "hard"])
    ap.add_argument("--frustration", type=float, default=0.6)
    args = ap.parse_args()

    donor_k = max(2, int(round(args.donor_n * args.k_fraction)))
    print("=" * 78)
    print(f"TRANSFERABILITY  mixer={args.mixer} p={args.p} kind={args.kind} "
          f"density={args.density}")
    print(f"Learn angles on {args.donors} donors at n={args.donor_n} (k={donor_k}) "
          f"-> apply to {args.sizes}")
    print("=" * 78)

    learned = learn_transfer_angles(
        n_donor=args.donor_n, k=donor_k, density=args.density, noise=args.noise,
        p=args.p, mixer=args.mixer, n_donors=args.donors,
        kind=args.kind, frustration=args.frustration,
    )
    theta_star = learned["theta_median"]
    print(f"\nTransfer angles (median over donors): "
          f"{[round(t, 3) for t in theta_star]}")
    print(f"Angle concentration (mean std across donors): "
          f"{learned['angle_concentration_std']:.4f}  "
          f"(low => angles agree => transfer plausible)\n")

    rows = transfer_curve(
        theta_star, sizes=args.sizes, k_fraction=args.k_fraction,
        density=args.density, noise=args.noise, p=args.p, mixer=args.mixer,
        n_targets=args.targets, kind=args.kind, frustration=args.frustration,
    )

    print(f"{'n':>3} {'transferred':>22} {'reopt':>7} {'random':>7} "
          f"{'gap':>7} {'efficiency':>10}")
    for r in rows:
        print(f"{r['n']:>3} "
              f"{r['transferred_ratio']:>7.3f} [{r['transferred_ci_lo']:.3f},"
              f"{r['transferred_ci_hi']:.3f}] "
              f"{r['reoptimised_ratio']:>7.3f} {r['random_ratio']:>7.3f} "
              f"{r['transfer_gap']:>+7.3f} {r['transfer_efficiency']:>10.2f}")

    # Verdict
    donor_in_sizes = [r for r in rows if r["n"] == args.donor_n]
    largest = rows[-1]
    print(f"\nVERDICT: at the largest target n={largest['n']}, transferred angles "
          f"capture {largest['transfer_efficiency']:.0%} of the re-opt-over-random "
          f"gain (ratio {largest['transferred_ratio']:.3f} vs reopt "
          f"{largest['reoptimised_ratio']:.3f}).")

    out = Path(__file__).parent.parent / "results" / "transfer"
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    payload = {"learned": learned, "config": vars(args), "curve": rows}
    (out / f"transfer_{ts}.json").write_text(json.dumps(payload, indent=2))
    pd.DataFrame(rows).to_csv(out / f"transfer_{ts}.csv", index=False)
    print(f"\nSaved: results/transfer/transfer_{ts}.json / .csv")


if __name__ == "__main__":
    main()
