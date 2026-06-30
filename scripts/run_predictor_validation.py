"""
Predictor Validation (Tier 3) — the central claim
=================================================

Tests the falsifiable research question: do cheap small-n diagnostics predict
QAOA's relative performance at larger n? For each problem family we predict
GO/NO-GO from n<=10 signals, then measure the actual outcome at larger n, and
report predictive accuracy.

Usage:  python scripts/run_predictor_validation.py --quick
"""

import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
from predictor import (
    validate_predictor, validate_predictor_heldout,
    BEAT_THRESHOLD, HEADROOM_THRESHOLD,
)


def run_heldout(args):
    """Leave-one-family-out external-validity test across easy + hard families."""
    families = [
        {"density": 0.2, "noise": 0.0, "kind": "standard"},
        {"density": 0.4, "noise": 0.0, "kind": "standard"},
        {"density": 0.6, "noise": 0.0, "kind": "standard"},
        {"density": 0.85, "frustration": 0.5, "kind": "hard"},
        {"density": 0.9, "frustration": 0.7, "kind": "hard"},
    ]
    print("=" * 78)
    print("PREDICTOR — HELD-OUT FAMILY VALIDATION (leave-one-family-out, #5)")
    print(f"Train n={args.small_n} -> Test n={args.large_n}; thresholds fit on other families")
    print("=" * 78)
    res = validate_predictor_heldout(
        families, small_n=args.small_n, large_n=args.large_n,
        n_instances_small=args.instances_small,
        n_instances_large=args.instances_large, qaoa_seeds=args.qaoa_seeds,
    )
    print(f"\n{'density':>8} {'kind':>9} {'pred':>6} {'actual':>7} {'ok':>3} "
          f"{'sm_beat':>8} {'sm_head':>8} {'gr_head':>8} {'lg_beat':>8}")
    for r in res["results"]:
        print(f"{r['density']:>8.2f} {r['kind']:>9} {r['predicted']:>6} {r['actual']:>7} "
              f"{'Y' if r['correct'] else 'N':>3} {r['small_n_beat_rate']:>8.2f} "
              f"{r['small_n_headroom']:>8.3f} {r['small_n_greedy_headroom']:>8.3f} "
              f"{r['large_n_beat_rate']:>8.2f}")
    print(f"\nHELD-OUT ACCURACY: {res['accuracy']:.0%}  (degenerate={res['degenerate']})")
    print(f"NOTE: {res['note']}")

    out = Path(__file__).parent.parent / "results" / "predictor"
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    (out / f"heldout_{ts}.json").write_text(json.dumps(res, indent=2))
    pd.DataFrame(res["results"]).to_csv(out / f"heldout_{ts}.csv", index=False)
    print(f"Saved: results/predictor/heldout_{ts}.json / .csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small-n", type=int, default=8)
    ap.add_argument("--large-n", type=int, default=14)
    ap.add_argument("--instances-small", type=int, default=20)
    ap.add_argument("--instances-large", type=int, default=15)
    ap.add_argument("--qaoa-seeds", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--heldout", action="store_true",
                    help="leave-one-family-out external-validity test (#5)")
    args = ap.parse_args()

    if args.heldout:
        run_heldout(args)
        return

    families = [
        {"density": 0.2, "noise": 0.0},
        {"density": 0.4, "noise": 0.0},
        {"density": 0.6, "noise": 0.0},
        {"density": 0.4, "noise": 0.2},
        {"density": 0.6, "noise": 0.2},
    ]
    if args.quick:
        families = [{"density": 0.2, "noise": 0.0}, {"density": 0.6, "noise": 0.0}]
        args.instances_small = 8
        args.instances_large = 6
        args.large_n = 12

    print("=" * 78)
    print("PREDICTOR VALIDATION — does small-n predict large-n feasibility?")
    print(f"Rule: GO iff beat_rate>={BEAT_THRESHOLD} and headroom>={HEADROOM_THRESHOLD}")
    print(f"Train n={args.small_n} ({args.instances_small} inst) -> "
          f"Test n={args.large_n} ({args.instances_large} inst)")
    print("=" * 78)

    res = validate_predictor(
        families, small_n=args.small_n, large_n=args.large_n,
        n_instances_small=args.instances_small,
        n_instances_large=args.instances_large, qaoa_seeds=args.qaoa_seeds,
    )

    print(f"\n{'density':>8} {'noise':>6} {'pred':>6} {'actual':>7} {'ok':>4} "
          f"{'sm_beat':>8} {'lg_beat':>8} {'headroom':>9}")
    for r in res["results"]:
        print(f"{r['density']:>8.1f} {r['noise']:>6.1f} {r['predicted']:>6} "
              f"{r['actual']:>7} {'Y' if r['correct'] else 'N':>4} "
              f"{r['small_n_beat_rate']:>8.2f} {r['large_n_beat_rate']:>8.2f} "
              f"{r['small_n_headroom']:>9.3f}")
    print(f"\nPREDICTIVE ACCURACY: {res['accuracy']:.0%} over {res['n_families']} families")

    out = Path(__file__).parent.parent / "results" / "predictor"
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    (out / f"predictor_{ts}.json").write_text(json.dumps(res, indent=2))
    pd.DataFrame(res["results"]).to_csv(out / f"predictor_{ts}.csv", index=False)
    print(f"Saved: results/predictor/predictor_{ts}.json / .csv")


if __name__ == "__main__":
    main()
