

"""
Feasibility Predictor — the central, falsifiable claim
======================================================

Research question (pre-registered, falsifiable)
-----------------------------------------------
    Do cheap small-n diagnostics (n <= 10) predict QAOA's RELATIVE performance
    against strong classical baselines at larger n for this problem family
    (cardinality-constrained 0-1 quadratic optimization, Σx = k)?

This is the thing that makes the project a contribution rather than a demo. The
whole README previously *asserted* that small-scale testing predicts feasibility
but never tested it. Here we (1) define an explicit go/no-go rule from small-n
signals, then (2) validate it on held-out larger-n instances and report
predictive accuracy. If it holds, that is a finding; if it breaks, that is a
more interesting finding.

Diagnostics (all measured at small n, cheaply)
----------------------------------------------
  - optimality gap        : 1 - mean QAOA approximation ratio
  - beat rate             : fraction of instances where QAOA >= classical
  - seed variance         : seed-to-seed variance of QAOA ratio
  - classical headroom    : 1 - mean classical approximation ratio
                            (how much room is even left for quantum to win)

Go / No-Go rule (committed BEFORE seeing test data)
---------------------------------------------------
  GO (quantum plausibly worth larger-scale investment) iff
      beat_rate          >= BEAT_THRESHOLD      AND
      classical_headroom >= HEADROOM_THRESHOLD
  else NO-GO.

  Rationale: quantum can only help where (a) classical is leaving objective on
  the table (headroom) and (b) QAOA already shows it can match/exceed classical
  at small scale (beat rate). The rule is intentionally simple and auditable.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from benchmark import run_cell

BEAT_THRESHOLD = 0.30
HEADROOM_THRESHOLD = 0.02  # classical leaves >=2% of the optimum on the table


def small_n_diagnostics(
    density: float,
    noise: float,
    n: int = 8,
    k: int = 3,
    n_instances: int = 20,
    qaoa_seeds: int = 3,
    p: int = 1,
    base_seed: int = 5000,
    kind: str = "standard",
    frustration: float = 0.6,
) -> Dict:
    """Compute the cheap small-n diagnostic features for one problem family."""
    agg = run_cell(
        n=n, k=k, density=density, noise=noise,
        n_instances=n_instances, qaoa_seeds=qaoa_seeds, p=p,
        methods=["greedy", "sa", "qaoa_xy"], base_seed=base_seed, verbose=False,
        kind=kind, frustration=frustration,
    )
    q = agg["methods"]["qaoa_xy"]
    sa = agg["methods"]["sa"]
    greedy = agg["methods"]["greedy"]
    eff = agg["effect_size_qaoa_vs_classical"]
    return {
        "density": density, "noise": noise, "n": n, "kind": kind,
        "qaoa_mean_ratio": q["mean_ratio"],
        "classical_mean_ratio": sa["mean_ratio"],
        "optimality_gap": 1.0 - q["mean_ratio"],
        "classical_headroom": 1.0 - sa["mean_ratio"],
        "greedy_headroom": 1.0 - greedy["mean_ratio"],
        "beat_rate": eff["qaoa_beats_classical_instance_rate"],
        "seed_variance": q["within_instance_seed_variance"],
        "cohens_d": eff["cohens_d"],
    }


def go_no_go(features: Dict) -> Dict:
    """Apply the committed decision rule to small-n diagnostics."""
    go = (features["beat_rate"] >= BEAT_THRESHOLD and
          features["classical_headroom"] >= HEADROOM_THRESHOLD)
    reasons = []
    reasons.append(
        f"beat_rate={features['beat_rate']:.2f} "
        f"({'>=' if features['beat_rate'] >= BEAT_THRESHOLD else '<'} {BEAT_THRESHOLD})")
    reasons.append(
        f"classical_headroom={features['classical_headroom']:.3f} "
        f"({'>=' if features['classical_headroom'] >= HEADROOM_THRESHOLD else '<'} {HEADROOM_THRESHOLD})")
    return {
        "decision": "GO" if go else "NO-GO",
        "rationale": "; ".join(reasons),
    }


def actual_outcome_large_n(
    density: float,
    noise: float,
    n: int = 14,
    k: int = 4,
    n_instances: int = 15,
    qaoa_seeds: int = 3,
    p: int = 1,
    base_seed: int = 9000,
    kind: str = "standard",
    frustration: float = 0.6,
) -> Dict:
    """
    Ground-truth outcome at larger n: did QAOA actually beat classical often
    enough to justify the investment? Uses the SAME beat-rate criterion so the
    prediction and the outcome are directly comparable.
    """
    agg = run_cell(
        n=n, k=k, density=density, noise=noise,
        n_instances=n_instances, qaoa_seeds=qaoa_seeds, p=p,
        methods=["greedy", "sa", "qaoa_xy"], base_seed=base_seed, verbose=False,
        kind=kind, frustration=frustration,
    )
    eff = agg["effect_size_qaoa_vs_classical"]
    beat_rate = eff["qaoa_beats_classical_instance_rate"]
    return {
        "density": density, "noise": noise, "n": n,
        "large_n_beat_rate": beat_rate,
        "actual": "GO" if beat_rate >= BEAT_THRESHOLD else "NO-GO",
        "qaoa_mean_ratio": agg["methods"]["qaoa_xy"]["mean_ratio"],
        "classical_mean_ratio": agg["methods"]["sa"]["mean_ratio"],
    }


def validate_predictor(
    families: List[Dict],
    small_n: int = 8,
    large_n: int = 14,
    n_instances_small: int = 20,
    n_instances_large: int = 15,
    qaoa_seeds: int = 3,
) -> Dict:
    """
    For each problem family (density, noise): predict GO/NO-GO from small-n,
    measure the actual GO/NO-GO at large n, and report predictive accuracy.
    """
    rows = []
    for fam in families:
        feats = small_n_diagnostics(
            fam["density"], fam["noise"], n=small_n,
            n_instances=n_instances_small, qaoa_seeds=qaoa_seeds,
        )
        pred = go_no_go(feats)
        actual = actual_outcome_large_n(
            fam["density"], fam["noise"], n=large_n,
            n_instances=n_instances_large, qaoa_seeds=qaoa_seeds,
        )
        rows.append({
            "density": fam["density"], "noise": fam["noise"],
            "predicted": pred["decision"], "actual": actual["actual"],
            "correct": pred["decision"] == actual["actual"],
            "small_n_beat_rate": feats["beat_rate"],
            "large_n_beat_rate": actual["large_n_beat_rate"],
            "small_n_headroom": feats["classical_headroom"],
            "rationale": pred["rationale"],
        })
    accuracy = float(np.mean([r["correct"] for r in rows])) if rows else 0.0
    return {"accuracy": accuracy, "n_families": len(rows), "results": rows}


def validate_predictor_heldout(
    families: List[Dict],
    small_n: int = 8,
    large_n: int = 14,
    n_instances_small: int = 15,
    n_instances_large: int = 10,
    qaoa_seeds: int = 3,
) -> Dict:
    """
    EXTERNAL validity test (#5): leave-one-family-out cross-validation.

    For each family we (1) compute small-n diagnostics, (2) compute the true
    large-n outcome. Then, for each held-out family, we FIT the decision
    thresholds on the *other* families' (diagnostics -> outcome) pairs and
    predict the held-out family from its diagnostics alone. This tests whether
    the go/no-go signal extrapolates to families never used to set the rule —
    not just interpolation within one family.

    Each family dict may specify: density, noise, kind ('standard'|'hard'),
    frustration, k, small_k, large_k.
    """
    # 1. Gather diagnostics + outcomes for every family (the expensive part).
    data = []
    for fam in families:
        feats = small_n_diagnostics(
            fam["density"], fam.get("noise", 0.0), n=small_n,
            k=fam.get("small_k", max(2, small_n // 3)),
            n_instances=n_instances_small, qaoa_seeds=qaoa_seeds,
            kind=fam.get("kind", "standard"), frustration=fam.get("frustration", 0.6),
        )
        actual = actual_outcome_large_n(
            fam["density"], fam.get("noise", 0.0), n=large_n,
            k=fam.get("large_k", max(2, large_n // 3)),
            n_instances=n_instances_large, qaoa_seeds=qaoa_seeds,
            kind=fam.get("kind", "standard"), frustration=fam.get("frustration", 0.6),
        )
        data.append({"fam": fam, "feats": feats, "actual": actual["actual"],
                     "large_n_beat_rate": actual["large_n_beat_rate"]})

    # 2. Leave-one-out: fit thresholds on the rest, predict the held-out one.
    rows = []
    for i, d in enumerate(data):
        train = [data[j] for j in range(len(data)) if j != i]
        thr = _fit_thresholds(train)
        feats = d["feats"]
        pred = ("GO" if (feats["beat_rate"] >= thr["beat"] and
                         feats["classical_headroom"] >= thr["headroom"]) else "NO-GO")
        rows.append({
            "density": d["fam"]["density"], "kind": d["fam"].get("kind", "standard"),
            "predicted": pred, "actual": d["actual"],
            "correct": pred == d["actual"],
            "small_n_beat_rate": feats["beat_rate"],
            "small_n_headroom": feats["classical_headroom"],
            "small_n_greedy_headroom": feats["greedy_headroom"],
            "large_n_beat_rate": d["large_n_beat_rate"],
            "fitted_beat_thr": thr["beat"], "fitted_headroom_thr": thr["headroom"],
        })
    accuracy = float(np.mean([r["correct"] for r in rows])) if rows else 0.0
    labels = set(d["actual"] for d in data)
    return {
        "accuracy": accuracy, "n_families": len(rows), "results": rows,
        "degenerate": len(labels) < 2,
        "note": ("All families share one outcome label; high accuracy is "
                 "expected and NOT strong evidence — a GO case requires a regime "
                 "with classical headroom (see docs/limitations.md)."
                 if len(labels) < 2 else "Both GO and NO-GO present: genuine test."),
    }


def _fit_thresholds(train: List[Dict]) -> Dict:
    """Pick beat/headroom thresholds that best separate GO from NO-GO on the
    training families. Falls back to the committed defaults when training labels
    are single-class (nothing to separate)."""
    labels = set(d["actual"] for d in train)
    if len(labels) < 2:
        return {"beat": BEAT_THRESHOLD, "headroom": HEADROOM_THRESHOLD}
    # Simple 1-D search: choose thresholds maximising training accuracy.
    beats = sorted(set(d["feats"]["beat_rate"] for d in train) | {BEAT_THRESHOLD})
    heads = sorted(set(d["feats"]["classical_headroom"] for d in train) | {HEADROOM_THRESHOLD})
    best, best_acc = {"beat": BEAT_THRESHOLD, "headroom": HEADROOM_THRESHOLD}, -1.0
    for bt in beats:
        for ht in heads:
            acc = np.mean([
                ((d["feats"]["beat_rate"] >= bt and d["feats"]["classical_headroom"] >= ht)
                 == (d["actual"] == "GO"))
                for d in train
            ])
            if acc > best_acc:
                best_acc, best = acc, {"beat": float(bt), "headroom": float(ht)}
    return best
