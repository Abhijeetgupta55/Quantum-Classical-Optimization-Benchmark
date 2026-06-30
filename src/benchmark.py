"""
Statistical Benchmark Engine
============================

Turns the project from anecdote ("one instance, one seed") into measurement.

For each experimental cell (n, k, density, noise) it:
  - generates ``n_instances`` INDEPENDENT random instances (distinct seeds),
  - computes exact ground truth (optimum and worst feasible value) so every
    method gets a true, normalised approximation ratio
        r = (obj - C_min) / (C_max - C_min)  in [0, 1],
  - runs each requested solver (greedy, simulated annealing, CP-SAT, and QAOA
    variants), using multiple QAOA seeds per instance,
  - aggregates with bootstrap 95% confidence intervals and, for QAOA, separates
    between-instance variance from seed-to-seed variance.

This is the harness the headline claims are built on, so it pre-commits to a
single primary metric: the normalised approximation ratio.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np

from data_generator import generate_problem_instance, generate_hard_instance
from exact_solver import exact_optimum, feasible_value_range
from classical_solver import solve_greedy, solve_simulated_annealing
from metrics import (
    calculate_objective_value, bootstrap_ci, cohens_d, variance_decomposition,
)


def _normalised_ratio(obj: float, worst: float, best: float) -> float:
    if best - worst < 1e-12:
        return 1.0
    return float((obj - worst) / (best - worst))


def run_instance(
    n: int,
    k: int,
    density: float,
    noise: float,
    instance_seed: int,
    methods: List[str],
    qaoa_seeds: int = 3,
    p: int = 1,
    qaoa_maxiter: int = 100,
    kind: str = "standard",
    frustration: float = 0.6,
) -> Dict:
    """
    Evaluate one problem instance with all requested methods.

    methods may contain: 'greedy', 'sa', 'cpsat', 'qaoa_xy', 'qaoa_x'.
    kind='standard' uses the easy generator; kind='hard' uses the frustrated,
    mixed-sign generator (creates real classical headroom at scale).
    Returns a record with per-method normalised approximation ratios.
    """
    if kind == "hard":
        benefits, conflicts = generate_hard_instance(
            n=n, k=k, conflict_density=density, frustration=frustration,
            seed=instance_seed)
    else:
        benefits, conflicts = generate_problem_instance(
            n=n, k=k, conflict_density=density, noise_level=noise, seed=instance_seed)

    # Ground truth (assumption-free for small n).
    worst, best = feasible_value_range(benefits, conflicts, k)
    _, optimum, opt_info = exact_optimum(benefits, conflicts, k)

    record: Dict = {
        "instance_seed": instance_seed,
        "optimum": optimum,
        "worst_feasible": worst,
        "methods": {},
    }

    if "greedy" in methods:
        sol, _, info = solve_greedy(benefits, conflicts, k)
        obj = calculate_objective_value(sol, benefits, conflicts)
        record["methods"]["greedy"] = {
            "objective": obj, "ratio": _normalised_ratio(obj, worst, best),
            "runtime": info["runtime"], "feasible": int(sol.sum()) == k,
        }

    if "sa" in methods:
        sol, _, info = solve_simulated_annealing(benefits, conflicts, k, seed=instance_seed)
        obj = calculate_objective_value(sol, benefits, conflicts)
        record["methods"]["sa"] = {
            "objective": obj, "ratio": _normalised_ratio(obj, worst, best),
            "runtime": info["runtime"], "feasible": int(sol.sum()) == k,
        }

    if "cpsat" in methods:
        from exact_solver import cpsat_optimum
        sol, obj, info = cpsat_optimum(benefits, conflicts, k)
        record["methods"]["cpsat"] = {
            "objective": obj, "ratio": _normalised_ratio(obj, worst, best),
            "runtime": info["runtime"], "feasible": int(sol.sum()) == k,
            "proved_optimal": info["optimal"],
        }

    for mixer_key, mixer in [("qaoa_xy", "xy"), ("qaoa_x", "x")]:
        if mixer_key not in methods:
            continue
        from qaoa import solve_qaoa
        ratios, objs, card_ok, feas_fracs = [], [], 0, []
        for s in range(qaoa_seeds):
            sol, obj, info = solve_qaoa(
                benefits, conflicts, k, p=p, mixer=mixer,
                maxiter=qaoa_maxiter, seed=instance_seed * 1000 + s,
            )
            objs.append(obj)
            ratios.append(_normalised_ratio(obj, worst, best))
            card_ok += int(info["cardinality_satisfied"])
            feas_fracs.append(info["feasible_sampled_fraction"])
        record["methods"][mixer_key] = {
            "objectives": objs,
            "ratios": ratios,
            "mean_ratio": float(np.mean(ratios)),
            "best_ratio": float(np.max(ratios)),
            "std_ratio": float(np.std(ratios)),
            "cardinality_rate": card_ok / qaoa_seeds,
            "mean_feasible_fraction": float(np.mean(feas_fracs)),
            "p": p,
        }

    return record


def run_cell(
    n: int,
    k: int,
    density: float,
    noise: float,
    n_instances: int = 30,
    base_seed: int = 1000,
    methods: Optional[List[str]] = None,
    qaoa_seeds: int = 3,
    p: int = 1,
    qaoa_maxiter: int = 100,
    verbose: bool = True,
    kind: str = "standard",
    frustration: float = 0.6,
) -> Dict:
    """Run a full cell of ``n_instances`` independent instances and aggregate."""
    if methods is None:
        methods = ["greedy", "sa", "qaoa_xy"]

    t0 = time.time()
    records = []
    for i in range(n_instances):
        rec = run_instance(
            n, k, density, noise, base_seed + i, methods,
            qaoa_seeds=qaoa_seeds, p=p, qaoa_maxiter=qaoa_maxiter,
            kind=kind, frustration=frustration,
        )
        records.append(rec)
        if verbose and (i + 1) % max(1, n_instances // 10) == 0:
            print(f"    instance {i+1}/{n_instances} done", flush=True)

    agg = aggregate_cell(records, methods, qaoa_seeds)
    agg["config"] = {
        "n": n, "k": k, "density": density, "noise": noise,
        "n_instances": n_instances, "qaoa_seeds": qaoa_seeds, "p": p,
        "kind": kind, "frustration": frustration,
    }
    agg["wall_time_s"] = time.time() - t0
    agg["records"] = records
    return agg


def aggregate_cell(records: List[Dict], methods: List[str], qaoa_seeds: int) -> Dict:
    """Aggregate per-instance ratios into means, bootstrap CIs, variance split."""
    summary: Dict = {"methods": {}}

    # Classical / exact: one ratio per instance.
    for m in ["greedy", "sa", "cpsat"]:
        if m not in methods:
            continue
        ratios = [r["methods"][m]["ratio"] for r in records if m in r["methods"]]
        ci = bootstrap_ci(ratios, seed=0)
        summary["methods"][m] = {
            "mean_ratio": ci["point"], "ci95_lo": ci["lo"], "ci95_hi": ci["hi"],
            "n_instances": ci["n"],
            "mean_runtime": float(np.mean([r["methods"][m]["runtime"] for r in records])),
        }

    # QAOA: mean ratio per instance (over seeds), then bootstrap over instances.
    for m in ["qaoa_xy", "qaoa_x"]:
        if m not in methods:
            continue
        per_instance_mean = [r["methods"][m]["mean_ratio"] for r in records]
        ratios_by_instance = {i: r["methods"][m]["ratios"] for i, r in enumerate(records)}
        ci = bootstrap_ci(per_instance_mean, seed=0)
        vdec = variance_decomposition(ratios_by_instance)
        summary["methods"][m] = {
            "mean_ratio": ci["point"], "ci95_lo": ci["lo"], "ci95_hi": ci["hi"],
            "n_instances": ci["n"],
            "mean_cardinality_rate": float(np.mean([r["methods"][m]["cardinality_rate"] for r in records])),
            "mean_feasible_fraction": float(np.mean([r["methods"][m]["mean_feasible_fraction"] for r in records])),
            "between_instance_variance": vdec["between_instance_variance"],
            "within_instance_seed_variance": vdec["within_instance_variance"],
            "fraction_variance_from_instance": vdec["fraction_instance"],
            "mean_runtime": float(np.mean([
                np.mean(r["methods"][m].get("runtime", 0)) if "runtime" in r["methods"][m] else 0
                for r in records
            ])),
        }

    # Head-to-head effect size: best QAOA variant vs best classical, on per-instance ratios.
    classical = [m for m in ["sa", "greedy"] if m in methods]
    quantum = [m for m in ["qaoa_xy", "qaoa_x"] if m in methods]
    if classical and quantum:
        cm, qm = classical[0], quantum[0]
        c_ratios = [r["methods"][cm]["ratio"] for r in records]
        q_ratios = [r["methods"][qm]["mean_ratio"] for r in records]
        summary["effect_size_qaoa_vs_classical"] = {
            "comparison": f"{qm} vs {cm}",
            "cohens_d": cohens_d(q_ratios, c_ratios),
            "mean_gap": float(np.mean(q_ratios) - np.mean(c_ratios)),
            "qaoa_beats_classical_instance_rate":
                float(np.mean([q > c for q, c in zip(q_ratios, c_ratios)])),
        }
    return summary
