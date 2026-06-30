"""
Exact Solver Module
Provides GROUND TRUTH for the cardinality-constrained 0-1 quadratic optimization
problem: maximise a quadratic objective subject to selecting EXACTLY k items
(equality constraint Σx = k). NOTE: there is no capacity/weight constraint, so
this is NOT the (capacity-constrained) quadratic knapsack; it is the
equality-cardinality quadratic binary program, related to the
heaviest/densest-k-subgraph and maximum-diversity families. See
docs/problem_definition.md and docs/references.md.

Why this module exists
----------------------
Without the true optimum, statements like "QAOA tied the greedy heuristic" are
meaningless: the baseline might simply be bad. With ground truth we can report a
true approximation ratio  r = obtained / optimum  for every method, turning
anecdotes ("it tied") into claims ("QAOA reaches 0.97 of optimum, CP-SAT 1.0,
greedy 0.94").

Two backends
------------
1. ``brute_force_optimum`` : enumerates all C(n, k) feasible subsets. Exact and
   assumption-free. Practical up to ~n=24 (C(24,12) ~ 2.7M evaluations).
2. ``cpsat_optimum``        : Google OR-Tools CP-SAT. Exact (or near-exact with a
   proven gap) for larger n where brute force is infeasible. Floats are scaled to
   integers, so it is exact up to the rounding resolution.

The objective maximised is the REAL objective (benefit - conflict):

    f(x) = Σ_i b_i x_i  -  Σ_{i<j} c_ij x_i x_j      s.t.  Σ_i x_i = k
"""

from __future__ import annotations

import time
from itertools import combinations
from typing import Dict, Optional, Tuple

import numpy as np

try:
    from ortools.sat.python import cp_model
    ORTOOLS_AVAILABLE = True
except ImportError:
    ORTOOLS_AVAILABLE = False


def objective_value(
    solution: np.ndarray,
    benefits: np.ndarray,
    conflicts: np.ndarray,
) -> float:
    """Real objective f(x) = Σ b_i x_i - Σ_{i<j} c_ij x_i x_j."""
    sel = np.flatnonzero(solution)
    total_benefit = float(benefits[sel].sum())
    total_conflict = 0.0
    for a in range(len(sel)):
        i = sel[a]
        for b in range(a + 1, len(sel)):
            total_conflict += conflicts[i, sel[b]]
    return total_benefit - total_conflict


# ============================================================
# 1. Brute-force exact optimum (assumption-free ground truth)
# ============================================================

def brute_force_optimum(
    benefits: np.ndarray,
    conflicts: np.ndarray,
    k: int,
    max_combinations: int = 5_000_000,
) -> Tuple[np.ndarray, float, Dict]:
    """
    Exact optimum by enumerating every feasible (exactly-k) subset.

    Returns
    -------
    best_solution : np.ndarray   binary vector
    best_value    : float        true optimal objective
    info          : dict         metadata (runtime, evaluated count, ...)

    Raises
    ------
    ValueError if C(n, k) exceeds ``max_combinations`` (use CP-SAT instead).
    """
    start = time.time()
    n = len(benefits)

    from math import comb
    num_subsets = comb(n, k)
    if num_subsets > max_combinations:
        raise ValueError(
            f"C({n},{k}) = {num_subsets:,} exceeds max_combinations="
            f"{max_combinations:,}. Use cpsat_optimum for ground truth instead."
        )

    # Pre-extract upper-triangular conflicts once for speed.
    best_value = -np.inf
    best_indices: Tuple[int, ...] = tuple(range(k))

    for combo in combinations(range(n), k):
        idx = np.array(combo)
        benefit = benefits[idx].sum()
        conflict = 0.0
        for a in range(k):
            ia = combo[a]
            row = conflicts[ia]
            for b in range(a + 1, k):
                conflict += row[combo[b]]
        value = benefit - conflict
        if value > best_value:
            best_value = value
            best_indices = combo

    best_solution = np.zeros(n, dtype=int)
    best_solution[list(best_indices)] = 1

    info = {
        "solver": "brute_force",
        "optimal": True,
        "num_subsets_evaluated": num_subsets,
        "runtime": time.time() - start,
        "best_value": float(best_value),
    }
    return best_solution, float(best_value), info


# ============================================================
# 2. CP-SAT exact / near-exact optimum (scales past brute force)
# ============================================================

def feasible_value_range(
    benefits: np.ndarray,
    conflicts: np.ndarray,
    k: int,
    max_combinations: int = 5_000_000,
) -> Tuple[float, float]:
    """
    Return (worst, best) REAL objective over all feasible (exactly-k) subsets.

    The worst feasible value is needed for the *normalised* approximation ratio
    used throughout the QAOA literature,

        r = (obtained - C_min) / (C_max - C_min)  in [0, 1],

    which is well-behaved even when the raw objective can be negative.
    """
    from math import comb
    n = len(benefits)
    if comb(n, k) > max_combinations:
        raise ValueError("feasible_value_range: too many subsets for enumeration.")
    best, worst = -np.inf, np.inf
    for combo in combinations(range(n), k):
        benefit = benefits[list(combo)].sum()
        conflict = 0.0
        for a in range(k):
            ia = combo[a]
            for b in range(a + 1, k):
                conflict += conflicts[ia, combo[b]]
        value = benefit - conflict
        best = max(best, value)
        worst = min(worst, value)
    return float(worst), float(best)


def cpsat_optimum(
    benefits: np.ndarray,
    conflicts: np.ndarray,
    k: int,
    scale: int = 10_000,
    time_limit_s: float = 30.0,
) -> Tuple[np.ndarray, float, Dict]:
    """
    Exact (or proven-gap) optimum via OR-Tools CP-SAT.

    Floats are scaled by ``scale`` and rounded to integers because CP-SAT is an
    integer solver; the result is exact up to that resolution. The quadratic
    conflict term  c_ij x_i x_j  is linearised with an AND variable
    y_ij <= x_i, y_ij <= x_j, y_ij >= x_i + x_j - 1.

    Returns (solution, value, info). ``info['optimal']`` is True only if CP-SAT
    proved optimality within the time limit.
    """
    if not ORTOOLS_AVAILABLE:
        raise ImportError(
            "OR-Tools not installed. `pip install ortools` to use CP-SAT, "
            "or fall back to brute_force_optimum for small n."
        )

    start = time.time()
    n = len(benefits)
    model = cp_model.CpModel()

    x = [model.NewBoolVar(f"x{i}") for i in range(n)]
    model.Add(sum(x) == k)

    obj_terms = []
    for i in range(n):
        obj_terms.append(int(round(benefits[i] * scale)) * x[i])

    for i in range(n):
        for j in range(i + 1, n):
            cij = conflicts[i, j]
            if cij != 0:  # penalties (cij>0) and synergies (cij<0) both supported
                # y = x_i AND x_j (forced exactly by the three constraints), so
                # the contribution -cij*y is correct for either sign.
                y = model.NewBoolVar(f"y_{i}_{j}")
                model.Add(y <= x[i])
                model.Add(y <= x[j])
                model.Add(y >= x[i] + x[j] - 1)
                obj_terms.append(-int(round(cij * scale)) * y)

    model.Maximize(sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_search_workers = 8
    status = solver.Solve(model)

    solution = np.array([int(solver.Value(x[i])) for i in range(n)], dtype=int)
    # Recompute the true (unscaled) objective from the solution for honesty.
    value = objective_value(solution, benefits, conflicts)

    info = {
        "solver": "cpsat",
        "optimal": status == cp_model.OPTIMAL,
        "status": solver.StatusName(status),
        "scaled_objective": solver.ObjectiveValue() / scale,
        "best_bound": solver.BestObjectiveBound() / scale,
        "runtime": time.time() - start,
        "scale": scale,
    }
    return solution, float(value), info


def exact_optimum(
    benefits: np.ndarray,
    conflicts: np.ndarray,
    k: int,
    brute_force_limit: int = 2_000_000,
) -> Tuple[np.ndarray, float, Dict]:
    """
    Convenience dispatcher: brute force when C(n,k) is small enough (assumption
    free), otherwise CP-SAT. This is the function the benchmark harness calls.
    """
    from math import comb
    n = len(benefits)
    if comb(n, k) <= brute_force_limit:
        return brute_force_optimum(benefits, conflicts, k,
                                   max_combinations=brute_force_limit)
    return cpsat_optimum(benefits, conflicts, k)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n, k = 12, 4
    b = rng.uniform(0.5, 1.5, n)
    c = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.3:
                c[i, j] = c[j, i] = rng.uniform(0.5, 2.0)

    sol_bf, val_bf, info_bf = brute_force_optimum(b, c, k)
    print(f"Brute force optimum: {val_bf:.4f}  ({info_bf['num_subsets_evaluated']} subsets, "
          f"{info_bf['runtime']*1000:.1f} ms)")

    if ORTOOLS_AVAILABLE:
        sol_cp, val_cp, info_cp = cpsat_optimum(b, c, k)
        print(f"CP-SAT optimum:      {val_cp:.4f}  (status={info_cp['status']}, "
              f"optimal={info_cp['optimal']})")
        assert np.array_equal(sol_bf, sol_cp) or abs(val_bf - val_cp) < 1e-6, \
            "CP-SAT and brute force disagree!"
        print("[OK] CP-SAT matches brute force.")
    else:
        print("(OR-Tools not installed; CP-SAT check skipped.)")
