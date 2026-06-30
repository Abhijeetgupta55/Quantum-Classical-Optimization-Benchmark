"""
Classical Solver Module
Implements classical heuristics for constrained subset-selection optimization.

Solvers:
1. Greedy (cost-aware, hard cardinality)
2. Simulated Annealing (hard cardinality, stochastic search)

NOTE:
- Classical solvers enforce cardinality exactly (hard constraint).
- Quantum solver uses soft constraint via penalty.
- This asymmetry is intentional and documented.
"""

import numpy as np
from typing import Tuple, Dict, Optional
import time


# ============================================================
# Greedy Solver (Cost-Aware)
# ============================================================

def solve_greedy(
    benefits: np.ndarray,
    conflicts: np.ndarray,
    k: int
) -> Tuple[np.ndarray, float, Dict]:
    """
    Cost-aware greedy solver.

    Strategy:
    - Sort items by benefit (descending)
    - Add item if its conflict cost does not outweigh its benefit
    - Ensure exactly k items via fallback (conflicts allowed, penalized)

    Returns solver-internal energy (-benefit + conflict),
    NOT to be used for cross-solver comparison.
    """

    start_time = time.time()
    n = len(benefits)
    solution = np.zeros(n, dtype=int)

    sorted_indices = np.argsort(-benefits)
    selected = []

    # Primary greedy pass (cost-aware)
    for idx in sorted_indices:
        if len(selected) >= k:
            break

        conflict_cost = sum(conflicts[idx, prev] for prev in selected)

        # Accept only if benefit dominates conflict cost
        if conflict_cost <= benefits[idx]:
            selected.append(idx)
            solution[idx] = 1

    # Fallback: ensure exactly k items are selected
    # (conflicts allowed and penalized in objective)
    if len(selected) < k:
        remaining = [i for i in sorted_indices if i not in selected]
        for idx in remaining:
            if len(selected) >= k:
                break
            selected.append(idx)
            solution[idx] = 1

    # Compute objective components
    total_benefit = np.sum(benefits * solution)
    total_conflict = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            if solution[i] == 1 and solution[j] == 1:
                total_conflict += conflicts[i, j]

    # Solver-internal energy (minimize)
    energy = -total_benefit + total_conflict
    runtime = time.time() - start_time

    info = {
        'solver': 'greedy',
        'num_selected': int(np.sum(solution)),
        'total_benefit': total_benefit,
        'total_conflict': total_conflict,
        'acceptance_ratio': int(np.sum(solution)) / k,
        'runtime': runtime,
        'feasible': True
    }

    return solution, energy, info


# ============================================================
# Simulated Annealing Solver
# ============================================================

def _auto_initial_temp(
    benefits: np.ndarray,
    conflicts: np.ndarray,
    k: int,
    n_samples: int = 50,
    accept_prob: float = 0.8,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """
    Calibrate the starting temperature so that the *average uphill move* is
    accepted with probability ``accept_prob`` (a standard SA warm-up). This
    removes ``initial_temp`` as a magic number and makes the schedule
    instance-adaptive — important for a baseline a reviewer must trust.
    """
    if rng is None:
        rng = np.random.default_rng()
    n = len(benefits)
    deltas = []
    sol = np.zeros(n, dtype=int)
    sol[rng.choice(n, size=k, replace=False)] = 1
    e = _calculate_energy(sol, benefits, conflicts)
    for _ in range(n_samples):
        nb = sol.copy()
        si = rng.choice(np.flatnonzero(nb == 1))
        ui = rng.choice(np.flatnonzero(nb == 0))
        nb[si], nb[ui] = 0, 1
        de = _calculate_energy(nb, benefits, conflicts) - e
        if de > 0:
            deltas.append(de)
        sol, e = nb, _calculate_energy(nb, benefits, conflicts)
    if not deltas:
        return 1.0
    avg_uphill = float(np.mean(deltas))
    # exp(-avg/ T) = accept_prob  =>  T = -avg / ln(accept_prob)
    return max(avg_uphill / (-np.log(accept_prob)), 1e-6)


def solve_simulated_annealing(
    benefits: np.ndarray,
    conflicts: np.ndarray,
    k: int,
    max_iterations: int = 2000,
    initial_temp: Optional[float] = None,
    cooling_rate: float = 0.98,
    num_restarts: int = 5,
    seed: Optional[int] = None
) -> Tuple[np.ndarray, float, Dict]:
    """
    Simulated annealing with a documented, fair tuning protocol.

    Protocol (so a negative result is trustworthy, not under-tuned):
    - **Initial temperature**: auto-calibrated per instance so the average
      uphill swap is accepted with probability ~0.8 at the start
      (``initial_temp=None``). A fixed value can still be forced.
    - **Cooling**: geometric, T <- cooling_rate * T (default 0.98, slow), with
      a numerical floor.
    - **Neighbourhood**: swap one selected item for one unselected item, which
      preserves the hard cardinality constraint Σx = k by construction.
    - **Restarts**: ``num_restarts`` independent runs from random feasible
      starts; the best solution across restarts is returned. This is the single
      biggest fix to the previous weak baseline.

    Returns solver-internal energy (-benefit + conflict); lower is better.
    """
    start_time = time.time()
    n = len(benefits)
    base_rng = np.random.default_rng(seed)

    global_best_solution = None
    global_best_energy = np.inf
    total_acceptances = 0
    total_improvements = 0

    for restart in range(max(1, num_restarts)):
        rng = np.random.default_rng(base_rng.integers(0, 2**31 - 1))

        temperature = (initial_temp if initial_temp is not None
                       else _auto_initial_temp(benefits, conflicts, k, rng=rng))

        current_solution = np.zeros(n, dtype=int)
        current_solution[rng.choice(n, size=k, replace=False)] = 1
        current_energy = _calculate_energy(current_solution, benefits, conflicts)
        best_solution = current_solution.copy()
        best_energy = current_energy

        for _ in range(max_iterations):
            neighbor = current_solution.copy()
            selected_idx = rng.choice(np.flatnonzero(neighbor == 1))
            unselected_idx = rng.choice(np.flatnonzero(neighbor == 0))
            neighbor[selected_idx] = 0
            neighbor[unselected_idx] = 1

            neighbor_energy = _calculate_energy(neighbor, benefits, conflicts)
            delta_energy = neighbor_energy - current_energy

            if delta_energy < 0 or rng.random() < np.exp(-delta_energy / temperature):
                current_solution = neighbor
                current_energy = neighbor_energy
                total_acceptances += 1
                if current_energy < best_energy:
                    best_solution = current_solution.copy()
                    best_energy = current_energy
                    total_improvements += 1

            temperature = max(temperature * cooling_rate, 1e-6)

        if best_energy < global_best_energy:
            global_best_energy = best_energy
            global_best_solution = best_solution.copy()

    runtime = time.time() - start_time

    info = {
        'solver': 'simulated_annealing',
        'num_selected': int(np.sum(global_best_solution)),
        'total_benefit': float(np.sum(benefits * global_best_solution)),
        'total_conflict': _calculate_conflicts(global_best_solution, conflicts),
        'runtime': runtime,
        'num_restarts': num_restarts,
        'iterations_per_restart': max_iterations,
        'acceptances': total_acceptances,
        'improvements': total_improvements,
        'cooling_rate': cooling_rate,
        'feasible': True
    }

    return global_best_solution, float(global_best_energy), info


# ============================================================
# Helper Functions
# ============================================================

def _calculate_energy(
    solution: np.ndarray,
    benefits: np.ndarray,
    conflicts: np.ndarray
) -> float:
    """Solver-internal energy: -benefit + conflict."""
    total_benefit = np.sum(benefits * solution)
    total_conflict = _calculate_conflicts(solution, conflicts)
    return -total_benefit + total_conflict


def _calculate_conflicts(
    solution: np.ndarray,
    conflicts: np.ndarray
) -> float:
    """Total conflict penalty."""
    n = len(solution)
    total = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            if solution[i] == 1 and solution[j] == 1:
                total += conflicts[i, j]
    return total


# ============================================================
# Optional Comparison Utility
# ============================================================

def compare_classical_solvers(
    benefits: np.ndarray,
    conflicts: np.ndarray,
    k: int,
    sa_iterations: int = 1000,
    seed: Optional[int] = None
) -> Dict:
    """
    Compare greedy vs simulated annealing.
    Intended for diagnostics, not final evaluation.
    """

    greedy_sol, greedy_energy, greedy_info = solve_greedy(benefits, conflicts, k)
    sa_sol, sa_energy, sa_info = solve_simulated_annealing(
        benefits, conflicts, k,
        max_iterations=sa_iterations,
        seed=seed
    )

    return {
        'greedy': {
            'solution': greedy_sol,
            'energy': greedy_energy,
            'info': greedy_info
        },
        'simulated_annealing': {
            'solution': sa_sol,
            'energy': sa_energy,
            'info': sa_info
        },
        'winner': 'greedy' if greedy_energy < sa_energy else 'simulated_annealing',
        'energy_gap': abs(greedy_energy - sa_energy)
    }
