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

def solve_simulated_annealing(
    benefits: np.ndarray,
    conflicts: np.ndarray,
    k: int,
    max_iterations: int = 1000,
    initial_temp: float = 1.0,
    cooling_rate: float = 0.95,
    seed: Optional[int] = None
) -> Tuple[np.ndarray, float, Dict]:
    """
    Simulated annealing solver with hard cardinality constraint.

    Notes:
    - Initialization intentionally ignores conflicts
      to test annealing's ability to escape poor starts.
    - Temperature floor prevents numerical instability.
    """

    if seed is not None:
        np.random.seed(seed)

    start_time = time.time()
    n = len(benefits)

    # Random feasible initialization (exact k)
    current_solution = np.zeros(n, dtype=int)
    selected_indices = np.random.choice(n, size=k, replace=False)
    current_solution[selected_indices] = 1

    current_energy = _calculate_energy(current_solution, benefits, conflicts)
    best_solution = current_solution.copy()
    best_energy = current_energy

    temperature = initial_temp
    acceptances = 0
    improvements = 0

    for iteration in range(max_iterations):

        # Neighbor: swap one selected with one unselected
        neighbor = current_solution.copy()

        selected_idx = np.random.choice(np.where(neighbor == 1)[0])
        unselected_idx = np.random.choice(np.where(neighbor == 0)[0])

        neighbor[selected_idx] = 0
        neighbor[unselected_idx] = 1

        neighbor_energy = _calculate_energy(neighbor, benefits, conflicts)
        delta_energy = neighbor_energy - current_energy

        # Metropolis criterion
        if delta_energy < 0 or np.random.random() < np.exp(-delta_energy / temperature):
            current_solution = neighbor
            current_energy = neighbor_energy
            acceptances += 1

            if current_energy < best_energy:
                best_solution = current_solution.copy()
                best_energy = current_energy
                improvements += 1

        # Cooling with floor
        temperature = max(temperature * cooling_rate, 1e-6)
        if temperature < 1e-4:
            break

    runtime = time.time() - start_time

    info = {
        'solver': 'simulated_annealing',
        'num_selected': int(np.sum(best_solution)),
        'total_benefit': np.sum(benefits * best_solution),
        'total_conflict': _calculate_conflicts(best_solution, conflicts),
        'runtime': runtime,
        'iterations': iteration + 1,
        'acceptances': acceptances,
        'improvements': improvements,
        'feasible': True
    }

    return best_solution, best_energy, info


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
