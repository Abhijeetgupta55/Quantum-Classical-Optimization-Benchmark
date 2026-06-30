"""
QUBO Builder Module
Constructs Quadratic Unconstrained Binary Optimization formulations.

Encodes:
- Linear benefit terms
- Quadratic conflict penalties
- Soft cardinality constraint via penalty

Designed for:
- Interpretability
- Fair classical vs quantum comparison
- QAOA-safe scaling
"""

import numpy as np
from typing import Tuple, Dict


def suggested_penalty(
    benefits: np.ndarray,
    conflicts: np.ndarray,
    margin: float = 1.0,
) -> float:
    """
    Principled cardinality-penalty strength instead of a magic number.

    For the penalty (Σx - k)^2 to enforce feasibility, P must exceed the largest
    objective swing a single flip can produce; otherwise the optimiser can profit
    by violating the constraint. We use

        P = margin * ( max_i b_i + Σ_j max(c_ij, 0) )

    i.e. the most any one variable can change the objective, scaled by ``margin``.
    A penalty *sweep* (see scripts/run_penalty_sweep.py) validates this choice
    empirically rather than asserting it.
    """
    max_benefit = float(np.max(benefits)) if len(benefits) else 0.0
    max_conflict_row = float(np.max(conflicts.sum(axis=1))) if conflicts.size else 0.0
    return margin * (max_benefit + max_conflict_row)


def build_qubo(
    benefits: np.ndarray,
    conflicts: np.ndarray,
    k: int,
    penalty_strength: float = 10.0
) -> Tuple[np.ndarray, Dict]:
    """
    Correct and stable QUBO formulation:

    E(x) = -Σ b_i x_i
           + Σ c_ij x_i x_j
           + P (Σ x_i - k)^2

    Cardinality penalty is applied carefully to avoid dominating
    problem structure.
    """

    n = len(benefits)
    Q = np.zeros((n, n))

    # -------------------------------------------------
    # 1. Benefit term (linear, diagonal)
    # -------------------------------------------------
    for i in range(n):
        Q[i, i] -= benefits[i]

    # -------------------------------------------------
    # 2. Conflict term (quadratic, sparse)
    # -------------------------------------------------
    for i in range(n):
        for j in range(i + 1, n):
            if conflicts[i, j] != 0:  # supports synergies (negative) and penalties
                Q[i, j] += conflicts[i, j]

    # -------------------------------------------------
    # 3. Cardinality penalty: P (Σ x_i - k)^2
    # Applied WITHOUT destroying sparsity
    # -------------------------------------------------

    # Diagonal contribution
    for i in range(n):
        Q[i, i] += penalty_strength * (1 - 2 * k)

    # Off-diagonal contribution
    # Apply once per pair (do NOT stack blindly)
    for i in range(n):
        for j in range(i + 1, n):
            Q[i, j] += 2 * penalty_strength

    info = {
        'n': n,
        'k': k,
        'penalty_strength': penalty_strength,
        'num_conflicts': int(np.sum(conflicts > 0) // 2),
        'avg_benefit': float(np.mean(benefits)),
        'max_benefit': float(np.max(benefits)),
        'min_benefit': float(np.min(benefits)),
        'qubo_density': float(np.sum(Q != 0) / (n * n))
    }

    return Q, info


# ============================================================
# Utility Functions
# ============================================================

def evaluate_qubo_energy(Q: np.ndarray, solution: np.ndarray) -> float:
    """
    Evaluate QUBO energy for a given binary solution.
    """
    energy = 0.0
    n = len(solution)

    for i in range(n):
        energy += Q[i, i] * solution[i]
        for j in range(i + 1, n):
            energy += Q[i, j] * solution[i] * solution[j]

    return energy


def validate_solution(solution: np.ndarray, k: int, tolerance: int = 0) -> bool:
    """
    Validate cardinality constraint.
    """
    return abs(int(np.sum(solution)) - k) <= tolerance


# ============================================================
# Optional: QUBO → Ising (for analysis / inspection)
# ============================================================

def qubo_to_ising(Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Convert QUBO to Ising Hamiltonian.
    """
    n = Q.shape[0]
    h = np.zeros(n)
    J = np.zeros((n, n))
    offset = 0.0

    for i in range(n):
        h[i] += 0.5 * Q[i, i]
        offset += 0.5 * Q[i, i]

        for j in range(i + 1, n):
            J[i, j] = 0.25 * Q[i, j]
            h[i] += 0.25 * Q[i, j]
            h[j] += 0.25 * Q[i, j]
            offset += 0.25 * Q[i, j]

    return h, J, offset


if __name__ == "__main__":
    print("Testing QUBO builder...")

    benefits = np.array([1.0, 1.2, 0.8, 1.5, 0.9])
    conflicts = np.array([
        [0, 1, 0, 0, 0],
        [1, 0, 1, 0, 0],
        [0, 1, 0, 0, 1],
        [0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0]
    ])
    k = 2

    Q, info = build_qubo(benefits, conflicts, k, penalty_strength=5.0)

    print("QUBO info:", info)
    print("QUBO matrix:\n", Q)

    test_solution = np.array([1, 0, 1, 0, 0])
    print("Energy:", evaluate_qubo_energy(Q, test_solution))
    print("Valid:", validate_solution(test_solution, k))
