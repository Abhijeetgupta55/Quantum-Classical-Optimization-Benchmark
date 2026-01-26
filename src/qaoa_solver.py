"""
QAOA Solver Module
Implements Quantum Approximate Optimization Algorithm using Qiskit.

DESIGN PRINCIPLES:
- Solves ONLY the QUBO
- Never claims real objective quality
- QUBO energy is diagnostic, not comparable
- Deterministic when seed is provided
"""

import numpy as np
from typing import Tuple, Dict, Optional
import time

try:
    from qiskit.primitives import StatevectorSampler
    from qiskit_algorithms import QAOA
    from qiskit_algorithms.optimizers import COBYLA
    from qiskit_optimization import QuadraticProgram
    from qiskit_optimization.algorithms import MinimumEigenOptimizer
    QISKIT_AVAILABLE = True
except ImportError as e:
    QISKIT_AVAILABLE = False
    print(f"Warning: Qiskit not available. Error: {e}")


def solve_qaoa(
    Q: np.ndarray,
    k: int,
    reps: int = 1,
    max_iterations: int = 50,
    seed: Optional[int] = None
) -> Tuple[np.ndarray, float, Dict]:
    """
    Solve QUBO using QAOA.

    Returns:
    - solution        : binary vector
    - qubo_energy     : Hamiltonian value (diagnostic only)
    - info            : solver metadata
    """

    if not QISKIT_AVAILABLE:
        raise ImportError("Qiskit not available. Cannot run QAOA solver.")

    start_time = time.time()
    n = Q.shape[0]

    # Hard size guard for statevector simulation
    if n > 10:
        raise RuntimeError(
            "QAOA simulation skipped: n > 10 is computationally prohibitive "
            "for statevector simulation on local hardware."
        )

    # -------------------------
    # Build QuadraticProgram
    # -------------------------
    qp = QuadraticProgram()
    for i in range(n):
        qp.binary_var(name=f"x{i}")

    linear = {}
    quadratic = {}

    for i in range(n):
        if Q[i, i] != 0:
            linear[f"x{i}"] = float(Q[i, i])

    for i in range(n):
        for j in range(i + 1, n):
            if Q[i, j] != 0:
                quadratic[(f"x{i}", f"x{j}")] = float(Q[i, j])

    qp.minimize(linear=linear, quadratic=quadratic)

    # -------------------------
    # Configure QAOA
    # -------------------------
    optimizer = COBYLA(maxiter=max_iterations)

    sampler = StatevectorSampler(seed=seed)

    qaoa = QAOA(
        sampler=sampler,
        optimizer=optimizer,
        reps=reps,
        initial_point=None
    )

    algorithm = MinimumEigenOptimizer(qaoa)

    try:
        result = algorithm.solve(qp)

        solution = np.array([int(v) for v in result.x])
        qubo_energy = float(result.fval)

        solver_result = result.min_eigen_solver_result

        runtime = time.time() - start_time

        info = {
            'solver': 'qaoa',
            'num_selected': int(np.sum(solution)),
            'qubo_energy': qubo_energy,          # diagnostic only
            'runtime': runtime,
            'reps': reps,
            'num_qubits': n,
            'cardinality_satisfied': int(np.sum(solution)) == k,
            'optimizer_evals': getattr(solver_result, 'optimizer_evals', None),
            'status': 'success'
        }

    except Exception as e:
        print(f"QAOA failed: {e}")

        solution = np.zeros(n, dtype=int)
        selected = np.random.choice(n, size=min(k, n), replace=False)
        solution[selected] = 1

        qubo_energy = float("inf")

        info = {
            'solver': 'qaoa',
            'num_selected': int(np.sum(solution)),
            'qubo_energy': qubo_energy,
            'runtime': time.time() - start_time,
            'reps': reps,
            'num_qubits': n,
            'cardinality_satisfied': False,
            'status': f'failed: {e}'
        }

    return solution, qubo_energy, info
