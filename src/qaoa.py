"""
QAOA Module (research-grade)
============================

Implements two QAOA formulations for the cardinality-constrained 0-1 quadratic
optimization problem (select EXACTLY k items, Σx = k; no capacity constraint —
this is not the capacity-based quadratic knapsack) and compares them head-to-head:

1. **Penalty QAOA** (the naive textbook encoding)
   - Standard transverse-field X mixer, initial state |+>^n.
   - The cardinality constraint Σx = k is a soft penalty P(Σx - k)^2 folded
     into the cost Hamiltonian. Feasibility is NOT guaranteed; the penalty
     strength P is a confound (see scripts/run_penalty_sweep.py).

2. **XY-mixer QAOA** (Hadfield et al., Quantum Alternating Operator Ansatz)
   - Ring XY mixer  H_M = Σ_i (X_i X_{i+1} + Y_i Y_{i+1})  conserves Hamming
     weight, so starting from the Dicke state |D^n_k> (equal superposition of
     all weight-k bitstrings) the search NEVER leaves the feasible subspace.
   - The cardinality constraint is enforced *by construction*; no penalty term,
     no magic number.  This is the technically interesting comparison.

References
----------
- Farhi, Goldstone, Gutmann (2014): A Quantum Approximate Optimization Algorithm.
- Hadfield et al. (2019): From the QAOA to a Quantum Alternating Operator Ansatz.
- Bärtschi & Eidenbenz (2019): Deterministic Preparation of Dicke States.

Implementation note
--------------------
For simulation at n<=~14 we prepare the Dicke state by exact state
initialisation (classically computed amplitudes). On real hardware one would use
the Bärtschi–Eidenbenz O(kn) Dicke circuit; that swap does not change the
algorithm being studied.
"""

from __future__ import annotations

import time
from itertools import combinations
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp, Statevector
    from qiskit.primitives import StatevectorEstimator, StatevectorSampler
    from scipy.optimize import minimize
    QISKIT_AVAILABLE = True
except ImportError as e:  # pragma: no cover
    QISKIT_AVAILABLE = False
    _IMPORT_ERROR = e

from qubo_builder import build_qubo, qubo_to_ising
from metrics import calculate_objective_value


# ============================================================
# Hamiltonian / state construction
# ============================================================

def cost_hamiltonian(Q: np.ndarray) -> SparsePauliOp:
    """
    Diagonal cost Hamiltonian H_C with H_C|x> = (x^T Q x)|x>, built from the
    QUBO via the standard x_i = (I - Z_i)/2 substitution. Minimising <H_C>
    minimises the QUBO. The constant offset is dropped (global phase only).
    """
    n = Q.shape[0]
    h, J, _offset = qubo_to_ising(Q)
    paulis: List[str] = []
    coeffs: List[float] = []
    for i in range(n):
        if abs(h[i]) > 1e-12:
            z = ["I"] * n
            z[n - 1 - i] = "Z"  # qiskit little-endian: qubit i -> rightmost
            paulis.append("".join(z))
            coeffs.append(h[i])
    for i in range(n):
        for j in range(i + 1, n):
            if abs(J[i, j]) > 1e-12:
                z = ["I"] * n
                z[n - 1 - i] = "Z"
                z[n - 1 - j] = "Z"
                paulis.append("".join(z))
                coeffs.append(J[i, j])
    if not paulis:  # degenerate (e.g. all-zero) — return identity*0
        return SparsePauliOp.from_list([("I" * n, 0.0)])
    return SparsePauliOp.from_list(list(zip(paulis, coeffs)))


def xy_ring_mixer(n: int) -> SparsePauliOp:
    """Ring XY mixer H_M = Σ_i (X_i X_{i+1} + Y_i Y_{i+1}), indices mod n.

    Each XX+YY term conserves total excitation number, so e^{-iβH_M} keeps any
    state inside its Hamming-weight subspace — even when Trotterised."""
    terms = []
    for i in range(n):
        j = (i + 1) % n
        for P in ("X", "Y"):
            s = ["I"] * n
            s[n - 1 - i] = P
            s[n - 1 - j] = P
            terms.append(("".join(s), 1.0))
    return SparsePauliOp.from_list(terms)


def dicke_statevector(n: int, k: int) -> np.ndarray:
    """Exact amplitudes of the Dicke state |D^n_k>: uniform over weight-k strings."""
    dim = 2 ** n
    vec = np.zeros(dim, dtype=complex)
    idxs = []
    for combo in combinations(range(n), k):
        bits = 0
        for i in combo:
            bits |= (1 << i)  # qubit i -> bit i (little-endian integer)
        idxs.append(bits)
    amp = 1.0 / np.sqrt(len(idxs))
    for b in idxs:
        vec[b] = amp
    return vec


# ============================================================
# Circuit construction
# ============================================================

def _cost_layer(qc: QuantumCircuit, Q: np.ndarray, gamma) -> None:
    """Append exp(-i gamma H_C) as exact RZ/RZZ rotations (H_C is diagonal)."""
    n = Q.shape[0]
    h, J, _ = qubo_to_ising(Q)
    for i in range(n):
        if abs(h[i]) > 1e-12:
            qc.rz(2.0 * gamma * h[i], i)
    for i in range(n):
        for j in range(i + 1, n):
            if abs(J[i, j]) > 1e-12:
                qc.rzz(2.0 * gamma * J[i, j], i, j)


def build_qaoa_circuit(
    Q: np.ndarray,
    p: int,
    mixer: str,
    k: Optional[int] = None,
    measure: bool = False,
) -> Tuple[QuantumCircuit, List[Parameter]]:
    """
    Build a depth-p QAOA circuit.

    mixer = 'x'  : transverse-field mixer + |+>^n init (penalty formulation).
    mixer = 'xy' : XY ring mixer + Dicke |D^n_k> init (constraint-preserving).
    """
    n = Q.shape[0]
    qc = QuantumCircuit(n)
    params: List[Parameter] = []

    if mixer == "xy":
        if k is None:
            raise ValueError("XY mixer requires k for Dicke-state initialisation.")
        qc.prepare_state(Statevector(dicke_statevector(n, k)), range(n))
    elif mixer == "x":
        qc.h(range(n))
    else:
        raise ValueError(f"Unknown mixer '{mixer}' (use 'x' or 'xy').")

    for layer in range(p):
        gamma = Parameter(f"g{layer}")
        beta = Parameter(f"b{layer}")
        params += [gamma, beta]
        _cost_layer(qc, Q, gamma)
        _mixer_layer(qc, mixer, beta)

    if measure:
        qc.measure_all()
    return qc, params


def build_body_circuit(
    Q: np.ndarray,
    p: int,
    mixer: str,
) -> Tuple[QuantumCircuit, List[Parameter]]:
    """
    The QAOA "body" (p cost+mixer layers) WITHOUT state preparation.

    The initial state is supplied separately as a statevector (see
    ``initial_statevector``). This avoids synthesising the Dicke state into
    gates — ``prepare_state`` costs O(2^n) gates (1.5k at n=8, 24.5k at n=12),
    which is the simulation bottleneck. Evolving the exact initial statevector
    through this poly-gate body is exact and scales to the statevector ceiling
    (~20 qubits). On hardware the Dicke state would instead be prepared with the
    O(kn) Bärtschi–Eidenbenz circuit (future work; see docs/limitations.md).
    """
    n = Q.shape[0]
    qc = QuantumCircuit(n)
    params: List[Parameter] = []
    for layer in range(p):
        gamma = Parameter(f"g{layer}")
        beta = Parameter(f"b{layer}")
        params += [gamma, beta]
        _cost_layer(qc, Q, gamma)
        _mixer_layer(qc, mixer, beta)
    return qc, params


def _mixer_layer(qc: QuantumCircuit, mixer: str, beta) -> None:
    """Append one mixer layer.

    X mixer  : RX(2β) on every qubit.
    XY mixer : per ring-edge exp(-iβ(X_iX_j + Y_iY_j)) = RXX(2β)·RYY(2β). Because
        X_iX_j and Y_iY_j commute on a pair, each edge gate is EXACT (no Trotter
        error within an edge) and conserves Hamming weight, so feasibility is
        preserved. These are native two-qubit gates — cheap for the statevector
        simulator and decomposable on hardware (unlike a densified
        PauliEvolutionGate, which blows up at larger n)."""
    n = qc.num_qubits
    if mixer == "x":
        for i in range(n):
            qc.rx(2.0 * beta, i)
    elif mixer == "xy":
        for i in range(n):
            j = (i + 1) % n
            qc.rxx(2.0 * beta, i, j)
            qc.ryy(2.0 * beta, i, j)
    else:
        raise ValueError(f"Unknown mixer '{mixer}'.")


def initial_statevector(n: int, k: int, mixer: str) -> Statevector:
    """Exact initial state: Dicke |D^n_k> for XY, uniform |+>^n for X."""
    if mixer == "xy":
        return Statevector(dicke_statevector(n, k))
    return Statevector(np.full(2 ** n, 1.0 / np.sqrt(2 ** n), dtype=complex))


# ============================================================
# Solver
# ============================================================

def solve_qaoa(
    benefits: np.ndarray,
    conflicts: np.ndarray,
    k: int,
    p: int = 1,
    mixer: str = "xy",
    penalty_strength: Optional[float] = None,
    optimizer: str = "COBYLA",
    maxiter: int = 200,
    n_restarts: int = 1,
    init: str = "ramp",
    shots: int = 4096,
    seed: Optional[int] = None,
    noise_model=None,
    measurement_mitigation: bool = False,
) -> Tuple[np.ndarray, float, Dict]:
    """
    Run QAOA and return the best FEASIBLE solution found, scored in real
    objective space (benefit - conflict).

    Parameters of interest
    -----------------------
    p           : circuit depth (number of QAOA layers).
    mixer       : 'xy' (constraint-preserving) or 'x' (penalty formulation).
    init        : 'ramp' (INTERP-style linear schedule, a good structured start)
                  or 'random'.
    n_restarts  : independent classical-optimiser restarts; best kept.
    noise_model : optional qiskit-aer NoiseModel (see noise.py). When set, the
                  expectation is estimated by sampling on the Aer simulator.

    Returns (solution, objective_value, info).
    """
    if not QISKIT_AVAILABLE:
        raise ImportError(f"Qiskit/scipy unavailable: {_IMPORT_ERROR}")

    start = time.time()
    n = len(benefits)
    rng = np.random.default_rng(seed)

    if mixer == "xy":
        # Constraint enforced by the ansatz: no penalty needed.
        Q, _ = build_qubo(benefits, conflicts, k, penalty_strength=0.0)
    else:
        if penalty_strength is None:
            from qubo_builder import suggested_penalty
            penalty_strength = suggested_penalty(benefits, conflicts)
        Q, _ = build_qubo(benefits, conflicts, k, penalty_strength=penalty_strength)

    H_C = cost_hamiltonian(Q)

    # ---- expectation evaluator ----
    if noise_model is None:
        # Ideal: evolve the EXACT initial statevector through the poly-gate body
        # (no exponential Dicke-prep synthesis). Exact and scalable to ~20 qubits.
        body, params = build_body_circuit(Q, p, mixer)
        psi0 = initial_statevector(n, k, mixer)

        def expectation(theta: np.ndarray) -> float:
            bound = body.assign_parameters(dict(zip(params, theta)))
            psi = psi0.evolve(bound)
            return float(np.real(psi.expectation_value(H_C)))
    else:
        # Noisy: needs a gate circuit incl. state prep; used at small n where the
        # prepare_state cost is acceptable and hardware realism is the point.
        from noise import noisy_expectation
        ansatz, params = build_qaoa_circuit(Q, p, mixer, k=k, measure=False)

        def expectation(theta: np.ndarray) -> float:
            bound = ansatz.assign_parameters(dict(zip(params, theta)))
            return noisy_expectation(bound, H_C, noise_model, shots=shots, seed=seed,
                                     mitigation=measurement_mitigation)

    # ---- classical optimisation (with restarts) ----
    def initial_point() -> np.ndarray:
        if init == "ramp":
            # INTERP-style: gammas ramp up, betas ramp down across layers.
            gammas = np.linspace(0.1, 0.6, p)
            betas = np.linspace(0.6, 0.1, p)
            x0 = np.empty(2 * p)
            x0[0::2] = gammas
            x0[1::2] = betas
            return x0 + rng.normal(0, 0.02, 2 * p)
        return rng.uniform(0, np.pi, 2 * p)

    best_theta, best_val, n_evals = None, np.inf, 0
    for _ in range(max(1, n_restarts)):
        counter = {"n": 0}

        def wrapped(theta):
            counter["n"] += 1
            return expectation(theta)

        res = minimize(wrapped, initial_point(), method=optimizer,
                       options={"maxiter": maxiter})
        n_evals += counter["n"]
        if res.fun < best_val:
            best_val = float(res.fun)
            best_theta = res.x

    # ---- sample final state, pick best feasible bitstring ----
    solution, obj, sampled = _best_feasible_sample(
        Q, params, best_theta, mixer, k, benefits, conflicts,
        shots=shots, seed=seed, noise_model=noise_model,
    )

    info = {
        "solver": f"qaoa_{mixer}",
        "mixer": mixer,
        "p": p,
        "optimizer": optimizer,
        "init": init,
        "n_restarts": n_restarts,
        "penalty_strength": penalty_strength,
        "num_qubits": n,
        "num_selected": int(solution.sum()),
        "cardinality_satisfied": int(solution.sum()) == k,
        "min_expectation": best_val,
        "optimal_angles": best_theta.tolist() if best_theta is not None else None,
        # --- cost accounting (reported honestly next to the ratio) ---
        # Angles are found by COBYLA (gradient-free local search) from an
        # INTERP-style structured start with n_restarts restarts — NOT grid
        # search over a tiny space. optimizer_evals counts cost-function
        # evaluations; each consumes `shots` measurements on hardware/noisy sims
        # (ideal runs use exact expectation, shots=0 effectively).
        "angle_finding": f"{optimizer} (INTERP-ramp init, {n_restarts} restart(s))",
        "optimizer_evals": n_evals,
        "shots_per_eval": shots if noise_model is not None else 0,
        "total_shots": (n_evals * shots) if noise_model is not None else 0,
        "feasible_sampled_fraction": sampled["feasible_fraction"],
        "noisy": noise_model is not None,
        "measurement_mitigation": measurement_mitigation,
        "runtime": time.time() - start,
        "objective_value": obj,
    }
    return solution, obj, info


def evaluate_fixed_angles(
    benefits: np.ndarray,
    conflicts: np.ndarray,
    k: int,
    theta,
    mixer: str = "xy",
    penalty_strength: Optional[float] = None,
    shots: int = 4096,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, float, Dict]:
    """
    Evaluate a FIXED angle vector ``theta`` on a (possibly new/larger) instance
    WITHOUT re-optimisation. This is the core of the transferability study: take
    angles learned on a donor instance and apply them as-is to a target.

    ``theta`` has length 2p (gamma_0, beta_0, gamma_1, beta_1, ...). The number
    of qubits is taken from the instance, so donor angles trained at n_donor are
    applied at any target n with the same depth p.
    """
    if not QISKIT_AVAILABLE:
        raise ImportError(f"Qiskit/scipy unavailable: {_IMPORT_ERROR}")
    theta = np.asarray(theta, dtype=float)
    p = len(theta) // 2
    if mixer == "xy":
        Q, _ = build_qubo(benefits, conflicts, k, penalty_strength=0.0)
    else:
        if penalty_strength is None:
            from qubo_builder import suggested_penalty
            penalty_strength = suggested_penalty(benefits, conflicts)
        Q, _ = build_qubo(benefits, conflicts, k, penalty_strength=penalty_strength)
    sol, obj, sampled = _best_feasible_sample(
        Q, None, theta, mixer, k, benefits, conflicts,
        shots=shots, seed=seed, noise_model=None,
    )
    # EXPECTED objective over the output distribution = -<H_C> (since the
    # objective-only QUBO has x^T Q x = -objective). This is the discriminating
    # QAOA quality metric — unlike best-feasible-sample it does not saturate at
    # the optimum for random angles, so it is what the transfer study uses.
    n = len(benefits)
    body, bparams = build_body_circuit(Q, p, mixer)
    psi = initial_statevector(n, k, mixer).evolve(
        body.assign_parameters(dict(zip(bparams, theta))))
    H_C = cost_hamiltonian(Q)
    expected_objective = float(-np.real(psi.expectation_value(H_C)))
    return sol, obj, {
        "cardinality_satisfied": int(sol.sum()) == k,
        "feasible_sampled_fraction": sampled["feasible_fraction"],
        "expected_objective": expected_objective,
        "best_feasible_objective": obj,
        "p": p, "mixer": mixer, "transferred": True,
    }


def _best_feasible_sample(Q, params, theta, mixer, k, benefits, conflicts,
                          shots, seed, noise_model):
    """Return the best feasible bitstring by REAL objective from the optimised
    circuit, plus the feasible probability mass. Falls back to the best sampled
    string if none is feasible (only possible for the X mixer)."""
    n = Q.shape[0]
    p = len(theta) // 2

    if noise_model is None:
        # Ideal: exact probabilities from statevector evolution (no shot noise,
        # no exponential Dicke-prep synthesis).
        body, bparams = build_body_circuit(Q, p, mixer)
        psi0 = initial_statevector(n, k, mixer)
        psi = psi0.evolve(body.assign_parameters(dict(zip(bparams, theta))))
        # probabilities_dict keys are big-endian bitstrings over the n qubits.
        counts = psi.probabilities_dict()  # values are probabilities (sum to 1)
    else:
        circ, cparams = build_qaoa_circuit(Q, p, mixer, k=k, measure=True)
        bound = circ.assign_parameters(dict(zip(cparams, theta)))
        from qiskit_aer import AerSimulator
        from qiskit import transpile
        sim = AerSimulator(noise_model=noise_model)
        tqc = transpile(bound, sim, seed_transpiler=seed)
        raw = sim.run(tqc, shots=shots, seed_simulator=seed).result().get_counts()
        total = sum(raw.values())
        counts = {b: c / total for b, c in raw.items()}  # normalise to probs

    best_obj, best_sol = -np.inf, None
    feasible_mass, total_mass = 0.0, 0.0
    fallback_obj, fallback_sol = -np.inf, None
    for bitstr, prob in counts.items():
        total_mass += prob
        bits = bitstr.replace(" ", "")[::-1]  # qubit i at index i
        sol = np.array([int(bits[i]) for i in range(n)], dtype=int)
        obj = calculate_objective_value(sol, benefits, conflicts, maximize=True)
        if obj > fallback_obj:
            fallback_obj, fallback_sol = obj, sol
        if int(sol.sum()) == k:
            feasible_mass += prob
            if obj > best_obj:
                best_obj, best_sol = obj, sol

    if best_sol is None:
        best_sol, best_obj = fallback_sol, fallback_obj

    return best_sol, float(best_obj), {
        "feasible_fraction": feasible_mass / total_mass if total_mass else 0.0
    }
