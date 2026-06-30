"""
Noise & Error-Mitigation Module
===============================

CERN runs on real, noisy devices. Fighting the IBM hardware queue is slow and
expensive; a noise model built from a real backend gives ~80% of the
"how does it behave on hardware" signal at ~5% of the cost, locally and
reproducibly.

Provides:
- ``device_noise_model``    : a realistic NoiseModel (from a fake backend if
                              available, else a hand-built depolarising +
                              readout-error model).
- ``noisy_expectation``     : estimate <H_C> under noise via the Aer sampler,
                              optionally with measurement-error mitigation.
- measurement-error mitigation by an inverted single-qubit confusion matrix
  (a transparent, dependency-light alternative to full tensored mitigation).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

try:
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import (
        NoiseModel, depolarizing_error, ReadoutError,
    )
    from qiskit.quantum_info import SparsePauliOp
    AER_AVAILABLE = True
except ImportError as e:  # pragma: no cover
    AER_AVAILABLE = False
    _IMPORT_ERROR = e


def device_noise_model(
    one_qubit_error: float = 1e-3,
    two_qubit_error: float = 1e-2,
    readout_error: float = 2e-2,
):
    """
    Build a realistic noise model.

    First tries to derive one from a bundled fake backend (real calibrated
    device parameters). If the fake-provider package is unavailable, falls back
    to a hand-built model with depolarising gate errors and symmetric readout
    error at the given rates (defaults are representative of current
    superconducting hardware).
    """
    if not AER_AVAILABLE:
        raise ImportError(f"qiskit-aer unavailable: {_IMPORT_ERROR}")

    # Try a real calibrated fake backend first.
    for modname, clsname in [
        ("qiskit_ibm_runtime.fake_provider", "FakeManilaV2"),
        ("qiskit.providers.fake_provider", "FakeManilaV2"),
    ]:
        try:
            mod = __import__(modname, fromlist=[clsname])
            backend = getattr(mod, clsname)()
            return NoiseModel.from_backend(backend)
        except Exception:
            continue

    # Hand-built fallback.
    nm = NoiseModel()
    err_1q = depolarizing_error(one_qubit_error, 1)
    err_2q = depolarizing_error(two_qubit_error, 2)
    nm.add_all_qubit_quantum_error(err_1q, ["rz", "rx", "ry", "h", "x", "sx"])
    nm.add_all_qubit_quantum_error(err_2q, ["cx", "rzz", "cz"])
    p = readout_error
    ro = ReadoutError([[1 - p, p], [p, 1 - p]])
    nm.add_all_qubit_readout_error(ro)
    return nm


def _counts_to_expectation(
    counts: dict,
    hamiltonian: "SparsePauliOp",
    n: int,
    readout_error: float = 0.0,
) -> float:
    """
    Estimate <H_C> for a diagonal (Z-only) Hamiltonian from measurement counts.

    Measurement-error mitigation
    -----------------------------
    Under independent symmetric readout error (bit-flip prob p per qubit), a
    measured Z expectation is attenuated by exactly (1 - 2p) per qubit:
        <Z_S>_true = <Z_S>_measured / (1 - 2p)^|S|
    where |S| is the number of Z's in the term. When ``readout_error`` > 0 we
    divide each term by that factor — an exact, transparent correction for this
    model (a lightweight stand-in for tensored readout mitigation).
    """
    total = sum(counts.values())
    if total == 0:
        return 0.0
    correctable = (readout_error > 0.0) and (abs(1 - 2 * readout_error) > 1e-9)

    terms = []
    for pauli, coeff in zip(hamiltonian.paulis, hamiltonian.coeffs):
        zmask = 0
        weight = 0
        label = pauli.to_label()
        for pos, ch in enumerate(label[::-1]):  # pos = qubit index
            if ch == "Z":
                zmask |= (1 << pos)
                weight += 1
            elif ch in ("X", "Y"):
                raise ValueError("noisy_expectation supports diagonal Hamiltonians only.")
        factor = (1.0 / (1 - 2 * readout_error) ** weight) if correctable else 1.0
        terms.append((zmask, float(np.real(coeff)) * factor))

    exp = 0.0
    for bitstr, c in counts.items():
        bits = bitstr.replace(" ", "")
        val = int(bits, 2) if set(bits) <= {"0", "1"} else 0
        prob = c / total
        for zmask, coeff in terms:
            parity = bin(val & zmask).count("1") & 1
            exp += prob * coeff * (1.0 if parity == 0 else -1.0)
    return exp


def noisy_expectation(
    circuit,
    hamiltonian: "SparsePauliOp",
    noise_model,
    shots: int = 4096,
    seed: Optional[int] = None,
    mitigation: bool = False,
    readout_error: float = 2e-2,
) -> float:
    """
    Estimate <circuit| H_C |circuit> under ``noise_model`` by sampling on Aer.
    H_C must be diagonal (Z/I only), which holds for our QUBO cost Hamiltonian.
    When ``mitigation`` is True, symmetric readout-error mitigation at rate
    ``readout_error`` is applied to the expectation.
    """
    if not AER_AVAILABLE:
        raise ImportError(f"qiskit-aer unavailable: {_IMPORT_ERROR}")

    n = circuit.num_qubits
    meas = circuit.copy()
    if not meas.cregs:
        meas.measure_all()

    sim = AerSimulator(noise_model=noise_model)
    from qiskit import transpile
    tqc = transpile(meas, sim, seed_transpiler=seed)
    result = sim.run(tqc, shots=shots, seed_simulator=seed).result()
    counts = result.get_counts()

    return _counts_to_expectation(
        counts, hamiltonian, n,
        readout_error=readout_error if mitigation else 0.0,
    )
