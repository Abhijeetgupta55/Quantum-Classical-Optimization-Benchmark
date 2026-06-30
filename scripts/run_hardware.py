"""
Real-Hardware Capstone (#4)
===========================

Runs one small instance on a real IBM Quantum backend and checks whether the
Aer noise-model's prediction (feasibility collapse / approximation-ratio
degradation) actually matches the device. Closing this loop is the
"engineering against real systems" signal.

It does three things for the SAME optimised circuit:
  1. ideal statevector        -> reference approximation ratio
  2. Aer device-noise model   -> the *prediction*
  3. real IBM backend         -> the *measurement*
and prints them side by side.

Design choice: uses the PENALTY (X) mixer by default — it is shallow and
hardware-friendly (H + RZ/RZZ + RX), avoiding the deep Dicke-state preparation
the XY mixer needs (the O(kn) Bärtschi–Eidenbenz circuit is the future-work path
for an XY run on hardware).

Requirements
------------
    pip install qiskit-ibm-runtime
    export QISKIT_IBM_TOKEN=...        # or QiskitRuntimeService.save_account(...)

This script does NOT run without a valid IBM token; without one it prints setup
instructions and exits cleanly.

Usage:
    python scripts/run_hardware.py --n 5 --k 2 --backend least_busy --shots 4096
"""

import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
from data_generator import generate_problem_instance
from exact_solver import feasible_value_range
from qubo_builder import build_qubo, suggested_penalty
from qaoa import solve_qaoa, build_qaoa_circuit
from noise import device_noise_model
from metrics import calculate_objective_value


def _analyse_counts(counts, n, k, benefits, conflicts, worst, best):
    total = sum(counts.values())
    feas_mass, best_obj, best_sol = 0, -np.inf, None
    for bitstr, cnt in counts.items():
        bits = bitstr.replace(" ", "")[::-1]
        sol = np.array([int(bits[i]) for i in range(n)], dtype=int)
        obj = calculate_objective_value(sol, benefits, conflicts)
        if int(sol.sum()) == k:
            feas_mass += cnt
            if obj > best_obj:
                best_obj, best_sol = obj, sol
    ratio = None if best_sol is None else (
        1.0 if best - worst < 1e-12 else (best_obj - worst) / (best - worst))
    return {"feasible_fraction": feas_mass / total if total else 0.0,
            "best_feasible_ratio": ratio}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--density", type=float, default=0.5)
    ap.add_argument("--mixer", default="x", choices=["x", "xy"])
    ap.add_argument("--p", type=int, default=1)
    ap.add_argument("--shots", type=int, default=4096)
    ap.add_argument("--backend", default="least_busy")
    args = ap.parse_args()

    b, c = generate_problem_instance(n=args.n, k=args.k, conflict_density=args.density,
                                     noise_level=0.0, seed=7)
    worst, best = feasible_value_range(b, c, args.k)

    # 1+2. Optimise angles on the ideal sim; also get the noise-model prediction.
    print("Optimising angles on ideal simulator...")
    sol, obj_ideal, info = solve_qaoa(b, c, args.k, p=args.p, mixer=args.mixer,
                                      maxiter=150, seed=7)
    theta = np.array(info["optimal_angles"])
    r_ideal = 1.0 if best - worst < 1e-12 else (obj_ideal - worst) / (best - worst)
    print(f"  ideal: ratio={r_ideal:.3f} feasible_fraction={info['feasible_sampled_fraction']:.3f}")

    nm = device_noise_model()
    _, obj_noisy, info_n = solve_qaoa(b, c, args.k, p=args.p, mixer=args.mixer,
                                      maxiter=150, seed=7, noise_model=nm,
                                      shots=args.shots, measurement_mitigation=True)
    r_noisy = 1.0 if best - worst < 1e-12 else (obj_noisy - worst) / (best - worst)
    print(f"  Aer noise-model PREDICTION: ratio={r_noisy:.3f} "
          f"feasible_fraction={info_n['feasible_sampled_fraction']:.3f}")

    # 3. Real hardware.
    penalty = suggested_penalty(b, c) if args.mixer == "x" else 0.0
    Q, _ = build_qubo(b, c, args.k, penalty_strength=penalty)
    circ, params = build_qaoa_circuit(Q, args.p, args.mixer, k=args.k, measure=True)
    bound = circ.assign_parameters(dict(zip(params, theta)))

    try:
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
        from qiskit import transpile
    except ImportError:
        print("\n[hardware] qiskit-ibm-runtime not installed.")
        print("  pip install qiskit-ibm-runtime")
        print("  Then set QISKIT_IBM_TOKEN or QiskitRuntimeService.save_account(token=...).")
        return

    try:
        service = QiskitRuntimeService()  # uses saved account / QISKIT_IBM_TOKEN
        backend = (service.least_busy(operational=True, simulator=False)
                   if args.backend == "least_busy" else service.backend(args.backend))
        print(f"\n[hardware] backend = {backend.name}")
        tqc = transpile(bound, backend, optimization_level=3)
        sampler = SamplerV2(mode=backend)
        result = sampler.run([tqc], shots=args.shots).result()
        counts = result[0].data.meas.get_counts()
        hw = _analyse_counts(counts, args.n, args.k, b, c, worst, best)
        print(f"  hardware MEASUREMENT: ratio={hw['best_feasible_ratio']} "
              f"feasible_fraction={hw['feasible_fraction']:.3f}")

        summary = {
            "backend": backend.name, "n": args.n, "k": args.k, "mixer": args.mixer,
            "ideal": {"ratio": r_ideal, "feasible_fraction": info["feasible_sampled_fraction"]},
            "noise_model_prediction": {"ratio": r_noisy,
                                       "feasible_fraction": info_n["feasible_sampled_fraction"]},
            "hardware": hw,
        }
        out = Path(__file__).parent.parent / "results" / "hardware"
        out.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        (out / f"hardware_{ts}.json").write_text(json.dumps(summary, indent=2))
        print(f"\nSaved: results/hardware/hardware_{ts}.json")
        print("Compare noise-model PREDICTION vs hardware MEASUREMENT above — the"
              " closer they are, the more the local noise study is trustworthy.")
    except Exception as e:
        print(f"\n[hardware] could not run on a real backend: {e}")
        print("Check your IBM Quantum account/token and backend availability.")


if __name__ == "__main__":
    main()
