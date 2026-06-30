"""
QAOA Angle Transferability (#3 — the open, positive research question)
======================================================================

Do optimal QAOA angles found on small/easy "donor" instances transfer to
larger/unseen "target" instances, so the expensive classical angle optimisation
need not be repeated at scale? This is an active, respected QAOA research theme
(angle concentration / INTERP / FOURIER — Zhou et al. 2020; Galda et al. 2021;
Brandão et al. 2018) and — crucially — it is a meaningful POSITIVE finding
regardless of quantum advantage, answerable entirely in simulation.

Method
------
1. Optimise angles on ``n_donors`` small donor instances; aggregate (median) to
   a single transfer angle vector θ* (angle concentration: instances of the same
   family share near-optimal angles).
2. For each target size, on fresh unseen instances, compare three approximation
   ratios against exact ground truth:
     - **transferred** : θ* applied as-is (no re-optimisation)  [the test]
     - **reoptimised** : angles optimised on the target          [the ceiling]
     - **random**      : random angles                          [the floor]
3. Transfer "holds" when (transferred − random) / (reoptimised − random) ≈ 1.

A clean result — "angles transfer across sizes up to n=X with <ε ratio loss" —
stands on its own.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from data_generator import generate_problem_instance, generate_hard_instance
from exact_solver import feasible_value_range
from qaoa import solve_qaoa, evaluate_fixed_angles
from metrics import calculate_objective_value, bootstrap_ci


def _normalize(b, c):
    """
    Rescale (benefits, conflicts) to a canonical coupling magnitude.

    Optimal QAOA cost angles scale inversely with the Hamiltonian norm, so angle
    transfer across instances REQUIRES a common scale (Akshay et al.; Galda et
    al.). We divide by the RMS of the non-zero cost coefficients. Because this is
    a uniform positive rescaling of the objective, the optimum, the worst, and
    therefore the normalised approximation ratio are all unchanged — only the
    angle scale becomes instance-invariant, giving transfer a fair chance.
    """
    coeffs = list(np.abs(b))
    iu = np.triu_indices_from(c, k=1)
    nz = c[iu][np.abs(c[iu]) > 0]
    coeffs += list(np.abs(nz))
    s = float(np.sqrt(np.mean(np.square(coeffs)))) if coeffs else 1.0
    s = s if s > 1e-9 else 1.0
    return b / s, c / s


def _instance(n, k, density, noise, kind, frustration, seed, normalize=True):
    if kind == "hard":
        b, c = generate_hard_instance(n=n, k=k, conflict_density=density,
                                      frustration=frustration, seed=seed)
    else:
        b, c = generate_problem_instance(n=n, k=k, conflict_density=density,
                                         noise_level=noise, seed=seed)
    return _normalize(b, c) if normalize else (b, c)


def _ratio(obj, worst, best):
    return 1.0 if (best - worst) < 1e-12 else (obj - worst) / (best - worst)


def learn_transfer_angles(
    n_donor: int,
    k: int,
    density: float,
    noise: float = 0.0,
    p: int = 1,
    mixer: str = "xy",
    n_donors: int = 8,
    maxiter: int = 150,
    base_seed: int = 6000,
    kind: str = "standard",
    frustration: float = 0.6,
) -> Dict:
    """Optimise angles on donor instances and aggregate to one transfer vector."""
    thetas = []
    for i in range(n_donors):
        b, c = _instance(n_donor, k, density, noise, kind, frustration, base_seed + i)
        _, _, info = solve_qaoa(b, c, k, p=p, mixer=mixer, maxiter=maxiter,
                                seed=base_seed + i)
        if info["optimal_angles"] is not None:
            thetas.append(info["optimal_angles"])
    thetas = np.array(thetas)
    return {
        "theta_median": np.median(thetas, axis=0).tolist(),
        "theta_mean": np.mean(thetas, axis=0).tolist(),
        "theta_std": np.std(thetas, axis=0).tolist(),
        "n_donors": len(thetas), "n_donor": n_donor, "p": p, "mixer": mixer,
        # angle-concentration signal: low std => angles agree across instances
        "angle_concentration_std": float(np.mean(np.std(thetas, axis=0))),
    }


def transfer_curve(
    theta_star: List[float],
    sizes: List[int],
    k_fraction: float,
    density: float,
    noise: float = 0.0,
    p: int = 1,
    mixer: str = "xy",
    n_targets: int = 10,
    maxiter: int = 150,
    base_seed: int = 7000,
    kind: str = "standard",
    frustration: float = 0.6,
) -> List[Dict]:
    """For each target size, compare transferred vs re-optimised vs random."""
    rng = np.random.default_rng(0)
    rows = []
    for n in sizes:
        k = max(2, int(round(n * k_fraction)))
        transferred, reopt, randr = [], [], []
        for i in range(n_targets):
            b, c = _instance(n, k, density, noise, kind, frustration, base_seed + i)
            worst, best = feasible_value_range(b, c, k)

            # PRIMARY metric: EXPECTED approximation ratio (mean objective over
            # the output distribution), which discriminates angle quality —
            # unlike best-feasible-sample, which saturates at 1.0 at small n.

            # transferred (no re-optimisation)
            _, _, it = evaluate_fixed_angles(b, c, k, theta_star, mixer=mixer, seed=i)
            transferred.append(_ratio(it["expected_objective"], worst, best))

            # re-optimised on the target (ceiling): expected obj = -min_expectation
            _, _, ir = solve_qaoa(b, c, k, p=p, mixer=mixer, maxiter=maxiter, seed=i)
            reopt.append(_ratio(-ir["min_expectation"], worst, best))

            # random angles (floor)
            theta_rand = rng.uniform(0, np.pi, len(theta_star))
            _, _, iz = evaluate_fixed_angles(b, c, k, theta_rand, mixer=mixer, seed=i)
            randr.append(_ratio(iz["expected_objective"], worst, best))

        t_ci = bootstrap_ci(transferred, seed=0)
        r_mean = float(np.mean(reopt))
        z_mean = float(np.mean(randr))
        # transfer efficiency in [0,1]: how much of the re-opt gain over random
        # is captured by the fixed donor angles.
        denom = r_mean - z_mean
        efficiency = 1.0 if abs(denom) < 1e-9 else (t_ci["point"] - z_mean) / denom
        rows.append({
            "n": n, "k": k,
            "transferred_ratio": t_ci["point"],
            "transferred_ci_lo": t_ci["lo"], "transferred_ci_hi": t_ci["hi"],
            "reoptimised_ratio": r_mean,
            "random_ratio": z_mean,
            "transfer_gap": r_mean - t_ci["point"],
            "transfer_efficiency": float(efficiency),
        })
    return rows
