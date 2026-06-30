# Methodology

## Problem

Cardinality-constrained **0–1 quadratic optimisation** (NP-hard); the
heaviest-k-subgraph / maximum-diversity family — **not** a capacity knapsack:

    maximise  f(x) = Σ_i b_i x_i − Σ_{i<j} c_ij x_i x_j   s.t.  Σ_i x_i = k,  x ∈ {0,1}^n.

The sole constraint is the equality cardinality Σx = k (no item weights, no
capacity). See [problem_definition.md](problem_definition.md) and
[references.md](references.md) for the literature.

## Research question (falsifiable)

> Do cheap small-n diagnostics (n ≤ 10) predict QAOA's **relative** performance
> against strong classical baselines at larger n for this problem family?

This is testable and can be proven wrong. It is validated in
[run_predictor_validation.py](../scripts/run_predictor_validation.py) and
implemented in [predictor.py](../src/predictor.py).

## Experimental design

- **Independent instances, not anecdotes.** Each cell (n, k, density, noise) is
  evaluated on ≥30 independently seeded instances. We separate
  **between-instance** variance (the problem) from **seed-to-seed** variance
  (QAOA randomness) via [`variance_decomposition`](../src/metrics.py).
- **Pre-committed primary metric.** The **normalised approximation ratio**
  r = (f(x) − C_min) / (C_max − C_min) ∈ [0,1], where C_max/C_min are the exact
  best/worst feasible objectives. Chosen before running to avoid metric-shopping.
- **Uncertainty quantified.** Every mean ratio is reported with a non-parametric
  **bootstrap 95% CI**; head-to-head comparisons report **Cohen's d** effect size.

## Ground truth

- `brute_force_optimum` enumerates all C(n,k) feasible subsets — exact and
  assumption-free for n ≲ 24.
- `cpsat_optimum` (OR-Tools CP-SAT) provides exact / proven-gap optima past the
  brute-force limit; the quadratic term is linearised with AND variables.

This converts "QAOA tied greedy" into a real claim: "QAOA reaches r=0.998 of the
optimum; CP-SAT and tuned SA reach 1.000; greedy 0.93."

## Classical baselines (strong, documented, fairly tuned)

- **Greedy** (cost-aware) — a weak reference, included precisely to show how
  misleading it is as the *only* baseline.
- **Simulated annealing** — auto-calibrated initial temperature (avg uphill move
  accepted with p≈0.8), slow geometric cooling, **multiple random restarts**,
  swap neighbourhood that preserves Σx=k. Protocol is documented so a negative
  result is trustworthy, not under-tuned.
- **CP-SAT** — exact integer solver; the bar a competent engineer would deploy.

## Quantum approach (two formulations, compared head-to-head)

- **Penalty QAOA (`qaoa_x`)** — transverse-field X mixer, |+⟩^n init, cardinality
  as a soft penalty P(Σx−k)². P is set by `suggested_penalty()` and validated
  with a **penalty sweep**, not a magic number.
- **XY-mixer QAOA (`qaoa_xy`)** — ring XY mixer + Dicke |D^n_k⟩ init
  (Hadfield et al.). Conserves Hamming weight, so the search **never leaves the
  feasible subspace**; cardinality is enforced by construction.
- **Depth scaling**: approximation ratio vs p = 1…P.
- **Structured init**: INTERP-style ramp schedule; multi-restart classical
  optimisation (COBYLA).

## Noise & hardware realism

- Aer **device noise model** (from a real backend calibration where available,
  else a depolarising + readout-error model).
- **Measurement-error mitigation** (exact symmetric-readout correction on the
  diagonal cost Hamiltonian).
- Noise study reports approximation-ratio degradation: ideal → noisy →
  noisy+mitigation.

## Reproducibility

All randomness is seeded (instance seeds and QAOA seeds are distinct and
recorded). Results are written to `results/` as JSON + CSV with the full config.
