# References & Positioning

This project studies a **named, NP-hard problem** with a long classical
literature, benchmarks QAOA against **strong** classical baselines with exact
ground truth, and asks a **falsifiable** question. This file records the
problem's place in the literature and the prior work the methodology builds on.

## The problem: cardinality-constrained 0–1 quadratic optimisation

What this repo calls "subset selection with conflicts" is the
**cardinality-constrained 0–1 quadratic optimisation problem** — select EXACTLY
k items to maximise a quadratic objective:

> maximise  Σ_i b_i x_i − Σ_{i<j} c_ij x_i x_j   subject to  Σ_i x_i = k,  x ∈ {0,1}^n.

**Important — it is NOT a knapsack.** A knapsack has a *capacity* constraint
(Σ_i w_i x_i ≤ W) with item weights w_i. This problem has **no weights and no
capacity** — its sole constraint is the **equality cardinality** Σx = k. Earlier
drafts mislabelled it "quadratic knapsack"; that was wrong and has been
corrected. The correct relatives are:

- **Heaviest/densest-k-subgraph** — pick k vertices maximising (signed) edge +
  node weights. Ours is exactly this with node benefits and negative-weight
  ("conflict") edges. NP-hard (Feige, Kortsarz, Peleg 2001, *The dense k-subgraph
  problem*, Algorithmica 29, 410–421).
- **Maximum-diversity / max-dispersion problem** (Kuo, Glover, Dhir 1993) —
  choose k elements optimising pairwise interactions.
- **Quadratic Unconstrained Binary Optimisation (QUBO/UBQP)** — our penalty
  formulation reduces to this by folding Σx=k into a penalty.
- **k-item Quadratic Knapsack (k-QKP)** (Létocart, Plateau, Nagih 2014,
  *An efficient hybrid heuristic for the k-item QKP*) — adds a cardinality
  constraint *on top of* a capacity constraint; our problem is the
  **capacity-free** special case (cardinality only).

For background on the quadratic-knapsack lineage these problems descend from:
Gallo–Hammer–Simeone (1980), *Quadratic knapsack problems*, Math. Prog. Studies
12; Pisinger (2007) survey, Discrete Appl. Math. 155(5); Caprara–Pisinger–Toth
(1999), INFORMS J. Computing 11(2) (exact branch-and-bound — the ancestor of our
CP-SAT baseline).

**Consequence for the quantum method:** because the only constraint is
Hamming-weight = k, the XY/ring mixer on a Dicke state preserves feasibility *by
construction*. This guarantee is specific to cardinality; a capacity constraint
would **not** be preserved by a Hamming-weight mixer and would need a different
construction or a penalty.

## QAOA and constraint-preserving mixers

- Farhi, Goldstone, Gutmann (2014), *A Quantum Approximate Optimization
  Algorithm*, arXiv:1411.4028. — The original QAOA.
- Hadfield, Wang, O'Gorman, Rieffel, Venturelli, Biswas (2019), *From the
  Quantum Approximate Optimization Algorithm to a Quantum Alternating Operator
  Ansatz*, Algorithms 12(2), 34. — **XY / ring mixers that preserve a
  Hamming-weight subspace**, enforcing cardinality by construction. This is the
  basis of our `qaoa_xy` solver.
- Wang, Rubin, Dominy, Rieffel (2020), *XY mixers: Analytical and numerical
  results for the QAOA*, Phys. Rev. A 101, 012320. — Properties of XY mixers.
- Bärtschi, Eidenbenz (2019), *Deterministic Preparation of Dicke States*,
  FCT 2019, arXiv:1904.07358. — O(kn) circuit for the Dicke initial state
  |D^n_k> used by the XY-mixer ansatz (we prepare it exactly in simulation).
- Zhou, Wang, Choi, Pichler, Lukin (2020), *QAOA: Performance, Mechanism, and
  Implementation on Near-Term Devices*, Phys. Rev. X 10, 021067. — INTERP/
  FOURIER structured parameter initialisation (our `init="ramp"`).

## QAOA-vs-classical benchmarking (how our angle differs)

There is a large literature benchmarking QAOA head-to-head against classical
solvers; representative entries:

- Guerreschi, Matsuura (2019), *QAOA for Max-Cut requires hundreds of qubits for
  quantum speed-up*, Scientific Reports 9, 6903.
- Harrigan et al. (Google AI Quantum, 2021), *Quantum approximate optimization
  of non-planar graph problems on a planar superconducting processor*, Nature
  Physics 17, 332–336.

**Our distinct angle:** we are **not** running yet another head-to-head looking
for advantage. We build a **decision predictor** — can *cheap small-n
diagnostics* forecast QAOA's relative performance at larger n? — and we
**validate that predictor** on held-out instances. The head-to-head benchmark is
a means (it generates the ground-truth labels), not the contribution.

## Noise, mitigation, and barren plateaus

- Georgopoulos, Emary, Zuliani (2021) and Qiskit Aer docs — device noise-model
  simulation from real backend calibration (`NoiseModel.from_backend`).
- Nation, Kang, Sundaresan, Gambetta (2021), *Scalable mitigation of measurement
  errors on quantum computers*, PRX Quantum 2, 040326. — measurement-error
  mitigation (our symmetric-readout correction is a lightweight variant).
- Temme, Bravyi, Gambetta (2017), *Error mitigation for short-depth circuits*,
  Phys. Rev. Lett. 119, 180509. — zero-noise extrapolation (future work).
- McClean, Boixo, Smelyanskiy, Babbush, Neven (2018), *Barren plateaus in
  quantum neural network training landscapes*, Nature Communications 9, 4812. —
  the cost-concentration / gradient-vanishing failure mode we acknowledge as n
  grows.
