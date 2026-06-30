# Quantum Feasibility Framework

**Characterising the classical-simulability vs quantum-necessity crossover for the cardinality-constrained 0–1 quadratic optimisation problem (heaviest-k-subgraph family): *where* does the regime that could need quantum begin, and *what does it cost to reach* — measured with exact ground truth, strong classical baselines, honest statistics, and constraint-preserving quantum circuits.**

---

## The contribution (and the honest finding)

This is **not** "can QAOA win" (it can't, here — and that question is boring).
The contribution is a **characterisation of the gap**:

> For this NP-hard family, *where* is the crossover between "a competently-tuned
> classical solver suffices" and "you might actually need quantum," and *how far*
> does that regime sit beyond what is reachable today?

The answer, quantified end-to-end with exact ground truth:

- **Classical suffices across the entire simulable range.** Tuned simulated
  annealing and CP-SAT hit the exact optimum with **zero measured headroom up to
  n≈24**; CP-SAT runs in **28 ms → 1.35 s**. Greedy alone is a *trap* (r≈0.6–0.9),
  which is why "QAOA tied greedy" was meaningless.
- **The interesting regime is provably out of reach.** Real classical headroom
  only emerges past n≈24 — beyond the QAOA statevector ceiling (~n=20). The cost
  of reaching it is concrete: the exact Dicke-state preparation alone needs
  **~24,500 gates at n=12** (hence the O(kn) Bärtschi–Eidenbenz circuit + MPS are
  prerequisites, not afterthoughts).
- **A falsifiable feasibility predictor** turns this into a decision tool
  (go/no-go from cheap small-n diagnostics), validated by held-out family
  extrapolation — and honest enough to flag when its own test is degenerate
  ([predictor.py](src/predictor.py)).
- **Angle transferability** (an open QAOA question, answered in simulation):
  do donor angles transfer to larger unseen instances? ([transfer.py](src/transfer.py)).

Every component reports exact approximation ratios, bootstrap CIs, effect sizes,
and cost (shots / circuit evaluations) — so the negative result is *trustworthy*,
not under-tuned.

---

## The problem (named, NP-hard, cited)

This is the **cardinality-constrained 0–1 quadratic optimisation problem** — not a
toy:

```
maximise   f(x) = Σ_i b_i x_i  −  Σ_{i<j} c_ij x_i x_j
subject to Σ_i x_i = k,   x ∈ {0,1}^n
```

The **only** constraint is the equality cardinality Σx = k — there are no item
weights and **no capacity**, so this is **not** a (capacity) quadratic knapsack.
It is precisely the **heaviest-k-subgraph** problem (node benefits, negative
conflict edges), in the maximum-diversity / densest-k-subgraph family — NP-hard
(Feige–Kortsarz–Peleg 2001; Kuo–Glover–Dhir 1993). The single-constraint
structure is exactly what lets the XY mixer preserve feasibility by
construction; a capacity constraint would not. See
[docs/references.md](docs/references.md) and
[docs/problem_definition.md](docs/problem_definition.md).

---

## What makes this research-grade (and what changed)

| Dimension | Before | Now |
|---|---|---|
| Problem | unnamed "subset selection" | **named** (cardinality-constrained quadratic opt / heaviest-k-subgraph), cited complexity |
| Claim | asserted ("small-n predicts feasibility") | **falsifiable, validated predictor** |
| Ground truth | none ("QAOA tied greedy") | **brute-force + CP-SAT optimum** → true approximation ratios |
| Baselines | greedy + light SA | **CP-SAT (exact)**, multi-restart auto-tuned SA, greedy |
| Statistics | 1 instance, 1 seed | **≥30 instances/cell, bootstrap 95% CIs, Cohen's d, instance-vs-seed variance split** |
| Quantum | p=1, penalty QUBO, magic-number P | **XY-mixer on Dicke states** (cardinality by construction) **+** depth scaling **+** penalty sweep |
| Hardware realism | none | **Aer device-noise model + measurement-error mitigation** |

---

## Headline results

**Statistical benchmark, n=8, k=3, 25 independent instances/cell, 3 QAOA seeds, p=1**
(normalised approximation ratio r = (f − C_min)/(C_max − C_min), exact ground truth):

| Method | density 0.3 | density 0.6 | Feasible | Notes |
|---|---|---|---|---|
| Greedy | 0.945 `[0.911, 0.976]` | 0.929 `[0.900, 0.957]` | 100% | **not optimal** — a weak baseline |
| Simulated annealing (tuned) | **1.000** | **1.000** | 100% | hits the true optimum |
| CP-SAT (exact) | **1.000** | **1.000** | 100% | proven optimal |
| QAOA – XY mixer | 1.000 `[1.000,1.000]` | 0.998 `[0.995,1.000]` | **100% by construction** | reaches optimum, never beats strong classical |
| QAOA – penalty (X) | 1.000 | 0.992 `[0.986,0.997]` | 100%¹ | only ~20% of *samples* feasible (see penalty sweep) |

`QAOA beats strong classical baseline: 0% of instances (Cohen's d = −0.28 at density 0.6).`

¹ The *returned* solution is feasible because we post-select the best feasible
sample; the underlying *sampled* feasibility is only ~20% for the penalty mixer
vs ~100% for XY.

**The honest verdict:** properly-tuned classical methods (SA, CP-SAT) solve this
this family to optimality at small scale; QAOA-XY matches them but never beats
them. The old "QAOA tied greedy" was an artifact of a *weak* baseline — greedy
itself only reaches ~0.93 of optimum. This is exactly the kind of negative
result the framework is built to deliver trustworthily.

**Depth scaling (n=8, density 0.6):** XY-mixer reaches r=1.000 at every p=1..3;
the penalty mixer is non-monotonic — 0.990 (p1) → 0.995 (p2) → 0.974 (p3, with a
wider CI), the expected harder-to-train-deeper behaviour. The constraint-
preserving mixer dominates the penalty formulation at every depth.

**Penalty sensitivity (X mixer):** sampled feasibility stays ~20% regardless of P,
and *over*-penalising degrades solution quality (r: 1.000 at P≤4 → 0.985 at P=16).
This is the magic-number critique made concrete and motivates the XY mixer.

**Noise + mitigation (Aer device model, XY mixer):** sampled feasibility falls
from 100% (ideal) to ~62% (noisy) because gate noise breaks Hamming-weight
conservation; measurement-error mitigation does not recover it (~62%) — correctly,
since the leakage is gate noise, not readout. Post-selecting the best feasible
sample still recovers the optimum at this scale.

**Hard regime (`run_hard_regime.py`):** with frustrated, mixed-sign couplings and
near-uniform benefits, greedy collapses (r≈0.6) but **tuned SA and CP-SAT still
hit the exact optimum across the entire simulable range** (SA headroom 0.000 up
to n=24; CP-SAT 28 ms → 1.35 s). The honest conclusion: on this family strong
classical methods leave no headroom where statevector QAOA can reach — so the
interesting regime lies *beyond* classical-simulable QAOA (needs hardware or
MPS + the O(kn) Bärtschi–Eidenbenz Dicke circuit).

**External validity (`run_predictor_validation.py --heldout`):** leave-one-family-out
across easy + hard families with thresholds fit on the held-out complement. The
hard generator does create variation (greedy headroom 0.03 → 0.52), but
strong-classical headroom is 0.000 everywhere, so every family is NO-GO and the
test is **degenerate** — the framework flags this itself (`degenerate=True`). A
non-degenerate positive test requires a real classical-headroom regime (hardware
/ MPS), which is the stated next step.

**Angle transferability (`run_transfer.py`).** Do QAOA angles optimised on small
donor instances work, unmodified, on larger unseen ones? Measured by the
*expected* approximation ratio against ideal re-optimisation (ceiling) and random
angles (floor), with **cost-Hamiltonian normalisation** (required — optimal γ
scales with the coupling norm; without it transfer trivially fails, which is why
the un-normalised early runs were discarded, see `CHANGELOG.md`):
- **p=1:** transferred donor angles (n=8 → n=16) capture *most of the
  re-optimisation gain* — but that gain is **modest on this family**: the
  re-optimised ceiling is only ~0.43 expected ratio at n=16, vs ~0.40
  transferred and ~0.15 random. So the headline isn't "82% efficient transfer";
  it's "p=1 angles are largely instance-independent here, and re-optimising
  barely beats a fixed angle in the first place." Moreover the
  *operationally-relevant* best-feasible-sample metric reaches the optimum
  **regardless of angles** at this scale (the Dicke state already covers every
  feasible subset), so the expected-ratio gap is the only thing angles move.
- **p≥2:** naive median-of-donors aggregation collapses (−11% at p=2, +4% at
  p=3): the multi-parameter landscape has several optima, donors land in
  different basins, and their median is meaningless. Proper higher-p transfer
  needs basin-aware seeding (INTERP/FOURIER) — the documented next step. (Raw
  angle-std overstates "disagreement" due to QAOA's γ/β symmetries, so
  efficiency, not std, is the operational metric.)

*Caveat on scope:* n=8→16 is **entirely within the classically-trivial range**
(tuned SA/CP-SAT hit the optimum throughout it), so transfer holding here does
**not** establish that it holds into the n≳24 regime where the problem would
actually matter — testing that needs the hardware/MPS path above.

**Scaling:** the XY-QAOA now runs via exact Dicke-statevector evolution (no
exponential `prepare_state`): n=12 in ~0.4 s, n=16 ~6 s, n=18 ~30 s (was
intractable before). A real-hardware capstone is scaffolded in
`scripts/run_hardware.py` (compares ideal vs Aer-noise prediction vs device;
needs an IBM token).

**Predictor validation (the central claim):** train n=8 → test n=14, 5 families
(`results/predictor/`). The committed rule predicts NO-GO for all 5 and the
large-n outcome is NO-GO for all 5 → **100% accuracy**. *Stated honestly, this is
a degenerate test:* tuned SA leaves ~zero headroom on this easy family, so the
rule can only predict NO-GO — there is no positive GO case to be wrong about (one
family reached a 12% large-n beat rate, still below the 0.30 GO threshold). So
the predictor is a **validated methodology, not yet a validated positive
finding**. A real test needs a *hard regime* with genuine classical headroom and
*held-out families* — the top next step (see [docs/limitations.md](docs/limitations.md)).

Regenerate any of these with the scripts below; plots in `results/plots/`.

---

## Methods (one paragraph each)

- **Ground truth** — [exact_solver.py](src/exact_solver.py): brute force over all
  C(n,k) feasible subsets (assumption-free, n ≲ 24) and OR-Tools **CP-SAT** for
  larger n. Gives every method a true approximation ratio.
- **Classical baselines** — [classical_solver.py](src/classical_solver.py):
  greedy; **simulated annealing** with auto-calibrated initial temperature,
  geometric cooling, and multiple restarts (documented protocol so a negative
  result is not just under-tuning).
- **Quantum** — [qaoa.py](src/qaoa.py): two formulations compared head-to-head.
  *Penalty QAOA* (X mixer, |+⟩^n, soft cardinality penalty) and
  *XY-mixer QAOA* (ring XY mixer on the Dicke state |D^n_k⟩, Hadfield et al.) —
  the latter **conserves Hamming weight, enforcing Σx=k by construction**.
  Supports depth p, INTERP-style "ramp" init, and multi-restart COBYLA.
- **Noise** — [noise.py](src/noise.py): Aer device-noise model (from a real
  backend calibration when available) and **measurement-error mitigation**.
- **Statistics** — [metrics.py](src/metrics.py): normalised approximation ratio,
  bootstrap CIs, Cohen's d, and between-instance vs seed-to-seed variance
  decomposition. Aggregated by [benchmark.py](src/benchmark.py).

See [docs/methodology.md](docs/methodology.md) for the full design and
[docs/limitations.md](docs/limitations.md) for honest scope (incl. barren
plateaus, simulation limits).

---

## How to run

```bash
pip install -r requirements.txt   # numpy scipy pandas matplotlib networkx
                                  # qiskit qiskit-aer qiskit-algorithms
                                  # qiskit-optimization ortools

# 1. Statistical benchmark with ground truth (the headline table)
python scripts/run_benchmark.py --instances 30          # or --quick

# 2. QAOA depth scaling, both mixers
python scripts/run_depth_scaling.py --max-p 4 --instances 10

# 3. Penalty sensitivity (kills the magic-number critique)
python scripts/run_penalty_sweep.py --instances 10

# 4. Noise + error-mitigation study
python scripts/run_noise_study.py --instances 8

# 5. THE CENTRAL CLAIM: does small-n predict large-n?
python scripts/run_predictor_validation.py              # or --quick
```

On Windows set `PYTHONUTF8=1` for console output.

---

## Repository structure

```
src/
  data_generator.py   # controlled problem-instance generation
  qubo_builder.py     # QUBO + suggested_penalty() + QUBO->Ising
  exact_solver.py     # brute-force & CP-SAT ground truth  [NEW]
  classical_solver.py # greedy + multi-restart tuned SA
  qaoa.py             # penalty-X and XY-mixer/Dicke QAOA   [NEW]
  noise.py            # Aer noise model + readout mitigation [NEW]
  metrics.py          # approx ratio, bootstrap CI, effect size, variance split
  benchmark.py        # multi-instance statistical engine    [NEW]
  predictor.py        # go/no-go rule + validation           [NEW]
scripts/
  run_benchmark.py  run_depth_scaling.py  run_penalty_sweep.py
  run_noise_study.py  run_predictor_validation.py
  run_experiment.py  run_stability_analysis.py  run_parameter_sweep.py  generate_plots.py
results/              # JSON + CSV outputs (benchmarks/, depth_scaling/, ...)
docs/                 # problem_definition, methodology, limitations, references
```

---

## Who this is for

Students, researchers, and reviewers who want an **honest, falsifiable** account
of when a quantum heuristic is worth the investment on a real NP-hard problem —
not a demo that declares "quantum won." If the results show advantage, validate
it; if they show a tie or loss (they do, here), that is reported plainly with
confidence intervals and effect sizes.
