# Limitations

Honest scope statement. These bound what the results can and cannot claim.

## Scalability of exact simulation

- **Dicke-state preparation.** Preparing |D^n_k> with a generic
  `prepare_state` synthesises O(2^n) gates (≈1.5k at n=8, 24.5k at n=12) and does
  not scale. We therefore evolve the *exact* Dicke statevector through the
  poly-gate cost+mixer body instead (exact, and fast: n=12 in ~0.4s, n=16 ~6s,
  n=18 ~30s). This is a *simulation* technique. On hardware — or for
  tensor-network simulation at larger n — the Dicke state must be prepared with
  the O(kn) **Bärtschi–Eidenbenz** circuit; implementing and validating that
  circuit is the concrete next step for pushing past the statevector ceiling.
- **Statevector QAOA** is memory-bound at ~20–22 qubits on a laptop. Larger n
  (low-entanglement regimes) needs matrix-product-state / tensor-network
  simulation (Aer's MPS method or quimb), which in turn needs the B–E Dicke
  circuit above — future work.
- **Ground truth** via brute force is assumption-free only while C(n,k) is
  enumerable (n ≲ 24). Beyond that we rely on CP-SAT, which is exact only when it
  proves optimality within the time limit (`info['optimal']`); otherwise the
  reported ratio is against the best bound found.

## Problem scope: cardinality, not capacity

The XY-mixer "feasible by construction" guarantee holds **only because the sole
constraint is Hamming-weight = k** (cardinality). A capacity-constrained variant
(Σ w_i x_i ≤ W — a true knapsack) is **not** preserved by a Hamming-weight mixer
and would require a different feasibility-preserving construction or a penalty.
Results here should not be read as covering capacity-constrained knapsacks.

## Algorithmic limitations

- QAOA is a **heuristic** with no approximation guarantee; depth p and parameter
  initialisation strongly affect quality. We document and sweep these, but a
  more exhaustive tuning could shift absolute (not relative) numbers.
- The penalty (X-mixer) formulation's quality depends on penalty strength; we
  mitigate this with `suggested_penalty()` + a penalty sweep, but it remains a
  confound the XY-mixer formulation avoids entirely.

## Landscape / trainability (acknowledged failure mode)

As n grows, QAOA cost landscapes can suffer **cost concentration / barren
plateaus** (McClean et al. 2018): gradients vanish and the classical optimiser
stalls. Within our simulated range this is mild, but it is the main reason
small-n behaviour may *not* extrapolate — which is exactly what the predictor
validation tests rather than assumes. Measuring gradient magnitude vs n is
future work.

## Noise model realism

- The noise study uses a **simulated** device model, not live hardware; it
  captures depolarising gate error and readout error but not all real effects
  (drift, crosstalk, non-Markovian noise, connectivity-driven SWAP overhead).
- Measurement-error mitigation assumes **independent, symmetric** readout error;
  real confusion matrices are asymmetric and correlated. A single live IBM
  free-tier run, reported beside the noise-sim, remains a worthwhile capstone
  (future work).

## Problem-model assumptions

- Synthetic instances (uniform benefits, random conflict graphs) are controlled
  but **not domain-specific**. Findings describe this QKP family; a real
  application (portfolio, scheduling) should be re-tested with its own structure
  using the same harness.
- Noise on benefits/conflicts models estimation uncertainty, not adversarial or
  structured error.

## Statistical caveats

- Bootstrap CIs assume instances are i.i.d. draws from the family — true by
  construction here, but the families themselves are a design choice.
- The predictor is validated on a handful of families and a single small→large
  n jump; broader families and a multi-point scaling curve would strengthen (or
  falsify) the claim further.
- **External validity (the key open caveat).** The predictor currently
  extrapolates in *size* (train n=8 → test n=14) but tests the *same* density/
  noise families it trained on. More importantly, for this easy family classical
  methods leave ~zero headroom, so the committed rule predicts NO-GO everywhere
  and the test is **degenerate** (no positive GO case to be wrong about) — a
  high "accuracy" here is not yet strong evidence. A genuine test of the rule
  needs (a) a **hard regime** where classical leaves real headroom (so a GO
  prediction is possible) and (b) **held-out families** validated by
  extrapolation to unseen densities/sizes. Until then the predictor is a
  validated *methodology*, not a validated *positive* finding. This is the top
  priority for the next iteration.
