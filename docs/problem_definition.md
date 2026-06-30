# Problem Definition

## Name and complexity

This is the **cardinality-constrained 0–1 quadratic optimisation problem** — a
named, NP-hard combinatorial optimisation problem, not an invented toy:

```
maximise   f(x) = Σ_i b_i x_i  −  Σ_{i<j} c_ij x_i x_j
subject to Σ_i x_i = k,   x ∈ {0,1}^n
```

**It is not a knapsack.** A knapsack imposes a *capacity* constraint
Σ_i w_i x_i ≤ W with item weights w_i. Here there are **no weights and no
capacity** — the sole constraint is the **equality cardinality** Σx = k. (An
earlier draft called this "quadratic knapsack"; that was incorrect.) The problem
is precisely the **heaviest-k-subgraph** (node benefits, negative-weight conflict
edges) and is in the **maximum-diversity / densest-k-subgraph** family; it is the
capacity-free special case of the k-item QKP. NP-hardness and strong classical
methods are established (Feige–Kortsarz–Peleg 2001; Kuo–Glover–Dhir 1993;
Pisinger 2007; Caprara–Pisinger–Toth 1999). See [references.md](references.md).

This single-constraint structure is what makes the XY-mixer feasibility
guarantee valid (it preserves Hamming weight = k); a capacity constraint would
not enjoy that guarantee.

The sections below give the variable-level formulation used by the code.

## A. Decision Variables

**Binary variable per candidate**

For a problem with `n` items, we define:
- `x_i ∈ {0, 1}` for each item `i ∈ {1, 2, ..., n}`
- `x_i = 1` means item `i` is selected
- `x_i = 0` means item `i` is not selected

These are yes/no decisions already defined by the domain.

## B. Objective

**Maximize benefit while penalizing conflicts and enforcing selection limits**

The objective function consists of three components:

1. **Maximize benefit**: Sum of individual item benefits
   - `Σ b_i · x_i` where `b_i` is the benefit of item `i`

2. **Penalize conflicts**: Quadratic penalties for selecting conflicting items
   - `Σ_{i,j} c_{ij} · x_i · x_j` where `c_{ij}` is the conflict cost between items `i` and `j`

3. **Enforce selection limit**: Penalty for violating cardinality constraint
   - Ensures exactly `k` items are selected (or within acceptable range)

## C. Constraints

**Cardinality constraint**
- Select exactly `k` items: `Σ x_i = k`
- Encoded as quadratic penalty in QUBO formulation

**Interaction penalties**
- Conflict graph defines which pairs of items cannot be selected together
- Edge weights represent severity of conflicts
- Tunable density: controls problem hardness

## D. Uncertainty

**Noisy benefit estimates**
- True benefits are unknown
- Observed benefits: `b̂_i = b_i + ε_i` where `ε_i` is noise
- Noise follows controlled distribution (e.g., Gaussian)

**Approximate penalties**
- Conflict costs may have estimation errors
- Models real world scenarios where exact relationships are unknown
- Enables testing robustness of optimization approaches
