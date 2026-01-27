# Problem Definition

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
- Models real-world scenarios where exact relationships are unknown
- Enables testing robustness of optimization approaches
