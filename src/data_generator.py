"""
Data Generator Module
Generates constrained subset-selection problem instances under uncertainty.

Every random process accepts a seed for reproducibility.
Synthetic = controlled, enabling scientific parameter sweeps.
"""

import numpy as np
from typing import Tuple, Optional
        
def generate_problem_instance(
    n: int,
    k: int,
    conflict_density: float = 0.3,
    noise_level: float = 0.1,
    conflict_noise: float = 0.0,
    seed: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a constrained subset-selection problem instance.
    
    Parameters
    ----------
    n : int
        Number of items
    k : int
        Number of items to select (cardinality constraint)
    conflict_density : float
        Density of conflict graph (0 to 1)
    noise_level : float
        Standard deviation of Gaussian noise added to benefits
    conflict_noise : float
        Noise added to conflict costs
    seed : int, optional
        Random seed for reproducibility
        
    Returns
    -------
    benefits : np.ndarray
        Noisy benefit estimates for each item (length n)
    conflicts : np.ndarray
        Symmetric conflict matrix (n x n), conflicts[i,j] = penalty cost
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Generate base benefits (uniform random in [0.5, 1.5])
    true_benefits = np.random.uniform(0.5, 1.5, size=n)
    
    # Inject controlled noise
    noise = np.random.normal(0, noise_level, size=n)
    noisy_benefits = true_benefits + noise
    
    # Generate conflict graph with tunable density
    conflicts = np.zeros((n, n))
    
    # Number of potential edges in undirected graph
    num_possible_edges = n * (n - 1) // 2
    num_conflicts = int(conflict_density * num_possible_edges)
    
    # Randomly select which pairs have conflicts
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            edges.append((i, j))
    
    # Sample conflicts
    if num_conflicts > 0 and len(edges) > 0:
        selected_edges = np.random.choice(
            len(edges),
            size=min(num_conflicts, len(edges)),
            replace=False
        )
        
        for idx in selected_edges:
            i, j = edges[idx]
            # Conflict penalty (higher = worse)
            penalty = np.random.uniform(0.5, 2.0)
            if conflict_noise > 0:
                penalty += np.random.normal(0, conflict_noise)
                penalty = max(0.0, penalty)  # Ensure non-negative
            conflicts[i, j] = penalty
            conflicts[j, i] = penalty  # Symmetric
    
    return noisy_benefits, conflicts



def generate_hard_instance(
    n: int,
    k: int,
    conflict_density: float = 0.8,
    frustration: float = 0.5,
    benefit_spread: float = 0.05,
    weight_scale: float = 1.0,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a STRUCTURALLY HARD instance, designed to leave real headroom for
    classical heuristics (greedy / simulated annealing) so that a quantum
    comparison becomes meaningful.

    Two hardness levers:
    - **Near-uniform benefits** (small ``benefit_spread``): the linear term
      carries almost no signal, so greedy's "sort by benefit" strategy is
      blind and the optimum is decided by the quadratic interactions.
    - **Frustration** (``frustration`` in [0,1]): a fraction of edges are
      *synergies* (negative cost = bonus for choosing both) and the rest are
      *penalties* (positive cost). Mixed-sign dense couplings create a
      spin-glass-like landscape with many local optima that trap local search.

    This is the heaviest-k-subgraph in its hard regime; CP-SAT still gives exact
    ground truth, but greedy/SA increasingly fall short as n and density grow.

    Returns (benefits, conflicts) with conflicts symmetric and possibly negative.
    """
    rng = np.random.default_rng(seed)

    # Flat, uninformative benefits centred at 1.0.
    benefits = 1.0 + rng.uniform(-benefit_spread, benefit_spread, size=n)

    conflicts = np.zeros((n, n))
    edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    num_edges = int(conflict_density * len(edges))
    if num_edges > 0 and edges:
        chosen = rng.choice(len(edges), size=min(num_edges, len(edges)), replace=False)
        for idx in chosen:
            i, j = edges[idx]
            magnitude = rng.uniform(0.5, 2.0) * weight_scale
            # With prob `frustration` this edge is a synergy (negative cost).
            sign = -1.0 if rng.random() < frustration else 1.0
            w = sign * magnitude
            conflicts[i, j] = conflicts[j, i] = w
    return benefits, conflicts


def generate_problem_suite(
    sizes: list,
    densities: list,
    noise_levels: list,
    k_fraction: float = 0.3,
    seed: Optional[int] = None
) -> list:
    """
    Generate a suite of problem instances for systematic evaluation.
    
    Parameters
    ----------
    sizes : list
        List of problem sizes (n values)
    densities : list
        List of conflict densities to test
    noise_levels : list
        List of noise levels to test
    k_fraction : float
        Fraction of n to use as k (default 0.3)
    seed : int, optional
        Base random seed
        
    Returns
    -------
    problems : list
        List of tuples (n, k, benefits, conflicts, params)
    """
    problems = []
    instance_id = 0
    
    for n in sizes:
        k = max(1, int(n * k_fraction))
        
        for density in densities:
            for noise in noise_levels:
                # Use derived seed for reproducibility
                instance_seed = seed + instance_id if seed is not None else None
                
                benefits, conflicts = generate_problem_instance(
                    n=n,
                    k=k,
                    conflict_density=density,
                    noise_level=noise,
                    seed=instance_seed
                )
                
                params = {
                    'n': n,
                    'k': k,
                    'density': density,
                    'noise': noise,
                    'instance_id': instance_id
                }
                
                problems.append((n, k, benefits, conflicts, params))
                instance_id += 1
    
    return problems


if __name__ == "__main__":
    # Example usage
    print("Generating sample problem instance...")
    
    benefits, conflicts = generate_problem_instance(
        n=10,
        k=3,
        conflict_density=0.3,
        noise_level=0.1,
        seed=42
    )
    
    print(f"Benefits shape: {benefits.shape}")
    print(f"Conflicts shape: {conflicts.shape}")
    print(f"Number of conflicts: {np.sum(conflicts > 0) // 2}")
    print(f"\nBenefits: {benefits}")
    print(f"\nConflict matrix density: {np.sum(conflicts > 0) / (conflicts.size - conflicts.shape[0]):.2%}")

