"""
Metrics Module
Evaluates and compares classical vs quantum optimization performance.

Centralizes:
- Energy calculation
- Variance and stability metrics
- Success rate
- Comparative analysis

Avoids spaghetti analysis, enables clean comparisons.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import time


def calculate_objective_value(
    solution: np.ndarray,
    benefits: np.ndarray,
    conflicts: np.ndarray,
    maximize: bool = True
) -> float:
    """
    Calculate true objective value (benefit - conflicts).
    
    Parameters
    ----------
    solution : np.ndarray
        Binary solution vector
    benefits : np.ndarray
        Benefit values
    conflicts : np.ndarray
        Conflict matrix
    maximize : bool
        If True, return positive value to maximize
        If False, return negative for minimization
        
    Returns
    -------
    value : float
        Objective value
    """
    total_benefit = np.sum(benefits * solution)
    
    total_conflict = 0.0
    n = len(solution)
    for i in range(n):
        for j in range(i + 1, n):
            if solution[i] == 1 and solution[j] == 1:
                total_conflict += conflicts[i, j]
    
    value = total_benefit - total_conflict
    return value if maximize else -value


def calculate_qubo_energy(
    solution: np.ndarray,
    benefits: np.ndarray,
    conflicts: np.ndarray,
    k: int,
    penalty_strength: float = 10.0
) -> float:
    """
    Calculate QUBO energy including cardinality penalty.
    
    E(x) = -Σ b_i·x_i + Σ c_ij·x_i·x_j + P·(Σ x_i - k)²
    
    Parameters
    ----------
    solution : np.ndarray
        Binary solution
    benefits : np.ndarray
        Benefits
    conflicts : np.ndarray
        Conflicts
    k : int
        Target cardinality
    penalty_strength : float
        Cardinality penalty multiplier
        
    Returns
    -------
    energy : float
        QUBO energy
    """
    n = len(solution)
    
    # Benefit term (negative because we maximize)
    benefit_term = -np.sum(benefits * solution)
    
    # Conflict term
    conflict_term = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            if solution[i] == 1 and solution[j] == 1:
                conflict_term += conflicts[i, j]
    
    # Cardinality penalty
    num_selected = np.sum(solution)
    cardinality_penalty = penalty_strength * (num_selected - k) ** 2
    
    energy = benefit_term + conflict_term + cardinality_penalty
    
    return energy


def evaluate_solution_quality(
    solution: np.ndarray,
    benefits: np.ndarray,
    conflicts: np.ndarray,
    k: int
) -> Dict:
    """
    Comprehensive quality metrics for a single solution.
    
    Parameters
    ----------
    solution : np.ndarray
        Binary solution
    benefits : np.ndarray
        Benefits
    conflicts : np.ndarray
        Conflicts
    k : int
        Target cardinality
        
    Returns
    -------
    metrics : dict
        Quality metrics
    """
    num_selected = int(np.sum(solution))
    total_benefit = np.sum(benefits * solution)
    
    # Count conflicts
    num_conflicts = 0
    total_conflict_cost = 0.0
    n = len(solution)
    for i in range(n):
        for j in range(i + 1, n):
            if solution[i] == 1 and solution[j] == 1 and conflicts[i, j] > 0:
                num_conflicts += 1
                total_conflict_cost += conflicts[i, j]
    
    objective_value = total_benefit - total_conflict_cost
    feasible = (num_selected == k)
    cardinality_violation = abs(num_selected - k)
    
    metrics = {
        'num_selected': num_selected,
        'total_benefit': total_benefit,
        'num_conflicts': num_conflicts,
        'total_conflict_cost': total_conflict_cost,
        'objective_value': objective_value,
        'feasible': feasible,
        'cardinality_violation': cardinality_violation,
        'avg_benefit_per_item': total_benefit / num_selected if num_selected > 0 else 0.0
    }
    
    return metrics


def compare_solutions(
    classical_results: Dict,
    quantum_results: Dict,
    benefits: np.ndarray,
    conflicts: np.ndarray,
    k: int
) -> Dict:
    """
    Compare classical and quantum solver results.
    
    Parameters
    ----------
    classical_results : dict
        Results from classical solver
    quantum_results : dict
        Results from quantum solver
    benefits : np.ndarray
        Benefits
    conflicts : np.ndarray
        Conflicts
    k : int
        Target cardinality
        
    Returns
    -------
    comparison : dict
        Comparative metrics
    """
    classical_sol = classical_results['solution']
    quantum_sol = quantum_results['solution']
    
    classical_metrics = evaluate_solution_quality(classical_sol, benefits, conflicts, k)
    quantum_metrics = evaluate_solution_quality(quantum_sol, benefits, conflicts, k)
    
    # Performance gap
    objective_gap = quantum_metrics['objective_value'] - classical_metrics['objective_value']
    objective_gap_percent = (objective_gap / abs(classical_metrics['objective_value']) * 100
                             if classical_metrics['objective_value'] != 0 else 0.0)
    
    # Winner
    if quantum_metrics['objective_value'] > classical_metrics['objective_value']:
        winner = 'quantum'
    elif quantum_metrics['objective_value'] < classical_metrics['objective_value']:
        winner = 'classical'
    else:
        winner = 'tie'
    
    comparison = {
        'classical_metrics': classical_metrics,
        'quantum_metrics': quantum_metrics,
        'objective_gap': objective_gap,
        'objective_gap_percent': objective_gap_percent,
        'winner': winner,
        'both_feasible': classical_metrics['feasible'] and quantum_metrics['feasible'],
        'classical_runtime': classical_results.get('info', {}).get('runtime', 0),
        'quantum_runtime': quantum_results.get('info', {}).get('runtime', 0)
    }
    
    return comparison


def calculate_success_rate(
    results: List[Dict],
    k: int
) -> Dict:
    """
    Calculate success rate across multiple runs.
    
    Parameters
    ----------
    results : list
        List of solver result dictionaries
    k : int
        Target cardinality
        
    Returns
    -------
    statistics : dict
        Success rate and stability metrics
    """
    energies = []
    feasible_count = 0
    
    for result in results:
        solution = result['solution']
        energies.append(result['energy'])
        
        if int(np.sum(solution)) == k:
            feasible_count += 1
    
    energies = np.array(energies)
    
    statistics = {
        'num_runs': len(results),
        'success_rate': feasible_count / len(results) if len(results) > 0 else 0.0,
        'mean_energy': np.mean(energies),
        'std_energy': np.std(energies),
        'min_energy': np.min(energies),
        'max_energy': np.max(energies),
        'variance': np.var(energies)
    }
    
    return statistics


def calculate_objective_stability(
    results: List[Dict],
    benefits: np.ndarray,
    conflicts: np.ndarray,
    k: int,
    classical_baseline: Optional[float] = None,
    epsilon: float = 0.01
) -> Dict:
    """
    Calculate stability metrics in REAL objective space (not QUBO energy).
    
    This is the critical metric for honest comparison:
    - Stability of actual objective values (benefit - conflict)
    - Cardinality satisfaction rate
    - Competitive success rate vs classical baseline
    
    Parameters
    ----------
    results : list
        List of solver result dictionaries with 'solution' key
    benefits : np.ndarray
        Benefit values
    conflicts : np.ndarray
        Conflict matrix
    k : int
        Target cardinality
    classical_baseline : float, optional
        Classical solver's objective value for comparison
    epsilon : float
        Tolerance for "competitive" (default 1%)
        
    Returns
    -------
    statistics : dict
        Comprehensive stability and success metrics
    """
    objective_values = []
    cardinality_violations = []
    cardinality_satisfied = 0
    beats_classical = 0
    within_epsilon = 0
    worse_than_classical = 0
    
    for result in results:
        solution = result['solution']
        
        # Calculate REAL objective value
        obj_val = calculate_objective_value(solution, benefits, conflicts, maximize=True)
        objective_values.append(obj_val)
        
        # Cardinality violation
        num_selected = int(np.sum(solution))
        violation = abs(num_selected - k)
        cardinality_violations.append(violation)
        
        if violation == 0:
            cardinality_satisfied += 1
        
        # Competitive comparison (if baseline provided)
        if classical_baseline is not None:
            if obj_val > classical_baseline * (1 + epsilon):
                beats_classical += 1
            elif obj_val >= classical_baseline * (1 - epsilon):
                within_epsilon += 1
            else:
                worse_than_classical += 1
    
    objective_values = np.array(objective_values)
    cardinality_violations = np.array(cardinality_violations)
    num_runs = len(results)
    
    statistics = {
        # Objective value stability (THE REAL METRIC)
        'num_runs': num_runs,
        'mean_objective': np.mean(objective_values),
        'std_objective': np.std(objective_values),
        'min_objective': np.min(objective_values),
        'max_objective': np.max(objective_values),
        'variance_objective': np.var(objective_values),
        
        # Cardinality satisfaction
        'cardinality_satisfaction_rate': cardinality_satisfied / num_runs if num_runs > 0 else 0.0,
        'mean_cardinality_violation': np.mean(cardinality_violations),
        'max_cardinality_violation': np.max(cardinality_violations),
        
        # Competitive success (vs classical baseline)
        'beats_classical_rate': beats_classical / num_runs if num_runs > 0 else 0.0,
        'within_epsilon_rate': within_epsilon / num_runs if num_runs > 0 else 0.0,
        'worse_than_classical_rate': worse_than_classical / num_runs if num_runs > 0 else 0.0,
        'classical_baseline': classical_baseline,
        'epsilon': epsilon,
        
        # All objective values for further analysis
        'all_objectives': objective_values.tolist()
    }
    
    return statistics


def calculate_approximation_ratio(
    obtained_value: float,
    optimal_value: float
) -> float:
    """
    Calculate approximation ratio.
    
    For minimization: ratio = obtained / optimal (≥ 1)
    For maximization: ratio = obtained / optimal (≤ 1)
    
    Parameters
    ----------
    obtained_value : float
        Value obtained by solver
    optimal_value : float
        Optimal value (or best known)
        
    Returns
    -------
    ratio : float
        Approximation ratio
    """
    if optimal_value == 0:
        return float('inf') if obtained_value != 0 else 1.0
    
    return obtained_value / optimal_value


def approximation_ratio(
    obtained_objective: float,
    optimal_objective: float,
    shift: Optional[float] = None,
) -> float:
    """
    True approximation ratio against ground truth (from exact_solver).

    For a MAXIMISATION objective the ratio is obtained / optimal, and lies in
    (-inf, 1] with 1.0 == optimal. Because our objective (benefit - conflict)
    can be negative, a raw ratio is ill-behaved near zero; pass ``shift`` to
    move both values onto a common positive scale (e.g. the worst feasible
    objective) so the ratio is interpretable. When ``shift`` is None the plain
    ratio is returned.
    """
    if shift is not None:
        obtained_objective = obtained_objective - shift
        optimal_objective = optimal_objective - shift
    if optimal_objective == 0:
        return 1.0 if abs(obtained_objective) < 1e-12 else float("inf")
    return obtained_objective / optimal_objective


def bootstrap_ci(
    values: List[float],
    statistic=np.mean,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: Optional[int] = None,
) -> Dict:
    """
    Non-parametric bootstrap confidence interval for a statistic.

    Returns {'point', 'lo', 'hi', 'confidence'}. Used to report mean
    approximation ratio with a 95% CI instead of a bare point estimate — the
    difference between an anecdote and a measurement.
    """
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    point = float(statistic(arr))
    if len(arr) < 2:
        return {"point": point, "lo": point, "hi": point,
                "confidence": confidence, "n": int(len(arr))}
    boot = np.empty(n_resamples)
    n = len(arr)
    for b in range(n_resamples):
        boot[b] = statistic(arr[rng.integers(0, n, n)])
    alpha = (1 - confidence) / 2
    lo, hi = np.quantile(boot, [alpha, 1 - alpha])
    return {"point": point, "lo": float(lo), "hi": float(hi),
            "confidence": confidence, "n": int(n)}


def cohens_d(a: List[float], b: List[float]) -> float:
    """
    Cohen's d effect size between two samples (a vs b), using pooled SD.
    Reports the *magnitude* of a difference, not just its sign — a 0.1% win and
    a 10% win are statistically very different stories.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if sp == 0:
        return 0.0
    return float((a.mean() - b.mean()) / sp)


def variance_decomposition(
    ratios_by_instance: Dict[int, List[float]],
) -> Dict:
    """
    Separate the two variances a reviewer will ask about:
      - between-instance variance: how much the *problem* matters
      - within-instance (seed-to-seed) variance: how much QAOA's *randomness*
        matters for a fixed problem

    Input maps instance_id -> list of approximation ratios (one per QAOA seed).
    Returns the two variance components and the intraclass-correlation-style
    fraction of total variance explained by the instance.
    """
    instance_means = []
    within_vars = []
    all_values = []
    for _, vals in ratios_by_instance.items():
        v = np.asarray(vals, dtype=float)
        if len(v) == 0:
            continue
        instance_means.append(v.mean())
        if len(v) > 1:
            within_vars.append(v.var(ddof=1))
        all_values.extend(v.tolist())

    between = float(np.var(instance_means, ddof=1)) if len(instance_means) > 1 else 0.0
    within = float(np.mean(within_vars)) if within_vars else 0.0
    total = between + within
    return {
        "between_instance_variance": between,
        "within_instance_variance": within,
        "total_variance": total,
        "fraction_instance": (between / total) if total > 0 else 0.0,
        "fraction_seed": (within / total) if total > 0 else 0.0,
        "grand_mean": float(np.mean(all_values)) if all_values else 0.0,
        "num_instances": len(instance_means),
    }


def generate_performance_report(
    classical_results: Dict,
    quantum_results: Dict,
    benefits: np.ndarray,
    conflicts: np.ndarray,
    k: int
) -> str:
    """
    Generate formatted performance report.
    
    Parameters
    ----------
    classical_results : dict
        Classical solver results
    quantum_results : dict
        Quantum solver results
    benefits : np.ndarray
        Benefits
    conflicts : np.ndarray
        Conflicts
    k : int
        Target cardinality
        
    Returns
    -------
    report : str
        Formatted report
    """
    comparison = compare_solutions(classical_results, quantum_results, benefits, conflicts, k)
    
    report = []
    report.append("=" * 60)
    report.append("PERFORMANCE COMPARISON REPORT")
    report.append("=" * 60)
    report.append("")
    
    # Classical
    report.append("CLASSICAL SOLVER:")
    cm = comparison['classical_metrics']
    report.append(f"  Objective Value:    {cm['objective_value']:.4f}")
    report.append(f"  Total Benefit:      {cm['total_benefit']:.4f}")
    report.append(f"  Conflict Cost:      {cm['total_conflict_cost']:.4f}")
    report.append(f"  Selected Items:     {cm['num_selected']}/{k}")
    report.append(f"  Feasible:           {cm['feasible']}")
    report.append(f"  Runtime:            {comparison['classical_runtime']:.4f}s")
    report.append("")
    
    # Quantum
    report.append("QUANTUM SOLVER (QAOA):")
    qm = comparison['quantum_metrics']
    report.append(f"  Objective Value:    {qm['objective_value']:.4f}")
    report.append(f"  Total Benefit:      {qm['total_benefit']:.4f}")
    report.append(f"  Conflict Cost:      {qm['total_conflict_cost']:.4f}")
    report.append(f"  Selected Items:     {qm['num_selected']}/{k}")
    report.append(f"  Feasible:           {qm['feasible']}")
    report.append(f"  Runtime:            {comparison['quantum_runtime']:.4f}s")
    report.append("")
    
    # Comparison
    report.append("COMPARISON:")
    report.append(f"  Winner:             {comparison['winner'].upper()}")
    report.append(f"  Objective Gap:      {comparison['objective_gap']:.4f}")
    report.append(f"  Gap (%):            {comparison['objective_gap_percent']:.2f}%")
    report.append(f"  Both Feasible:      {comparison['both_feasible']}")
    report.append("")
    report.append("=" * 60)
    
    return "\n".join(report)


if __name__ == "__main__":
    # Example usage
    print("Testing metrics module...")
    
    n = 5
    benefits = np.array([1.0, 1.2, 0.8, 1.5, 0.9])
    conflicts = np.array([
        [0, 1, 0, 0, 0],
        [1, 0, 1, 0, 0],
        [0, 1, 0, 0, 1],
        [0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0]
    ])
    k = 2
    
    # Test solutions
    sol1 = np.array([1, 0, 0, 1, 0])  # Items 0 and 3
    sol2 = np.array([0, 1, 0, 1, 0])  # Items 1 and 3
    
    print("\n--- Solution 1 Metrics ---")
    metrics1 = evaluate_solution_quality(sol1, benefits, conflicts, k)
    for key, value in metrics1.items():
        print(f"{key}: {value}")
    
    print("\n--- Solution 2 Metrics ---")
    metrics2 = evaluate_solution_quality(sol2, benefits, conflicts, k)
    for key, value in metrics2.items():
        print(f"{key}: {value}")
    
    # Mock comparison
    classical_results = {'solution': sol1, 'energy': -2.5, 'info': {'runtime': 0.001}}
    quantum_results = {'solution': sol2, 'energy': -2.7, 'info': {'runtime': 0.5}}
    
    print("\n" + generate_performance_report(classical_results, quantum_results, benefits, conflicts, k))

