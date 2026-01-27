"""
Advanced experiment runner with stability analysis and result saving.
Runs multiple QAOA trials and compares with classical baselines.
"""

import sys
import json
from pathlib import Path
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from data_generator import generate_problem_instance
from qubo_builder import build_qubo
from classical_solver import solve_greedy, solve_simulated_annealing
from metrics import (
    compare_solutions, 
    generate_performance_report, 
    calculate_success_rate,
    calculate_objective_stability,
    evaluate_solution_quality
)

# Optional: QAOA
try:
    from qaoa_solver import solve_qaoa
    QAOA_AVAILABLE = True
except ImportError:
    QAOA_AVAILABLE = False
    print("Note: Qiskit not available. Skipping QAOA solver.\n")


def run_stability_experiment(
    n=8,
    k=3,
    conflict_density=0.3,
    noise_level=0.1,
    num_qaoa_trials=10,
    qaoa_reps=1,
    qaoa_max_iter=50,
    seed=42,
    save_results=True
):
    """
    Run comprehensive stability experiment.
    
    Parameters
    ----------
    n : int
        Problem size (number of items)
    k : int
        Items to select
    conflict_density : float
        Conflict graph density
    noise_level : float
        Benefit noise level
    num_qaoa_trials : int
        Number of QAOA runs per instance
    qaoa_reps : int
        QAOA circuit depth (p)
    qaoa_max_iter : int
        Classical optimizer iterations
    seed : int
        Random seed
    save_results : bool
        Whether to save results to JSON
        
    Returns
    -------
    results : dict
        Complete experimental results
    """
    print("=" * 70)
    print("QUANTUM FEASIBILITY FRAMEWORK - STABILITY ANALYSIS")
    print("=" * 70)
    print()
    
    # Generate problem
    print(f"Problem Configuration:")
    print(f"  Size (n):             {n}")
    print(f"  Cardinality (k):      {k}")
    print(f"  Conflict density:     {conflict_density:.1%}")
    print(f"  Noise level:          {noise_level}")
    print(f"  QAOA trials:          {num_qaoa_trials}")
    print(f"  QAOA depth (p):       {qaoa_reps}")
    print(f"  Random seed:          {seed}")
    print()
    
    benefits, conflicts = generate_problem_instance(
        n=n,
        k=k,
        conflict_density=conflict_density,
        noise_level=noise_level,
        seed=seed
    )
    
    actual_density = (conflicts > 0).sum() / (n * (n-1))
    print(f"Actual conflict density: {actual_density:.2%}")
    print()
    
    # Classical solvers
    print("=" * 70)
    print("CLASSICAL BASELINES")
    print("=" * 70)
    
    # Greedy
    print("\n[1/2] Greedy solver...")
    greedy_sol, greedy_energy, greedy_info = solve_greedy(benefits, conflicts, k)
    greedy_quality = evaluate_solution_quality(greedy_sol, benefits, conflicts, k)
    print(f"  Energy:      {greedy_energy:.4f}")
    print(f"  Objective:   {greedy_quality['objective_value']:.4f}")
    print(f"  Runtime:     {greedy_info['runtime']:.4f}s")
    print(f"  Feasible:    {greedy_quality['feasible']}")
    
    # Simulated Annealing
    print("\n[2/2] Simulated Annealing...")
    sa_sol, sa_energy, sa_info = solve_simulated_annealing(
        benefits, conflicts, k,
        max_iterations=1000,
        seed=seed
    )
    sa_quality = evaluate_solution_quality(sa_sol, benefits, conflicts, k)
    print(f"  Energy:      {sa_energy:.4f}")
    print(f"  Objective:   {sa_quality['objective_value']:.4f}")
    print(f"  Runtime:     {sa_info['runtime']:.4f}s")
    print(f"  Feasible:    {sa_quality['feasible']}")
    
    # Best classical
    if sa_energy < greedy_energy:
        classical_sol = sa_sol
        classical_energy = sa_energy
        classical_info = sa_info
        classical_method = "Simulated Annealing"
    else:
        classical_sol = greedy_sol
        classical_energy = greedy_energy
        classical_info = greedy_info
        classical_method = "Greedy"
    
    print(f"\nBest classical: {classical_method}")
    print()
    
    # QAOA stability analysis
    qaoa_results = []
    qaoa_stability = None
    
    if QAOA_AVAILABLE:
        print("=" * 70)
        print("QAOA STABILITY ANALYSIS")
        print("=" * 70)
        print()
        
        # Build QUBO once
        Q, qubo_info = build_qubo(benefits, conflicts, k, penalty_strength=5.0)
        print(f"QUBO info: {qubo_info}")
        print()
        
        print(f"Running {num_qaoa_trials} QAOA trials (p={qaoa_reps})...")
        print("-" * 70)
        
        for trial in range(num_qaoa_trials):
            try:
                qaoa_sol, qaoa_energy, qaoa_info = solve_qaoa(
                    Q, k,
                    reps=qaoa_reps,
                    max_iterations=qaoa_max_iter,
                    seed=seed + trial
                )
                
                qaoa_results.append({
                    'solution': qaoa_sol,
                    'energy': qaoa_energy,
                    'info': qaoa_info
                })
                
                feasible = qaoa_info.get('feasible', False)
                runtime = qaoa_info.get('runtime', 0)
                print(f"  Trial {trial + 1:2d}/{num_qaoa_trials}: "
                      f"energy={qaoa_energy:8.4f}  "
                      f"feasible={str(feasible):5s}  "
                      f"time={runtime:6.2f}s")
                
            except Exception as e:
                print(f"  Trial {trial + 1:2d}/{num_qaoa_trials}: FAILED - {str(e)[:40]}")
        
        print()
        
        if qaoa_results:
            # Calculate stability metrics in REAL OBJECTIVE SPACE
            classical_quality = evaluate_solution_quality(classical_sol, benefits, conflicts, k)
            classical_objective = classical_quality['objective_value']
            
            qaoa_stability = calculate_objective_stability(
                qaoa_results,
                benefits,
                conflicts,
                k,
                classical_baseline=classical_objective,
                epsilon=0.01  # 1% tolerance
            )
            
            print("QAOA Stability Metrics (REAL OBJECTIVE SPACE):")
            print("-" * 70)
            print(f"  Trials completed:         {qaoa_stability['num_runs']}")
            print()
            print("  Objective Value Stability:")
            print(f"    Mean objective:         {qaoa_stability['mean_objective']:8.4f}")
            print(f"    Std deviation:          {qaoa_stability['std_objective']:8.4f}")
            print(f"    Best objective:         {qaoa_stability['max_objective']:8.4f}")
            print(f"    Worst objective:        {qaoa_stability['min_objective']:8.4f}")
            print(f"    Variance:               {qaoa_stability['variance_objective']:8.4f}")
            print()
            print("  Cardinality Satisfaction:")
            print(f"    Satisfaction rate:      {qaoa_stability['cardinality_satisfaction_rate']:6.1%}")
            print(f"    Mean violation:         {qaoa_stability['mean_cardinality_violation']:.2f}")
            print(f"    Max violation:          {qaoa_stability['max_cardinality_violation']:.0f}")
            print()
            print(f"  Competitive Success (vs classical = {classical_objective:.4f}):")
            print(f"    Beats classical:        {qaoa_stability['beats_classical_rate']:6.1%}")
            print(f"    Within {qaoa_stability['epsilon']:.1%} of classical: {qaoa_stability['within_epsilon_rate']:6.1%}")
            print(f"    Worse than classical:   {qaoa_stability['worse_than_classical_rate']:6.1%}")
            print()
            
            # Use best result
            best_idx = min(range(len(qaoa_results)), 
                          key=lambda i: qaoa_results[i]['energy'])
            best_qaoa = qaoa_results[best_idx]
            
            print(f"Using best QAOA result (trial {best_idx + 1}) for comparison")
            print()
            
            # Final comparison
            print("=" * 70)
            print("FINAL COMPARISON")
            print("=" * 70)
            print()
            
            classical_results = {
                'solution': classical_sol,
                'energy': classical_energy,
                'info': classical_info
            }
            
            quantum_results = {
                'solution': best_qaoa['solution'],
                'energy': best_qaoa['energy'],
                'info': best_qaoa['info']
            }
            
            report = generate_performance_report(
                classical_results,
                quantum_results,
                benefits,
                conflicts,
                k
            )
            
            print(report)
    
    # Compile results
    results = {
        'problem': {
            'n': n,
            'k': k,
            'conflict_density': conflict_density,
            'actual_density': float(actual_density),
            'noise_level': noise_level,
            'seed': seed
        },
        'classical': {
            'greedy': {'energy': float(greedy_energy), **greedy_info},
            'simulated_annealing': {'energy': float(sa_energy), **sa_info},
            'best_method': classical_method,
            'best_energy': float(classical_energy)
        },
        'qaoa': {
            'num_trials': num_qaoa_trials,
            'depth': qaoa_reps,
            'stability': qaoa_stability,
            'num_successful': len(qaoa_results)
        } if qaoa_stability else None
    }
    
    # Save results
    if save_results and qaoa_results:
        results_dir = Path(__file__).parent / 'results' / 'tables'
        results_dir.mkdir(parents=True, exist_ok=True)
        
        filename = f"stability_n{n}_k{k}_trials{num_qaoa_trials}_seed{seed}.json"
        filepath = results_dir / filename
        
        # Convert numpy types to Python types for JSON
        def convert_to_serializable(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2, default=convert_to_serializable)
        
        print(f"\n✓ Results saved to: {filepath}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run QAOA stability experiments')
    parser.add_argument('--n', type=int, default=8, help='Problem size')
    parser.add_argument('--k', type=int, default=3, help='Items to select')
    parser.add_argument('--density', type=float, default=0.3, help='Conflict density')
    parser.add_argument('--noise', type=float, default=0.1, help='Noise level')
    parser.add_argument('--trials', type=int, default=10, help='QAOA trials')
    parser.add_argument('--depth', type=int, default=1, help='QAOA depth (p)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--no-save', action='store_true', help='Do not save results')
    
    args = parser.parse_args()
    
    run_stability_experiment(
        n=args.n,
        k=args.k,
        conflict_density=args.density,
        noise_level=args.noise,
        num_qaoa_trials=args.trials,
        qaoa_reps=args.depth,
        seed=args.seed,
        save_results=not args.no_save
    )
