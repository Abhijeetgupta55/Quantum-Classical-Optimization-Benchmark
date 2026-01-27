"""
Quick end-to-end experiment runner.
Demonstrates classical vs quantum comparison.
"""

"""python scripts/run_experiment.py
python scripts/generate_plots.py
python scripts/run_stability_analysis.py --trials 5
python scripts/run_parameter_sweep.py --quick"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from data_generator import generate_problem_instance
from qubo_builder import build_qubo
from classical_solver import solve_greedy, solve_simulated_annealing
from metrics import (
    compare_solutions, 
    generate_performance_report, 
    calculate_objective_stability,
    calculate_objective_value
)

# Optional: QAOA (comment out if Qiskit not installed)
try:
    from qaoa_solver import solve_qaoa
    QAOA_AVAILABLE = True
except ImportError:
    QAOA_AVAILABLE = False
    print("Note: Qiskit not available. Skipping QAOA solver.\n")


def main():
    print("=" * 60)
    print("QUANTUM FEASIBILITY FRAMEWORK - DEMO")
    print("=" * 60)
    print()
    
    # Generate problem
    print("Generating problem instance...")
    n = 8  # Small size for quick testing
    k = 3  # Select 3 items
    
    benefits, conflicts = generate_problem_instance(
        n=n,
        k=k,
        conflict_density=0.3,
        noise_level=0.1,
        seed=42
    )
    
    print(f"Problem: n={n}, k={k}")
    print(f"Conflict density: {(conflicts > 0).sum() / (n * (n-1)):.2%}")
    print()
    
    # Classical solvers
    print("Running classical solvers...")
    
    # Greedy
    greedy_sol, greedy_energy, greedy_info = solve_greedy(benefits, conflicts, k)
    print(f"✓ Greedy: energy={greedy_energy:.4f}, time={greedy_info['runtime']:.4f}s")
    
    # Simulated Annealing
    sa_sol, sa_energy, sa_info = solve_simulated_annealing(
        benefits, conflicts, k,
        max_iterations=500,
        seed=42
    )
    print(f"✓ Simulated Annealing: energy={sa_energy:.4f}, time={sa_info['runtime']:.4f}s")
    
    # Use best classical as baseline
    if sa_energy < greedy_energy:
        classical_sol = sa_sol
        classical_energy = sa_energy
        classical_info = sa_info
        print("→ Using Simulated Annealing as classical baseline")
    else:
        classical_sol = greedy_sol
        classical_energy = greedy_energy
        classical_info = greedy_info
        print("→ Using Greedy as classical baseline")
    
    print()
    
    # Quantum solver (if available)
    if QAOA_AVAILABLE:
        print("Running QAOA solver (multiple trials for stability analysis)...")
        
        # Build QUBO
        Q, qubo_info = build_qubo(benefits, conflicts, k, penalty_strength=5.0)
        
        # Run multiple QAOA trials
        num_trials = 5
        qaoa_results = []
        
        print(f"Running {num_trials} QAOA trials...")
        for trial in range(num_trials):
            try:
                qaoa_sol, qaoa_energy, qaoa_info = solve_qaoa(
                    Q, k,
                    reps=1,
                    max_iterations=50,
                    seed=42 + trial  # Different seed for each trial
                )
                
                qaoa_results.append({
                    'solution': qaoa_sol,
                    'energy': qaoa_energy,
                    'info': qaoa_info
                })
                
                feasible_str = qaoa_info.get('feasible', 'unknown')
                print(f"  Trial {trial + 1}/{num_trials}: energy={qaoa_energy:.4f}, "
                      f"feasible={feasible_str}, time={qaoa_info.get('runtime', 0):.2f}s")
                
            except Exception as e:
                print(f"  Trial {trial + 1}/{num_trials}: FAILED - {e}")
        
        if qaoa_results:
            print()
            
            # Calculate classical baseline for comparison
            classical_objective = calculate_objective_value(
                classical_sol, benefits, conflicts
            )
            
            # Calculate REAL OBJECTIVE stability (not QUBO energy)
            stability_stats = calculate_objective_stability(
                qaoa_results, benefits, conflicts, k, classical_objective
            )
            
            print("QAOA Stability Analysis (REAL OBJECTIVE SPACE)")
            print("-" * 60)
            print(f"Number of trials:         {stability_stats['num_runs']}")
            print(f"Mean objective:           {stability_stats['mean_objective']:.4f}")
            print(f"Std deviation:            {stability_stats['std_objective']:.4f}")
            print(f"Best objective:           {stability_stats['max_objective']:.4f}")
            print(f"Worst objective:          {stability_stats['min_objective']:.4f}")
            print(f"Variance:                 {stability_stats['variance_objective']:.4f}")
            print()
            print(f"Cardinality Satisfaction:")
            print(f"  Satisfaction rate:      {stability_stats['cardinality_satisfaction_rate']:.1%}")
            print()
            print(f"Competitive Success (vs classical = {classical_objective:.4f}):")
            print(f"  Beats classical:          {stability_stats['beats_classical_rate']:.1%}")
            print(f"  Within {stability_stats['epsilon']:.1%} of classical:  {stability_stats['within_epsilon_rate']:.1%}")
            print(f"  Worse than classical:    {stability_stats['worse_than_classical_rate']:.1%}")
            print()
            
            # Use best QAOA result for comparison
            best_idx = min(range(len(qaoa_results)), 
                          key=lambda i: qaoa_results[i]['energy'])
            best_qaoa = qaoa_results[best_idx]
            
            print(f"Using best QAOA result (trial {best_idx + 1}) for comparison")
            print()
            
            # Comparison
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
            
        else:
            print("\nAll QAOA trials failed. Cannot perform comparison.")
    else:
        print("Skipping QAOA (Qiskit not installed)")
        print("Install with: pip install qiskit qiskit-optimization")
        print()
        print("Classical solution only:")
        print(f"  Best energy: {classical_energy:.4f}")
        print(f"  Selected items: {classical_sol}")
        print(f"  Feasible: {classical_info['feasible']}")


if __name__ == "__main__":
    main()
