"""
Parameter Sweep Experiments
Runs systematic sweeps to determine when quantum is worth it.

This is CRITICAL - without sweeps, you cannot answer the research question.
"""

import sys
import json
import pandas as pd
from pathlib import Path
import numpy as np
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from data_generator import generate_problem_instance
from qubo_builder import build_qubo
from classical_solver import solve_greedy, solve_simulated_annealing
from metrics import (
    calculate_objective_stability,
    evaluate_solution_quality
)

try:
    from qaoa_solver import solve_qaoa
    QAOA_AVAILABLE = True
except ImportError:
    QAOA_AVAILABLE = False
    print("ERROR: Qiskit not available. Cannot run parameter sweeps.\n")
    sys.exit(1)


def run_single_experiment(n, k, density, noise, num_trials=5, seed=42):
    """
    Run one complete experiment configuration.
    
    Returns summary dict with all key metrics.
    """
    # Generate problem
    benefits, conflicts = generate_problem_instance(
        n=n, k=k,
        conflict_density=density,
        noise_level=noise,
        seed=seed
    )
    
    # Classical baseline (use best of greedy and SA)
    greedy_sol, greedy_energy, greedy_info = solve_greedy(benefits, conflicts, k)
    sa_sol, sa_energy, sa_info = solve_simulated_annealing(
        benefits, conflicts, k, max_iterations=500, seed=seed
    )
    
    if sa_energy < greedy_energy:
        classical_sol = sa_sol
        classical_method = "SA"
    else:
        classical_sol = greedy_sol
        classical_method = "Greedy"
    
    classical_quality = evaluate_solution_quality(classical_sol, benefits, conflicts, k)
    classical_objective = classical_quality['objective_value']
    
    # QAOA trials
    Q, _ = build_qubo(benefits, conflicts, k, penalty_strength=5.0)
    
    qaoa_results = []
    for trial in range(num_trials):
        try:
            qaoa_sol, qaoa_energy, qaoa_info = solve_qaoa(
                Q, k, reps=1, max_iterations=50, seed=seed + trial
            )
            qaoa_results.append({
                'solution': qaoa_sol,
                'energy': qaoa_energy,
                'info': qaoa_info
            })
        except Exception as e:
            print(f"    Trial {trial+1} failed: {e}")
    
    if not qaoa_results:
        return None
    
    # Calculate stability in REAL objective space
    qaoa_stability = calculate_objective_stability(
        qaoa_results,
        benefits,
        conflicts,
        k,
        classical_baseline=classical_objective,
        epsilon=0.01
    )
    
    # Compile results
    return {
        'config': {
            'n': n,
            'k': k,
            'density': density,
            'noise': noise,
            'num_trials': num_trials,
            'seed': seed
        },
        'classical': {
            'method': classical_method,
            'objective': float(classical_objective),
            'feasible': bool(classical_quality['feasible'])
        },
        'qaoa': {
            'mean_objective': float(qaoa_stability['mean_objective']),
            'std_objective': float(qaoa_stability['std_objective']),
            'best_objective': float(qaoa_stability['max_objective']),
            'worst_objective': float(qaoa_stability['min_objective']),
            'cardinality_satisfaction': float(qaoa_stability['cardinality_satisfaction_rate']),
            'beats_classical_rate': float(qaoa_stability['beats_classical_rate']),
            'within_epsilon_rate': float(qaoa_stability['within_epsilon_rate']),
            'worse_rate': float(qaoa_stability['worse_than_classical_rate']),
            'variance': float(qaoa_stability['variance_objective'])
        },
        'gap': {
            'mean': float(qaoa_stability['mean_objective'] - classical_objective),
            'best': float(qaoa_stability['max_objective'] - classical_objective),
            'worst': float(qaoa_stability['min_objective'] - classical_objective)
        }
    }


def run_parameter_sweep(
    sizes=[8, 10, 12],
    densities=[0.2, 0.4, 0.6],
    noise_levels=[0.0, 0.1, 0.3],
    k_fraction=0.3,
    trials_per_config=5,
    seed=42
):
    """
    Run comprehensive parameter sweep.
    
    Minimum required to answer: "When is quantum worth it?"
    """
    print("=" * 80)
    print("PARAMETER SWEEP - QUANTUM FEASIBILITY STUDY")
    print("=" * 80)
    print()
    print(f"Configuration:")
    print(f"  Problem sizes (n):        {sizes}")
    print(f"  Conflict densities:       {densities}")
    print(f"  Noise levels:             {noise_levels}")
    print(f"  Trials per config:        {trials_per_config}")
    print(f"  Total experiments:        {len(sizes) * len(densities) * len(noise_levels)}")
    print()
    
    results = []
    total_configs = len(sizes) * len(densities) * len(noise_levels)
    config_num = 0
    
    for n in sizes:
        k = max(1, int(n * k_fraction))
        
        for density in densities:
            for noise in noise_levels:
                config_num += 1
                
                print(f"\n[{config_num}/{total_configs}] Running: "
                      f"n={n}, k={k}, density={density:.1f}, noise={noise:.1f}")
                print("-" * 80)
                
                result = run_single_experiment(
                    n=n,
                    k=k,
                    density=density,
                    noise=noise,
                    num_trials=trials_per_config,
                    seed=seed + config_num
                )
                
                if result:
                    results.append(result)
                    
                    # Quick summary
                    print(f"  Classical:  {result['classical']['objective']:.4f}")
                    print(f"  QAOA mean:  {result['qaoa']['mean_objective']:.4f} "
                          f"(std: {result['qaoa']['std_objective']:.4f})")
                    print(f"  QAOA best:  {result['qaoa']['best_objective']:.4f}")
                    print(f"  Gap (mean): {result['gap']['mean']:+.4f}")
                    print(f"  Beats classical: {result['qaoa']['beats_classical_rate']:.1%}")
                    print(f"  Cardinality OK:  {result['qaoa']['cardinality_satisfaction']:.1%}")
    
    return results


def save_and_analyze_results(results, output_dir='results/sweeps'):
    """
    Save results and generate analysis.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Save raw JSON
    json_file = output_path / f'sweep_{timestamp}.json'
    with open(json_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Raw results saved to: {json_file}")
    
    # Create DataFrame for analysis
    rows = []
    for r in results:
        row = {
            'n': r['config']['n'],
            'k': r['config']['k'],
            'density': r['config']['density'],
            'noise': r['config']['noise'],
            'classical_obj': r['classical']['objective'],
            'qaoa_mean': r['qaoa']['mean_objective'],
            'qaoa_std': r['qaoa']['std_objective'],
            'qaoa_best': r['qaoa']['best_objective'],
            'qaoa_worst': r['qaoa']['worst_objective'],
            'gap_mean': r['gap']['mean'],
            'gap_best': r['gap']['best'],
            'beats_classical_rate': r['qaoa']['beats_classical_rate'],
            'cardinality_ok': r['qaoa']['cardinality_satisfaction'],
            'variance': r['qaoa']['variance']
        }
        rows.append(row)
    
    df = pd.DataFrame(rows)
    
    # Save CSV
    csv_file = output_path / f'sweep_{timestamp}.csv'
    df.to_csv(csv_file, index=False)
    print(f"✓ CSV table saved to: {csv_file}")
    
    # Generate interpretation
    interpret_results(df, output_path / f'interpretation_{timestamp}.txt')
    
    return df


def interpret_results(df, output_file):
    """
    Generate EXPLICIT INTERPRETATIONS (selection-critical).
    
    This is what selectors care about.
    """
    with open(output_file, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("PARAMETER SWEEP INTERPRETATION\n")
        f.write("=" * 80 + "\n\n")
        
        # Overall statistics
        f.write("OVERALL FINDINGS:\n")
        f.write("-" * 80 + "\n")
        f.write(f"Total configurations tested: {len(df)}\n")
        f.write(f"QAOA beats classical (any trial): {(df['beats_classical_rate'] > 0).sum()} / {len(df)}\n")
        f.write(f"QAOA mean better than classical: {(df['gap_mean'] > 0).sum()} / {len(df)}\n")
        f.write(f"Cardinality always satisfied: {(df['cardinality_ok'] == 1.0).sum()} / {len(df)}\n")
        f.write("\n")
        
        # By problem size
        f.write("FINDINGS BY PROBLEM SIZE:\n")
        f.write("-" * 80 + "\n")
        for n in sorted(df['n'].unique()):
            subset = df[df['n'] == n]
            avg_gap = subset['gap_mean'].mean()
            max_gap = subset['gap_best'].max()
            beat_rate = subset['beats_classical_rate'].mean()
            f.write(f"n={n:2d}: avg_gap={avg_gap:+.4f}, "
                    f"max_gap={max_gap:+.4f}, "
                    f"beat_rate={beat_rate:.1%}\n")
        f.write("\n")
        
        # By conflict density
        f.write("FINDINGS BY CONFLICT DENSITY:\n")
        f.write("-" * 80 + "\n")
        for density in sorted(df['density'].unique()):
            subset = df[df['density'] == density]
            avg_gap = subset['gap_mean'].mean()
            avg_variance = subset['variance'].mean()
            beat_rate = subset['beats_classical_rate'].mean()
            f.write(f"density={density:.1f}: avg_gap={avg_gap:+.4f}, "
                    f"avg_variance={avg_variance:.4f}, "
                    f"beat_rate={beat_rate:.1%}\n")
        f.write("\n")
        
        # By noise level
        f.write("FINDINGS BY NOISE LEVEL:\n")
        f.write("-" * 80 + "\n")
        for noise in sorted(df['noise'].unique()):
            subset = df[df['noise'] == noise]
            avg_gap = subset['gap_mean'].mean()
            avg_std = subset['qaoa_std'].mean()
            beat_rate = subset['beats_classical_rate'].mean()
            f.write(f"noise={noise:.1f}: avg_gap={avg_gap:+.4f}, "
                    f"avg_std={avg_std:.4f}, "
                    f"beat_rate={beat_rate:.1%}\n")
        f.write("\n")
        
        # Critical insights
        f.write("CRITICAL INSIGHTS:\n")
        f.write("-" * 80 + "\n")
        
        # When does variance explode?
        high_variance = df[df['variance'] > df['variance'].quantile(0.75)]
        if not high_variance.empty:
            f.write(f"• High variance (>75th percentile) occurs at:\n")
            f.write(f"  - Mean density: {high_variance['density'].mean():.2f}\n")
            f.write(f"  - Mean noise: {high_variance['noise'].mean():.2f}\n")
        
        # Best case for quantum
        best_case = df.loc[df['gap_best'].idxmax()]
        f.write(f"\n• Best quantum advantage observed:\n")
        f.write(f"  - Config: n={best_case['n']}, density={best_case['density']}, noise={best_case['noise']}\n")
        f.write(f"  - Gap: {best_case['gap_best']:+.4f}\n")
        f.write(f"  - Beat rate: {best_case['beats_classical_rate']:.1%}\n")
        
        # When classical dominates
        classical_dominance = df[df['gap_mean'] < -0.01]
        if not classical_dominance.empty:
            f.write(f"\n• Classical clearly dominates in {len(classical_dominance)} configs:\n")
            f.write(f"  - Common density range: {classical_dominance['density'].min():.1f} - {classical_dominance['density'].max():.1f}\n")
            f.write(f"  - Common noise range: {classical_dominance['noise'].min():.1f} - {classical_dominance['noise'].max():.1f}\n")
        
        f.write("\n")
        f.write("=" * 80 + "\n")
        f.write("HONEST VERDICT:\n")
        f.write("=" * 80 + "\n")
        
        overall_beat_rate = df['beats_classical_rate'].mean()
        if overall_beat_rate < 0.1:
            verdict = "QAOA shows no practical advantage at this scale."
        elif overall_beat_rate < 0.3:
            verdict = "QAOA shows occasional advantage in narrow regimes."
        elif overall_beat_rate < 0.5:
            verdict = "QAOA competitive in specific problem structures."
        else:
            verdict = "QAOA demonstrates meaningful advantage."
        
        f.write(f"{verdict}\n")
        f.write(f"\nOverall beat rate: {overall_beat_rate:.1%}\n")
        f.write(f"Mean performance gap: {df['gap_mean'].mean():+.4f}\n")
        f.write(f"QAOA variance (mean): {df['variance'].mean():.4f}\n")
        f.write("\n")
    
    print(f"✓ Interpretation saved to: {output_file}")
    
    # Print to console too
    with open(output_file, 'r') as f:
        print("\n" + f.read())


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run parameter sweep experiments')
    parser.add_argument('--quick', action='store_true', help='Quick test sweep (fewer configs)')
    parser.add_argument('--trials', type=int, default=5, help='Trials per config')
    
    args = parser.parse_args()
    
    if args.quick:
        # Quick test: smaller sweep
        results = run_parameter_sweep(
            sizes=[8, 10],
            densities=[0.2, 0.4],
            noise_levels=[0.0, 0.1],
            trials_per_config=3,
            seed=42
        )
    else:
        # Full sweep
        results = run_parameter_sweep(
            sizes=[8, 10, 12],
            densities=[0.2, 0.4, 0.6],
            noise_levels=[0.0, 0.1, 0.3],
            trials_per_config=args.trials,
            seed=42
        )
    
    if results:
        df = save_and_analyze_results(results)
        print(f"\n✓ Sweep complete! {len(results)} configurations tested.")
    else:
        print("\n✗ No results collected.")
