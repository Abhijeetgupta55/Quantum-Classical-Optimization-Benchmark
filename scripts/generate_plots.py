"""
Generate visualizations from experiment results.
Creates plots showing QAOA vs Classical performance.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

import matplotlib.pyplot as plt
import numpy as np
from data_generator import generate_problem_instance
from qubo_builder import build_qubo
from classical_solver import solve_greedy, solve_simulated_annealing
from qaoa_solver import solve_qaoa
from metrics import calculate_objective_value

# Create results/plots directory if needed
plots_dir = Path('results/plots')
plots_dir.mkdir(parents=True, exist_ok=True)

print("Generating visualizations...")
print("="*60)

# ============================================================================
# PLOT 1: Classical vs QAOA Performance Comparison (Single Instance)
# ============================================================================
print("\n1. Running single instance comparison...")

benefits, conflicts = generate_problem_instance(n=8, k=3, conflict_density=0.3, noise_level=0.1, seed=42)

# Classical
greedy_sol, _, greedy_info = solve_greedy(benefits, conflicts, 3)
sa_sol, _, sa_info = solve_simulated_annealing(benefits, conflicts, 3, seed=42)
greedy_obj = calculate_objective_value(greedy_sol, benefits, conflicts)
sa_obj = calculate_objective_value(sa_sol, benefits, conflicts)

# QAOA (5 trials)
Q, _ = build_qubo(benefits, conflicts, 3, penalty_strength=5.0)
qaoa_objectives = []
qaoa_times = []

for trial in range(5):
    print(f"  QAOA trial {trial+1}/5...", end="", flush=True)
    try:
        sol, _, info = solve_qaoa(Q, 3, reps=1, max_iterations=30, seed=42+trial)
        obj = calculate_objective_value(sol, benefits, conflicts)
        qaoa_objectives.append(obj)
        qaoa_times.append(info.get('runtime', 20))
        print(f" objective={obj:.4f}")
    except:
        print(" failed")

# Plot 1: Solution Quality Comparison
fig, ax = plt.subplots(figsize=(10, 6))

methods = ['Greedy\n(Classical)', 'Simulated\nAnnealing', 'QAOA\n(5 trials)']
positions = [1, 2, 3]

# Classical bars
ax.bar(1, greedy_obj, color='#2E86AB', alpha=0.7, label='Classical')
ax.bar(2, sa_obj, color='#2E86AB', alpha=0.7)

# QAOA box plot
parts = ax.violinplot([qaoa_objectives], positions=[3], widths=0.5, 
                       showmeans=True, showmedians=True)
for pc in parts['bodies']:
    pc.set_facecolor('#A23B72')
    pc.set_alpha(0.7)

ax.set_ylabel('Objective Value (Benefit - Conflict)', fontsize=12)
ax.set_title('Classical vs QAOA: Solution Quality (n=8, k=3)', fontsize=14, fontweight='bold')
ax.set_xticks(positions)
ax.set_xticklabels(methods)
ax.grid(axis='y', alpha=0.3)

# Add statistics text
qaoa_mean = np.mean(qaoa_objectives)
qaoa_std = np.std(qaoa_objectives)
ax.text(3, max(qaoa_objectives) + 0.1, f'μ={qaoa_mean:.2f}\nσ={qaoa_std:.2f}', 
        ha='center', fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig(plots_dir / 'performance_comparison.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: {plots_dir / 'performance_comparison.png'}")
plt.close()

# ============================================================================
# PLOT 2: Runtime Comparison (Log Scale)
# ============================================================================
print("\n2. Creating runtime comparison plot...")

fig, ax = plt.subplots(figsize=(10, 6))

runtimes = [greedy_info['runtime'], sa_info['runtime'], np.mean(qaoa_times)]
labels = ['Greedy', 'Simulated\nAnnealing', 'QAOA\n(avg)']
colors = ['#2E86AB', '#2E86AB', '#A23B72']

bars = ax.bar(range(len(runtimes)), runtimes, color=colors, alpha=0.7)

# Add value labels
for i, (bar, runtime) in enumerate(zip(bars, runtimes)):
    height = bar.get_height()
    if runtime < 0.01:
        label = f'{runtime*1000:.2f}ms'
    else:
        label = f'{runtime:.2f}s'
    ax.text(bar.get_x() + bar.get_width()/2., height,
            label, ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_ylabel('Runtime (seconds, log scale)', fontsize=12)
ax.set_title('Runtime Comparison: Classical vs QAOA', fontsize=14, fontweight='bold')
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels)
ax.set_yscale('log')
ax.grid(axis='y', alpha=0.3)

# Add speedup annotation
speedup = np.mean(qaoa_times) / greedy_info['runtime']
ax.text(1.5, np.mean(qaoa_times)/2, 
        f'QAOA is {speedup:.0f}x slower', 
        ha='center', fontsize=11, 
        bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

plt.tight_layout()
plt.savefig(plots_dir / 'runtime_comparison.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: {plots_dir / 'runtime_comparison.png'}")
plt.close()

# ============================================================================
# PLOT 3: QAOA Stability Across Trials
# ============================================================================
print("\n3. Creating QAOA stability plot...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Left: Trial-by-trial performance
classical_best = max(greedy_obj, sa_obj)
trials = range(1, len(qaoa_objectives) + 1)

ax1.axhline(classical_best, color='#2E86AB', linestyle='--', linewidth=2, 
            label=f'Classical Best ({classical_best:.2f})', alpha=0.7)
ax1.plot(trials, qaoa_objectives, 'o-', color='#A23B72', linewidth=2, 
         markersize=8, label='QAOA Trials')
ax1.fill_between(trials, classical_best * 0.99, classical_best * 1.01, 
                 color='green', alpha=0.2, label='±1% of Classical')

ax1.set_xlabel('Trial Number', fontsize=12)
ax1.set_ylabel('Objective Value', fontsize=12)
ax1.set_title('QAOA Stability Across Trials', fontsize=13, fontweight='bold')
ax1.legend()
ax1.grid(alpha=0.3)

# Right: Distribution
ax2.hist(qaoa_objectives, bins=8, color='#A23B72', alpha=0.7, edgecolor='black')
ax2.axvline(classical_best, color='#2E86AB', linestyle='--', linewidth=2, 
            label=f'Classical Best')
ax2.axvline(np.mean(qaoa_objectives), color='red', linestyle=':', linewidth=2,
            label=f'QAOA Mean ({np.mean(qaoa_objectives):.2f})')

ax2.set_xlabel('Objective Value', fontsize=12)
ax2.set_ylabel('Frequency', fontsize=12)
ax2.set_title('QAOA Objective Distribution', fontsize=13, fontweight='bold')
ax2.legend()
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(plots_dir / 'qaoa_stability.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: {plots_dir / 'qaoa_stability.png'}")
plt.close()

# ============================================================================
# PLOT 4: Success Metrics Dashboard
# ============================================================================
print("\n4. Creating success metrics dashboard...")

# Calculate metrics
beats_classical = sum(1 for obj in qaoa_objectives if obj > classical_best * 1.01)
within_epsilon = sum(1 for obj in qaoa_objectives if classical_best * 0.99 <= obj <= classical_best * 1.01)
worse = len(qaoa_objectives) - beats_classical - within_epsilon

fig, ax = plt.subplots(figsize=(10, 6))

categories = ['Beats\nClassical', 'Within 1%\nof Classical', 'Worse than\nClassical']
values = [beats_classical/len(qaoa_objectives)*100, 
          within_epsilon/len(qaoa_objectives)*100,
          worse/len(qaoa_objectives)*100]
colors_metric = ['#06A77D', '#F4B942', '#D62828']

bars = ax.bar(categories, values, color=colors_metric, alpha=0.8, edgecolor='black', linewidth=1.5)

# Add percentage labels
for bar, val in zip(bars, values):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{val:.0f}%', ha='center', va='bottom', fontsize=14, fontweight='bold')

ax.set_ylabel('Percentage of Trials (%)', fontsize=12)
ax.set_title('QAOA Competitive Success Metrics (5 trials)', fontsize=14, fontweight='bold')
ax.set_ylim(0, 110)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(plots_dir / 'success_metrics.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: {plots_dir / 'success_metrics.png'}")
plt.close()

print("\n" + "="*60)
print("✓ All visualizations generated!")
print(f"Location: {plots_dir.absolute()}")
print("="*60)
