# Quantum Feasibility Framework

A structured framework to evaluate when quantum optimization (QAOA) is justified over classical heuristics.

---

## Why This Project Exists

Quantum optimization is often presented as impressive demos without answering a harder question:
*Should quantum optimization even be attempted for this problem?*

This project builds a **decision framework**, not a demo.
It helps students and researchers avoid wasting time, compute, and hype by showing:
- when QAOA behaves stably,
- when it merely matches classical heuristics,
- and when it should be avoided entirely.

---

## Problem Motivation

Many quantum optimization demonstrations show *a solution*, not *appropriateness*. They often omit fair classical baselines, hide constraint violations, or report QUBO energy instead of real objective values. Variance and instability across multiple runs are rarely disclosed, creating an illusion of reliability.

This framework addresses these gaps. It enforces honest comparison by separating QUBO energy (a diagnostic) from real objective quality (what actually matters), measuring stability across multiple trials, and always running strong classical baselines. The goal is not to prove quantum advantage—it's to provide a systematic method for deciding *when* quantum optimization might be worth attempting.

---

## What This Framework Does (and Does NOT Do)

### ✅ What it DOES

- Generates controlled constrained optimization problems (subset selection with conflicts)
- Solves them using:
  - Classical greedy heuristic
  - Simulated annealing
  - QAOA (simulated via Qiskit statevector)
- Compares results in **real objective space** (benefit - conflict), not QUBO energy
- Measures **stability and variance** across multiple QAOA runs, not single trials
- Enforces clear separation between QUBO energy and true objective value
- Provides separate metrics for:
  - Cardinality satisfaction (feasibility)
  - Competitive success vs classical baseline
  - Objective value stability
- Saves all results in structured JSON/CSV for reproducibility

### Scope & Non-Goals

This framework is intentionally scoped for **feasibility evaluation**, not performance claims.
It focuses on correctness, stability, and decision-making rather than scalability or speed.
Statevector simulation is capped at n ≤ 10 to ensure reproducibility and computational honesty.

---

## High-Level Architecture

```
Data Generator
     ↓
QUBO Builder
     ↓
Classical Solvers  ←→  QAOA Solver
     ↓
Metrics & Stability Analysis
```

**Module Roles:**

- [data_generator.py](src/data_generator.py) → Controlled synthetic problem generation with tunable parameters
- [qubo_builder.py](src/qubo_builder.py) → Formal QUBO construction with penalty-based constraint encoding
- [classical_solver.py](src/classical_solver.py) → Hard-constraint classical baselines (greedy, simulated annealing)
- [qaoa_solver.py](src/qaoa_solver.py) → Soft-constraint quantum solver via QAOA
- [metrics.py](src/metrics.py) → Fair comparison in real objective space + stability analysis

---

## Core Design Principles

**Why these principles matter:**

1. **Honest baselines**: Classical solvers are *always* run with fair configurations
2. **Constraint asymmetry is intentional**: Classical uses hard constraints, QAOA uses soft penalties (reflects real usage)
3. **No cherry-picking**: QAOA runs multiple trials with different seeds—all results reported
4. **Energy ≠ Objective**: QUBO energy is never compared with real objective value
5. **Reproducibility first**: All randomness is seeded; experiments are deterministic
6. **Computational honesty**: Hard guard at n > 10 prevents infeasible experiments
7. **Separate success metrics**: Feasibility (cardinality) is distinct from competitive performance

These principles signal **experimental rigor**, not hype.

---

## How to Run

### Environment

- **Python**: 3.9+
- **Key Libraries**: Qiskit 2.3+, qiskit-algorithms, qiskit-optimization, NumPy, SciPy, Pandas, Matplotlib

### Setup

```bash
git clone https://github.com/yourusername/quantum-feasibility-framework.git
cd quantum-feasibility-framework
pip install -r requirements.txt
```

### Run Experiments

**1. Quick Demo (n=8, ~2 minutes)**
```bash
python run_experiment.py
```
- Runs classical baselines + 5 QAOA trials
- Shows real objective stability metrics
- Output: Cardinality satisfaction, competitive success rates, variance

**2. Stability Analysis (customizable)**
```bash
# Default: n=8, k=3, 3 trials
python run_stability_analysis.py

# Custom configuration (n ≤ 10 only)
python run_stability_analysis.py --n 10 --k 3 --density 0.4 --noise 0.1 --trials 5
```
- Results saved to: `results/tables/stability_*.json`

**3. Parameter Sweep (research-grade)**
```bash
# Quick sweep: 8 configs, ~10-15 min
python run_parameter_sweep.py --quick

# Full sweep: 27 configs, ~45-90 min
python run_parameter_sweep.py
```
- Systematic testing across n=[8,10], density=[0.2,0.4,0.6], noise=[0.0,0.1,0.3]
- Auto-generates research interpretations
- Results saved to: `results/sweeps/` (CSV + JSON + interpretation.txt)

**4. Jupyter Notebook (interactive)**
```bash
jupyter notebook experiments/experiments.ipynb
```
- Step-by-step walkthrough with visualizations

---

## How to Read the Results Quickly

Look for these three numbers:
- **Cardinality satisfaction**: Should be ~100% (QAOA respects constraints)
- **Beats classical rate**: Typically 0-20% at small n (quantum rarely wins)
- **Within 1% rate**: 60-80% means competitive, not superior

If "beats classical" is high across multiple configs, investigate further. If it's consistently low, classical methods are sufficient.

---

## Interpreting the Results

### What does "TIE" or "Within 1%" mean?

- **TIE**: QAOA matched classical objective value exactly
- **Within 1%**: QAOA solution is competitive but not superior
- **Beats classical**: QAOA found a better solution (rare at small n)

**Key insight**: Matching classical is *not* quantum advantage—it means QAOA successfully solved the QUBO but didn't exploit quantum speedup.

### Why does runtime difference matter?

At n=8:
- Classical: ~0.0001s
- QAOA: ~20-30s per trial

The large runtime gap highlights why **feasibility evaluation** is essential before attempting quantum optimization.
This framework makes that trade-off explicit rather than hiding it.

### What does variance imply?

QAOA variance (std deviation in objective values across trials) indicates:
- **Low variance**: Reliable convergence, but may be stuck in local optima
- **High variance**: Exploring solution space, but unpredictable performance

Classical solvers typically have *zero* variance when seeded. QAOA variance is a stability cost.

### Success Metrics Explained

- **Cardinality Satisfaction**: % of QAOA trials that select exactly k items (feasibility)
- **Beats Classical**: % of trials with objective > classical baseline
- **Within 1%**: % of trials competitive with classical (not worse)
- **Worse than Classical**: % of trials significantly underperforming

These metrics are *separate* because feasibility ≠ competitive performance.

---

## Example Use Case

A student team considering QAOA for a logistics or portfolio selection problem can:

1. Approximate their problem as subset selection with conflicts
2. Estimate problem size, noise, and constraint uncertainty
3. Run this framework to observe:
   - Classical vs QAOA competitiveness
   - Feasibility rates
   - Solution stability
4. Decide early whether quantum optimization is justified

This prevents investing weeks into quantum methods that offer no practical benefit.

---

## What Makes This Different

Most hackathon projects demonstrate *a result*.
This project demonstrates *judgment*.

Instead of showcasing quantum outputs, it evaluates:
- Correctness
- Stability
- Feasibility
- Decision criteria

This mirrors how quantum research is evaluated in practice.

---

## Limitations & Future Work

### Current Limitations

1. **Simulation only**: No hardware noise, gate errors, or connectivity constraints
2. **Small problem sizes**: n > 10 is computationally prohibitive for statevector simulation
3. **Penalty tuning sensitivity**: QUBO penalty strength affects feasibility rate
4. **No formal approximation guarantees**: QAOA is heuristic, not guaranteed
5. **Not domain-specific**: Generic subset selection, not tailored to real applications

### Future Work

- Better constraint encoding (e.g., mixer-based approaches)
- Alternative QAOA variants (QAOA+, multi-angle parameterization)
- Domain-grounded problem classes (portfolio optimization, logistics)
- Hardware runs on IBM Quantum / IonQ with noise modeling
- Statistical significance testing (t-tests, confidence intervals)
- Visualization suite (beat rate heatmaps, variance trends)

---

## Who This Repo Is For

- **Students** exploring quantum optimization honestly, without hype
- **Researchers** testing feasibility before hardware deployment
- **Hackathons** valuing experimental rigor over flashy demos
- **Educators** teaching responsible quantum algorithm evaluation

If you want a framework that says "quantum won!", this is not it. If you want honest evaluation criteria, you're in the right place.

---

## Project Structure

```
quantum-feasibility-framework/
├── src/
│   ├── data_generator.py      # Synthetic problem generation
│   ├── qubo_builder.py         # QUBO formulation
│   ├── classical_solver.py     # Greedy + Simulated Annealing
│   ├── qaoa_solver.py          # QAOA implementation
│   └── metrics.py              # Fair comparison & stability analysis
├── experiments/
│   └── experiments.ipynb       # Interactive notebook
├── results/
│   ├── tables/                 # Stability analysis JSON
│   └── sweeps/                 # Parameter sweep results
├── docs/
│   └── problem_definition.md   # Full mathematical formulation
├── run_experiment.py           # Quick demo script
├── run_stability_analysis.py   # CLI for stability experiments
├── run_parameter_sweep.py      # Systematic parameter sweeps
├── QUESTION.md                 # Core research question
└── requirements.txt
```

---

## Citation

If you use this framework, please cite:

```
@software{quantum_feasibility_framework,
  title={Quantum Feasibility Framework: Honest Evaluation of QAOA vs Classical Optimization},
  author={Your Name},
  year={2026},
  url={https://github.com/yourusername/quantum-feasibility-framework}
}
```

---

## License

MIT License - See LICENSE file for details.

---

**Final Note**: This framework is designed to *prevent* over-crediting quantum optimization. If your results show quantum advantage, validate them carefully. If they show a tie or loss, report it honestly—that's valuable research too.