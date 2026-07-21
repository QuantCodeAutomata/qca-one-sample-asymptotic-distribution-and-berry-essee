# Empirical KL Divergence: Asymptotic Theory and Berry-Esseen Bounds

This repository implements and validates the theoretical results for empirical
Kullback-Leibler divergence in finite categorical models:

1. **One-sample**: 2n D_KL(p̂_n || p) → χ²(k-1) with explicit Berry-Esseen CDF bracket
2. **Two-sample**: 2nm/(n+m) D_KL(p̂_n || q̂_m) → χ²(k-1) under null p = q
3. **Concentration bounds**: Sanov, Mardia, and Agrawal inequalities for one-sample KL
4. **Two-sample bounds**: Laplace-regularized and starred variants
5. **Figure replication**: Full simulation study reproducing main visual findings

## Repository Structure

```
├── data/           # README only (synthetic data generated in-code)
├── src/stat_kl/    # Core statistical modules
│   ├── one_sample.py         # One-sample statistics and Berry-Esseen bracket
│   ├── one_sample_bounds.py  # Sanov, Mardia, Agrawal bounds
│   ├── two_sample.py         # Two-sample statistics
│   └── two_sample_bounds.py  # Two-sample concentration bounds
├── exp/            # Experiment scripts
├── tests/          # Pytest test suite
└── results/        # Plots, tables, RESULTS.md
```

## Setup

```bash
pip install numpy scipy pandas matplotlib seaborn
```

## Running Experiments

```bash
python exp/exp1_one_sample_asymptotic.py
python exp/exp2_two_sample_asymptotic.py
python exp/exp3_one_sample_bounds.py
python exp/exp4_two_sample_bounds.py
python exp/exp5_figure_replication.py
```

## Running Tests

```bash
pytest tests/ -v
```

## Key Results

See `results/RESULTS.md` for a summary of simulation findings.
