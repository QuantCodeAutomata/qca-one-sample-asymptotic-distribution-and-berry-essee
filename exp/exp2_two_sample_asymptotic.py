"""Experiment 2: Two-sample asymptotic distribution for empirical KL divergence.

Validates that 2nm/(n+m) D_KL(p_hat_n || q_hat_m) -> chi2(k-1) under null p=q.
Studies: quadratic approx statistic, Berry-Esseen bound, zero-cell behavior.

Simulation baseline: uniform p, m=n, 10,000 MC repetitions.
For varying-k with n=100: restrict k <= 8 (paper recommendation).
Random seed: 42.
"""

import sys
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from stat_kl.two_sample import (
    simulate_two_sample,
    berry_esseen_bound_two_sample,
    asymptotic_quantile_two_sample,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, 'figures'), exist_ok=True)

CONFIG = {
    'R': 10000,
    'seed': 42,
    'alpha_levels': [0.75, 0.95],
    'n_grid': [20, 30, 50, 75, 100, 150, 200, 300, 500, 1000],
    'k_fixed': 4,
    'n_fixed': 100,
    'k_grid_two_sample': [2, 3, 4, 5, 6, 7, 8],  # <= 8 as per paper recommendation
    'k_grid_one_sample': [2, 3, 4, 5, 6, 7, 8, 10, 12],
}


def run_varying_n_experiment() -> pd.DataFrame:
    """Two-sample: vary n (=m) at fixed k=4, uniform p."""
    k = CONFIG['k_fixed']
    records = []

    for n in CONFIG['n_grid']:
        p = np.ones(k) / k
        sim = simulate_two_sample(k=k, n=n, m=n, p=p, R=CONFIG['R'], seed=CONFIG['seed'])
        be_bound = sim['be_bound']
        inf_rate = sim['inf_rate']

        for alpha in CONFIG['alpha_levels']:
            empirical_q = sim['empirical_quantiles'].get(alpha, np.nan)
            chi2_q = sim['chi2_quantiles'].get(alpha, np.nan)
            # Asymptotic quantile for SCALED statistic (same as chi2 quantile)
            asym_unscaled = asymptotic_quantile_two_sample(alpha, k, n, n)

            records.append({
                'experiment': 'varying_n',
                'k': k,
                'n': n,
                'm': n,
                'alpha': alpha,
                'empirical_quantile': empirical_q,  # of scaled S_{n,m}
                'chi2_quantile': chi2_q,              # chi2(k-1) quantile
                'asym_unscaled': asym_unscaled,       # for unscaled D_KL
                'be_bound': be_bound,
                'inf_rate': inf_rate,
            })

    return pd.DataFrame(records)


def run_varying_k_experiment() -> pd.DataFrame:
    """Two-sample: vary k at fixed n=m=100, uniform p, k <= 8."""
    n = CONFIG['n_fixed']
    records = []

    for k in CONFIG['k_grid_two_sample']:
        p = np.ones(k) / k
        sim = simulate_two_sample(k=k, n=n, m=n, p=p, R=CONFIG['R'], seed=CONFIG['seed'])
        be_bound = sim['be_bound']
        inf_rate = sim['inf_rate']

        for alpha in CONFIG['alpha_levels']:
            empirical_q = sim['empirical_quantiles'].get(alpha, np.nan)
            chi2_q = sim['chi2_quantiles'].get(alpha, np.nan)
            records.append({
                'experiment': 'varying_k',
                'k': k,
                'n': n,
                'm': n,
                'alpha': alpha,
                'empirical_quantile': empirical_q,
                'chi2_quantile': chi2_q,
                'be_bound': be_bound,
                'inf_rate': inf_rate,
            })

    return pd.DataFrame(records)


def analyze_quadratic_vs_exact(k: int = 4, n: int = 100) -> dict:
    """Compare exact scaled KL vs quadratic approximation statistic."""
    p = np.ones(k) / k
    sim = simulate_two_sample(k=k, n=n, m=n, p=p, R=CONFIG['R'], seed=CONFIG['seed'])

    S_nm = sim['S_nm']
    Theta = sim['Theta']
    finite_mask = np.isfinite(S_nm)

    df_vals = k - 1
    quantile_levels = CONFIG['alpha_levels']

    result = {}
    for alpha in quantile_levels:
        q_snm = np.quantile(S_nm[finite_mask], alpha) if finite_mask.sum() > 0 else np.nan
        q_theta = np.quantile(Theta, alpha)
        q_chi2 = stats.chi2.ppf(alpha, df=df_vals)
        result[alpha] = {
            'q_S_nm': q_snm,
            'q_Theta': q_theta,
            'q_chi2': q_chi2,
            'gap_S_nm_vs_chi2': q_snm - q_chi2,
            'gap_Theta_vs_chi2': q_theta - q_chi2,
        }

    result['inf_rate'] = sim['inf_rate']
    result['be_bound'] = sim['be_bound']
    return result


def plot_quantile_comparison(df_vn: pd.DataFrame, df_vk: pd.DataFrame) -> None:
    """Plot two-sample quantile comparisons varying n and k."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, alpha in zip(axes, [0.75, 0.95]):
        sub = df_vn[df_vn['alpha'] == alpha].sort_values('n')
        ax.plot(sub['n'], sub['empirical_quantile'], 'ko-', lw=2, label='Empirical (MC)')
        ax.plot(sub['n'], sub['chi2_quantile'], 'b^--', lw=2, label=r'Asymptotic $\chi^2$')
        ax.set_xlabel('Sample size $n$', fontsize=12)
        ax.set_ylabel(f'{int(alpha*100)}% Quantile of $S_{{n,m}}$', fontsize=11)
        ax.set_title(f'Two-sample, $k=4$, $m=n$, uniform $p$ — {int(alpha*100)}%', fontsize=11)
        ax.legend(fontsize=10)
        ax.set_xscale('log')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figures', 'exp2_quantiles_varying_n.png'), dpi=120)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, alpha in zip(axes, [0.75, 0.95]):
        sub = df_vk[df_vk['alpha'] == alpha].sort_values('k')
        ax.plot(sub['k'], sub['empirical_quantile'], 'ko-', lw=2, label='Empirical (MC)')
        ax.plot(sub['k'], sub['chi2_quantile'], 'b^--', lw=2, label=r'Asymptotic $\chi^2$')
        ax2 = ax.twinx()
        ax2.bar(sub['k'], sub['inf_rate'], alpha=0.3, color='red', label='Inf rate')
        ax2.set_ylabel('Inf rate', color='red', fontsize=10)
        ax.set_xlabel('Alphabet size $k$', fontsize=12)
        ax.set_ylabel(f'{int(alpha*100)}% Quantile', fontsize=11)
        ax.set_title(f'Two-sample, $n=m=100$, uniform $p$ — {int(alpha*100)}%', fontsize=11)
        ax.legend(fontsize=10, loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figures', 'exp2_quantiles_varying_k.png'), dpi=120)
    plt.close()


def plot_ecdf_comparison(k: int = 4, n: int = 100) -> None:
    """Plot empirical CDF of S_{n,m} and Theta_hat vs chi2(k-1)."""
    p = np.ones(k) / k
    sim = simulate_two_sample(k=k, n=n, m=n, p=p, R=CONFIG['R'], seed=CONFIG['seed'])

    S_nm = sim['S_nm']
    Theta = sim['Theta']
    finite_S = S_nm[np.isfinite(S_nm)]

    x_grid = np.linspace(0, 20, 300)
    df_vals = k - 1
    chi2_cdf = stats.chi2.cdf(x_grid, df=df_vals)
    ecdf_S = np.array([np.mean(finite_S <= x) for x in x_grid])
    ecdf_T = np.array([np.mean(Theta <= x) for x in x_grid])

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(x_grid, chi2_cdf, 'b--', lw=2.5, label=r'$\chi^2_{k-1}$ CDF')
    ax.plot(x_grid, ecdf_S, 'k-', lw=2, label=r'Empirical CDF of $S_{n,m}$')
    ax.plot(x_grid, ecdf_T, 'r:', lw=2, label=r'Empirical CDF of $\hat{\Theta}$')
    ax.set_xlabel('$x$', fontsize=13)
    ax.set_ylabel('CDF', fontsize=13)
    ax.set_title(
        f'Two-sample CDF comparison: $k={k}$, $n=m={n}$\n'
        f'Inf rate: {sim["inf_rate"]:.4f}', fontsize=12
    )
    ax.legend(fontsize=11)
    ax.set_xlim(0, 20)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figures', 'exp2_ecdf_comparison.png'), dpi=120)
    plt.close()


def main():
    print("=== Experiment 2: Two-sample Asymptotic Distribution ===")
    print(f"Config: k_fixed={CONFIG['k_fixed']}, n_fixed={CONFIG['n_fixed']}, R={CONFIG['R']}")

    # 1. Varying-n
    print("\n[1/4] Running varying-n experiment (k=4, m=n)...")
    df_vn = run_varying_n_experiment()
    sub95 = df_vn[(df_vn['alpha'] == 0.95)].sort_values('n')
    print(sub95[['n', 'empirical_quantile', 'chi2_quantile', 'inf_rate', 'be_bound']].to_string(index=False))

    # 2. Varying-k
    print("\n[2/4] Running varying-k experiment (n=m=100, k<=8)...")
    df_vk = run_varying_k_experiment()
    sub95k = df_vk[(df_vk['alpha'] == 0.95)].sort_values('k')
    print(sub95k[['k', 'empirical_quantile', 'chi2_quantile', 'inf_rate']].to_string(index=False))

    # 3. Quadratic vs exact comparison
    print("\n[3/4] Quadratic approximation vs exact KL (k=4, n=100)...")
    qa_results = analyze_quadratic_vs_exact(k=4, n=100)
    for alpha in CONFIG['alpha_levels']:
        r = qa_results[alpha]
        print(f"  alpha={alpha}: S_nm q={r['q_S_nm']:.4f}, Theta q={r['q_Theta']:.4f}, chi2 q={r['q_chi2']:.4f}")

    # 4. Plots
    print("\n[4/4] Generating plots...")
    plot_quantile_comparison(df_vn, df_vk)
    plot_ecdf_comparison(k=4, n=100)

    # Save results
    df_combined = pd.concat([df_vn, df_vk], ignore_index=True)
    df_combined.to_csv(os.path.join(RESULTS_DIR, 'exp2_quantile_comparison.csv'), index=False)

    print("\n=== Experiment 2 Complete ===")
    return df_combined


if __name__ == '__main__':
    main()
