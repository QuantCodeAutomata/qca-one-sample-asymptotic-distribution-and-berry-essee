"""Experiment 1: One-sample asymptotic distribution and Berry-Esseen bounds.

Validates that 2n D_KL(p_hat_n || p) -> chi2(k-1) and implements the
explicit Berry-Esseen CDF bracket with cubic correction terms.

Simulation baseline: uniform p, k=4, varying n; and fixed n=100, varying k.
Monte Carlo repetitions: 10,000 per configuration.
Random seed: 42 (documented for reproducibility).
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
from stat_kl.one_sample import (
    simulate_one_sample,
    berry_esseen_error,
    kappa_up,
    kappa_down,
    cdf_bracket_one_sample,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, 'figures'), exist_ok=True)

# Documented configuration
CONFIG = {
    'R': 10000,
    'seed': 42,
    'alpha_levels': [0.75, 0.95],
    'n_grid': [20, 30, 50, 75, 100, 150, 200, 300, 500, 1000],
    'k_fixed': 4,
    'n_fixed': 100,
    'k_grid': [2, 3, 4, 5, 6, 7, 8, 10, 12],
    'x_grid_max': 25.0,
    'x_grid_points': 300,
}


def run_varying_n_experiment() -> pd.DataFrame:
    """Run exp1 with varying n at fixed k=4, uniform p."""
    k = CONFIG['k_fixed']
    records = []

    for n in CONFIG['n_grid']:
        p = np.ones(k) / k  # uniform

        sim = simulate_one_sample(k=k, n=n, p=p, R=CONFIG['R'], seed=CONFIG['seed'])
        E_nk = sim['E_nk']

        for alpha in CONFIG['alpha_levels']:
            empirical_q = sim['empirical_quantiles'].get(alpha, np.nan)
            chi2_q = sim['chi2_quantiles'].get(alpha, np.nan)
            records.append({
                'experiment': 'varying_n',
                'k': k,
                'n': n,
                'alpha': alpha,
                'empirical_quantile': empirical_q,
                'chi2_quantile': chi2_q,
                'E_nk': E_nk,
                'gap_asymptotic': chi2_q - empirical_q,
            })

    return pd.DataFrame(records)


def run_varying_k_experiment() -> pd.DataFrame:
    """Run exp1 with varying k at fixed n=100, uniform p."""
    n = CONFIG['n_fixed']
    records = []

    for k in CONFIG['k_grid']:
        p = np.ones(k) / k

        sim = simulate_one_sample(k=k, n=n, p=p, R=CONFIG['R'], seed=CONFIG['seed'])
        E_nk = sim['E_nk']

        for alpha in CONFIG['alpha_levels']:
            empirical_q = sim['empirical_quantiles'].get(alpha, np.nan)
            chi2_q = sim['chi2_quantiles'].get(alpha, np.nan)
            records.append({
                'experiment': 'varying_k',
                'k': k,
                'n': n,
                'alpha': alpha,
                'empirical_quantile': empirical_q,
                'chi2_quantile': chi2_q,
                'E_nk': E_nk,
                'gap_asymptotic': chi2_q - empirical_q,
            })

    return pd.DataFrame(records)


def run_berry_esseen_analysis() -> pd.DataFrame:
    """Analyze the Berry-Esseen error term magnitude under uniform p."""
    records = []
    for n in CONFIG['n_grid']:
        for k in [2, 4, 6, 8, 12]:
            p = np.ones(k) / k
            E = berry_esseen_error(n, p)
            records.append({'n': n, 'k': k, 'E_nk': E, 'below_1': E < 1.0})

    return pd.DataFrame(records)


def run_cdf_bracket_analysis(k: int = 4, n: int = 100) -> dict:
    """Compute and return the CDF bracket for a single (k, n) configuration."""
    p = np.ones(k) / k
    x_grid = np.linspace(0.01, CONFIG['x_grid_max'], CONFIG['x_grid_points'])

    lower, upper, chi2_cdf = cdf_bracket_one_sample(x_grid, p, n)

    sim = simulate_one_sample(k=k, n=n, p=p, R=CONFIG['R'], seed=CONFIG['seed'])
    S_n = sim['S_n']

    # Empirical CDF
    empirical_cdf = np.array([np.mean(S_n <= x) for x in x_grid])

    # Verify kappa ordering: kappa_down(x) <= x <= kappa_up(x) for x > 0
    mu = np.min(p)
    for x_test in [2.0, 5.0, 10.0, 15.0]:
        kd = kappa_down(x_test, p, n)
        ku = kappa_up(x_test, p, n)
        assert kd <= x_test + 1e-8, f"kappa_down({x_test}) = {kd} > {x_test}"
        assert ku >= x_test - 1e-8, f"kappa_up({x_test}) = {ku} < {x_test}"

    return {
        'x_grid': x_grid,
        'lower': lower,
        'upper': upper,
        'chi2_cdf': chi2_cdf,
        'empirical_cdf': empirical_cdf,
        'E_nk': berry_esseen_error(n, p),
        'k': k,
        'n': n,
    }


def plot_cdf_bracket(bracket_data: dict, save_path: str) -> None:
    """Plot empirical CDF vs chi2 CDF and Berry-Esseen bracket."""
    fig, ax = plt.subplots(figsize=(8, 6))

    x = bracket_data['x_grid']
    ax.plot(x, bracket_data['empirical_cdf'], 'k-', lw=2, label='Empirical CDF (MC)')
    ax.plot(x, bracket_data['chi2_cdf'], 'b--', lw=2, label=r'$\chi^2_{k-1}$ CDF (asymptotic)')
    ax.fill_between(
        x, bracket_data['lower'], bracket_data['upper'],
        alpha=0.25, color='orange', label='Berry-Esseen bracket'
    )
    ax.plot(x, bracket_data['lower'], 'r-', lw=1, alpha=0.7, label='Lower bound')
    ax.plot(x, bracket_data['upper'], 'g-', lw=1, alpha=0.7, label='Upper bound')

    k, n = bracket_data['k'], bracket_data['n']
    E = bracket_data['E_nk']
    ax.set_xlabel(r'$x$', fontsize=13)
    ax.set_ylabel('CDF', fontsize=13)
    ax.set_title(
        f'One-sample: CDF of $2n D_{{KL}}(\\hat{{p}}||p)$ vs $\\chi^2_{k-1}$\n'
        f'$k={k}$, $n={n}$, $E_{{n,k}}={E:.4f}$',
        fontsize=12
    )
    ax.legend(fontsize=10)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(0, x[-1])
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()


def plot_quantile_comparison(df_vn: pd.DataFrame, df_vk: pd.DataFrame) -> None:
    """Plot 75% and 95% quantile comparisons (Fig-1 style)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, alpha, title_suffix in zip(axes, [0.75, 0.95], ['75%', '95%']):
        sub = df_vn[df_vn['alpha'] == alpha].sort_values('n')
        ax.plot(sub['n'], sub['empirical_quantile'], 'ko-', lw=2, label='Empirical (MC)')
        ax.plot(sub['n'], sub['chi2_quantile'], 'b^--', lw=2, label=r'Asymptotic $\chi^2$')
        ax.set_xlabel('Sample size $n$', fontsize=12)
        ax.set_ylabel(f'{title_suffix} Quantile of $2nD_{{KL}}$', fontsize=11)
        ax.set_title(f'One-sample, $k=4$, uniform $p$ — {title_suffix} quantile', fontsize=11)
        ax.legend(fontsize=10)
        ax.set_xscale('log')

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figures', 'exp1_fig1_quantiles_varying_n.png'), dpi=120)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, alpha, title_suffix in zip(axes, [0.75, 0.95], ['75%', '95%']):
        sub = df_vk[df_vk['alpha'] == alpha].sort_values('k')
        ax.plot(sub['k'], sub['empirical_quantile'], 'ko-', lw=2, label='Empirical (MC)')
        ax.plot(sub['k'], sub['chi2_quantile'], 'b^--', lw=2, label=r'Asymptotic $\chi^2$')
        ax.set_xlabel('Alphabet size $k$', fontsize=12)
        ax.set_ylabel(f'{title_suffix} Quantile of $2nD_{{KL}}$', fontsize=11)
        ax.set_title(f'One-sample, $n=100$, uniform $p$ — {title_suffix} quantile', fontsize=11)
        ax.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figures', 'exp1_fig2_quantiles_varying_k.png'), dpi=120)
    plt.close()


def plot_berry_esseen_heatmap(df_be: pd.DataFrame) -> None:
    """Plot Berry-Esseen error term E_{n,k} as a function of n and k."""
    pivot = df_be.pivot(index='k', columns='n', values='E_nk')
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(pivot, ax=ax, annot=True, fmt='.2f', cmap='RdYlGn_r',
                cbar_kws={'label': '$E_{n,k}$'})
    ax.set_title('Berry-Esseen Error $E_{n,k}$ (values >1 shown in red)', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figures', 'exp1_berry_esseen_error.png'), dpi=120)
    plt.close()


def main():
    print("=== Experiment 1: One-sample Asymptotic Distribution ===")
    print(f"Config: {json.dumps({k: v for k, v in CONFIG.items() if k != 'x_grid_points'}, indent=2)}")

    # 1. Varying-n experiment
    print("\n[1/4] Running varying-n experiment (k=4)...")
    df_vn = run_varying_n_experiment()
    print(df_vn[df_vn['alpha'] == 0.95][['n', 'empirical_quantile', 'chi2_quantile', 'E_nk']].to_string(index=False))

    # 2. Varying-k experiment
    print("\n[2/4] Running varying-k experiment (n=100)...")
    df_vk = run_varying_k_experiment()
    print(df_vk[df_vk['alpha'] == 0.95][['k', 'empirical_quantile', 'chi2_quantile', 'E_nk']].to_string(index=False))

    # 3. Berry-Esseen analysis
    print("\n[3/4] Berry-Esseen error term analysis...")
    df_be = run_berry_esseen_analysis()
    print(df_be[df_be['k'] == 4][['n', 'E_nk', 'below_1']].to_string(index=False))

    # 4. CDF bracket analysis
    print("\n[4/4] CDF bracket analysis (k=4, n=100)...")
    bracket = run_cdf_bracket_analysis(k=4, n=100)
    print(f"  E_{{n,k}} = {bracket['E_nk']:.6f}")
    # Verify kappa corrections at x=10
    p4 = np.ones(4) / 4
    ku_10 = kappa_up(10.0, p4, 100)
    kd_10 = kappa_down(10.0, p4, 100)
    print(f"  kappa_up(10) = {ku_10:.6f}, kappa_down(10) = {kd_10:.6f} (cubic correction sizes)")
    print(f"  |kappa_up(10) - 10| = {abs(ku_10 - 10):.6f} (should be small)")

    # Plots
    plot_cdf_bracket(bracket, os.path.join(RESULTS_DIR, 'figures', 'exp1_cdf_bracket.png'))
    plot_quantile_comparison(df_vn, df_vk)
    plot_berry_esseen_heatmap(df_be)

    # Bracket plots for multiple (k, n) configurations
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    configs = [(4, 50), (4, 100), (4, 500), (6, 100)]
    for ax, (k, n) in zip(axes.flat, configs):
        p = np.ones(k) / k
        x_grid = np.linspace(0.01, 20, 200)
        lower, upper, chi2_cdf = cdf_bracket_one_sample(x_grid, p, n)
        sim = simulate_one_sample(k=k, n=n, p=p, R=CONFIG['R'], seed=CONFIG['seed'])
        emp_cdf = np.array([np.mean(sim['S_n'] <= x) for x in x_grid])
        ax.plot(x_grid, emp_cdf, 'k-', lw=2, label='MC empirical')
        ax.plot(x_grid, chi2_cdf, 'b--', lw=2, label=r'$\chi^2_{k-1}$')
        ax.fill_between(x_grid, lower, upper, alpha=0.2, color='orange')
        ax.plot(x_grid, lower, 'r-', lw=1, label='BE bracket')
        ax.plot(x_grid, upper, 'g-', lw=1)
        E = berry_esseen_error(n, p)
        ax.set_title(f'k={k}, n={n}, E={E:.3f}', fontsize=11)
        ax.legend(fontsize=8)
        ax.set_xlim(0, 20)
        ax.set_ylim(-0.05, 1.05)
    plt.suptitle('One-sample CDF Bracket: empirical vs asymptotic vs Berry-Esseen', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figures', 'exp1_cdf_brackets_multi.png'), dpi=120)
    plt.close()

    # Save results
    df_combined = pd.concat([df_vn, df_vk], ignore_index=True)
    df_combined.to_csv(os.path.join(RESULTS_DIR, 'exp1_quantile_comparison.csv'), index=False)
    df_be.to_csv(os.path.join(RESULTS_DIR, 'exp1_berry_esseen_error.csv'), index=False)

    print("\n=== Experiment 1 Complete ===")
    print(f"Results saved to {RESULTS_DIR}/")

    return df_combined, df_be, bracket


if __name__ == '__main__':
    main()
