"""Experiment 5: Full figure-style replication study.

Combines all one-sample and two-sample methods in a unified 2x2 panel comparison.
Reproduces paper's main visual findings:
  - Figure 1 style: quantiles vs n (k=4, uniform p)
  - Figure 2 style: quantiles vs k (n=100, uniform p)

Both one-sample and two-sample are shown side by side.
Random seed: 42. MC reps: 10,000.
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
from stat_kl.one_sample import simulate_one_sample, berry_esseen_error
from stat_kl.two_sample import simulate_two_sample
from stat_kl.one_sample_bounds import (
    sanov_bound_1,
    sanov_bound_2,
    mardia_bound,
    mardia_validity,
    agrawal_bound_2,
    agrawal_bound_3,
    invert_tail_bound,
    compute_all_bounds_quantile,
)
from stat_kl.two_sample_bounds import (
    starred_bound_2,
    starred_bound_3,
    invert_tail_bound_two_sample,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, 'figures'), exist_ok=True)

# Documented grid choices (paper does not specify exact values)
CONFIG = {
    'R': 10000,
    'seed': 42,
    'alpha_levels': [0.75, 0.95],
    'n_grid': [20, 30, 50, 75, 100, 150, 200, 300, 500, 1000],
    'k_fixed': 4,
    'n_fixed': 100,
    'k_grid_one_sample': [2, 3, 4, 5, 6, 7, 8, 10, 12],
    'k_grid_two_sample': [2, 3, 4, 5, 6, 7, 8],  # k <= 8 per paper
}


def invert_starred_two_sample(n: int, m: int, k: int, alpha: float, variant: str) -> float:
    """Helper to invert starred two-sample bound."""
    threshold = (k - 1) / n + 1e-8
    if variant == 'starred3':
        def bf(x, n, m, k): return starred_bound_3(x, n, m, k)
    else:
        def bf(x, n, m, k): return starred_bound_2(x, n, m, k)
    return invert_tail_bound_two_sample(bf, alpha, n, m, k, x_min=threshold, x_max=20.0)


def get_one_sample_quantiles(n: int, k: int, alpha: float, seed: int = 42) -> dict:
    """Get all quantile estimates for one-sample at a given (n, k, alpha)."""
    p = np.ones(k) / k
    sim = simulate_one_sample(k=k, n=n, p=p, R=CONFIG['R'], seed=seed)
    S_n = sim['S_n']
    kl_vals = S_n / (2.0 * n)
    empirical_q = float(np.quantile(kl_vals, alpha))

    bounds = compute_all_bounds_quantile(n=n, k=k, alpha=alpha)
    return {
        'empirical': empirical_q,
        'asymptotic': bounds['asymptotic'],
        'sanov1': bounds['sanov1'],
        'sanov2': bounds['sanov2'],
        'mardia': bounds['mardia'],
        'mardia_valid': bounds['mardia_valid'],
        'agrawal2': bounds['agrawal2'],
        'agrawal3': bounds['agrawal3'],
    }


def get_two_sample_quantiles(n: int, k: int, alpha: float, seed: int = 42) -> dict:
    """Get all quantile estimates for two-sample at a given (n, k, alpha), m=n."""
    p = np.ones(k) / k
    sim = simulate_two_sample(k=k, n=n, m=n, p=p, R=CONFIG['R'], seed=seed)

    S_nm = sim['S_nm']
    finite_S = S_nm[np.isfinite(S_nm)]
    scale = float(n)  # 2nm/(n+m) = n when m=n
    if len(finite_S) > 0:
        kl_vals = finite_S / scale
        empirical_q = float(np.quantile(kl_vals, alpha))
    else:
        empirical_q = np.nan

    asymptotic_q = stats.chi2.ppf(alpha, df=k - 1) / (2.0 * n)
    q_s3 = invert_starred_two_sample(n, n, k, alpha, 'starred3')
    q_s2 = invert_starred_two_sample(n, n, k, alpha, 'starred2')

    return {
        'empirical': empirical_q,
        'asymptotic': asymptotic_q,
        'starred3': q_s3,
        'starred2': q_s2,
        'inf_rate': sim['inf_rate'],
    }


def build_fig1_data() -> dict:
    """Build data for Figure 1 style: quantiles vs n, k=4."""
    k = CONFIG['k_fixed']
    one_sample = {alpha: [] for alpha in CONFIG['alpha_levels']}
    two_sample = {alpha: [] for alpha in CONFIG['alpha_levels']}

    print(f"  Building Fig1 data: k={k}, varying n...")
    for i, n in enumerate(CONFIG['n_grid']):
        print(f"    n={n} ({i+1}/{len(CONFIG['n_grid'])})")
        for alpha in CONFIG['alpha_levels']:
            os_q = get_one_sample_quantiles(n, k, alpha, seed=CONFIG['seed'])
            ts_q = get_two_sample_quantiles(n, k, alpha, seed=CONFIG['seed'])
            one_sample[alpha].append({'n': n, **os_q})
            two_sample[alpha].append({'n': n, **ts_q})

    return {
        'n_grid': CONFIG['n_grid'],
        'k': k,
        'one_sample': {alpha: pd.DataFrame(rows) for alpha, rows in one_sample.items()},
        'two_sample': {alpha: pd.DataFrame(rows) for alpha, rows in two_sample.items()},
    }


def build_fig2_data() -> dict:
    """Build data for Figure 2 style: quantiles vs k, n=100."""
    n = CONFIG['n_fixed']
    one_sample = {alpha: [] for alpha in CONFIG['alpha_levels']}
    two_sample = {alpha: [] for alpha in CONFIG['alpha_levels']}

    print(f"  Building Fig2 data: n={n}, varying k...")
    print("  One-sample (all k values)...")
    for k in CONFIG['k_grid_one_sample']:
        for alpha in CONFIG['alpha_levels']:
            os_q = get_one_sample_quantiles(n, k, alpha, seed=CONFIG['seed'])
            one_sample[alpha].append({'k': k, **os_q})

    print("  Two-sample (k <= 8)...")
    for k in CONFIG['k_grid_two_sample']:
        for alpha in CONFIG['alpha_levels']:
            ts_q = get_two_sample_quantiles(n, k, alpha, seed=CONFIG['seed'])
            two_sample[alpha].append({'k': k, **ts_q})

    return {
        'n': n,
        'one_sample': {alpha: pd.DataFrame(rows) for alpha, rows in one_sample.items()},
        'two_sample': {alpha: pd.DataFrame(rows) for alpha, rows in two_sample.items()},
    }


def plot_figure1(fig1_data: dict) -> None:
    """Create 2x2 panel Figure 1 style: quantiles vs n."""
    n_grid = fig1_data['n_grid']
    k = fig1_data['k']

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    alphas = [0.75, 0.95]

    for col_idx, alpha in enumerate(alphas):
        pct = int(alpha * 100)

        # Top row: one-sample
        ax = axes[0, col_idx]
        df_os = fig1_data['one_sample'][alpha]
        ax.plot(df_os['n'], df_os['empirical'], 'k-o', lw=2.5, ms=6, label='Empirical (MC)')
        ax.plot(df_os['n'], df_os['asymptotic'], 'b--^', lw=2, ms=6, label=r'Asymptotic $\chi^2$')
        ax.plot(df_os['n'], df_os['sanov1'], 'purple', ls=':', marker='s', lw=1.5, ms=5, label='Sanov $U_{S1}$')
        ax.plot(df_os['n'], df_os['agrawal3'], 'g', ls='-.', marker='D', lw=1.5, ms=5, label='Agrawal $M^3$')
        ax.plot(df_os['n'], df_os['agrawal2'], 'limegreen', ls='--', marker='v', lw=1.5, ms=5, label='Agrawal $M^2$')
        # Mardia where valid
        m_valid = df_os[df_os['mardia_valid'] == True]
        if len(m_valid) > 0:
            ax.plot(m_valid['n'], m_valid['mardia'], 'brown', ls='--', marker='*', lw=1.5, ms=7, label='Mardia')
        ax.set_xscale('log')
        ax.set_xlabel('$n$', fontsize=12)
        ax.set_ylabel(f'{pct}% quantile of $D_{{KL}}$', fontsize=11)
        ax.set_title(f'One-sample, $k={k}$, {pct}% quantile', fontsize=12)
        ax.legend(fontsize=9, loc='upper right')

        # Bottom row: two-sample
        ax = axes[1, col_idx]
        df_ts = fig1_data['two_sample'][alpha]
        ax.plot(df_ts['n'], df_ts['empirical'], 'k-o', lw=2.5, ms=6, label='Empirical (MC)')
        ax.plot(df_ts['n'], df_ts['asymptotic'], 'b--^', lw=2, ms=6, label=r'Asymptotic $\chi^2$')
        ax.plot(df_ts['n'], df_ts['starred3'], 'g-.', marker='*', lw=1.5, ms=7,
                label=r'$\widetilde{M}^{3,*}$ (heuristic)')
        ax.plot(df_ts['n'], df_ts['starred2'], 'limegreen', ls=':', marker='v', lw=1.5, ms=5,
                label=r'$\widetilde{M}^{2,*}$ (heuristic)')
        ax.set_xscale('log')
        ax.set_xlabel('$n$', fontsize=12)
        ax.set_ylabel(f'{pct}% quantile of $D_{{KL}}$', fontsize=11)
        ax.set_title(f'Two-sample ($m=n$), $k={k}$, {pct}% quantile', fontsize=12)
        ax.legend(fontsize=9, loc='upper right')

    plt.suptitle(
        f'Figure 1: Quantile vs Sample Size $n$ ($k={k}$, uniform $p$)',
        fontsize=14, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figures', 'exp5_figure1_quantiles_vs_n.png'), dpi=130)
    plt.close()
    print(f"  Saved Figure 1 to results/figures/exp5_figure1_quantiles_vs_n.png")


def plot_figure2(fig2_data: dict) -> None:
    """Create 2x2 panel Figure 2 style: quantiles vs k."""
    n = fig2_data['n']

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    alphas = [0.75, 0.95]

    for col_idx, alpha in enumerate(alphas):
        pct = int(alpha * 100)

        # Top row: one-sample
        ax = axes[0, col_idx]
        df_os = fig2_data['one_sample'][alpha]
        ax.plot(df_os['k'], df_os['empirical'], 'k-o', lw=2.5, ms=6, label='Empirical (MC)')
        ax.plot(df_os['k'], df_os['asymptotic'], 'b--^', lw=2, ms=6, label=r'Asymptotic $\chi^2$')
        ax.plot(df_os['k'], df_os['sanov1'], 'purple', ls=':', marker='s', lw=1.5, ms=5, label='Sanov $U_{S1}$')
        ax.plot(df_os['k'], df_os['agrawal3'], 'g', ls='-.', marker='D', lw=1.5, ms=5, label='Agrawal $M^3$')
        ax.plot(df_os['k'], df_os['agrawal2'], 'limegreen', ls='--', marker='v', lw=1.5, ms=5, label='Agrawal $M^2$')
        m_valid = df_os[df_os['mardia_valid'] == True]
        if len(m_valid) > 0:
            ax.plot(m_valid['k'], m_valid['mardia'], 'brown', ls='--', marker='*', lw=1.5, ms=7, label='Mardia')
        ax.set_xlabel('$k$', fontsize=12)
        ax.set_ylabel(f'{pct}% quantile of $D_{{KL}}$', fontsize=11)
        ax.set_title(f'One-sample, $n={n}$, {pct}% quantile', fontsize=12)
        ax.legend(fontsize=9)

        # Bottom row: two-sample
        ax = axes[1, col_idx]
        df_ts = fig2_data['two_sample'][alpha]
        ax.plot(df_ts['k'], df_ts['empirical'], 'k-o', lw=2.5, ms=6, label='Empirical (MC)')
        ax.plot(df_ts['k'], df_ts['asymptotic'], 'b--^', lw=2, ms=6, label=r'Asymptotic $\chi^2$')
        ax.plot(df_ts['k'], df_ts['starred3'], 'g-.', marker='*', lw=1.5, ms=7,
                label=r'$\widetilde{M}^{3,*}$')
        ax.plot(df_ts['k'], df_ts['starred2'], 'limegreen', ls=':', marker='v', lw=1.5, ms=5,
                label=r'$\widetilde{M}^{2,*}$')
        ax.set_xlabel('$k$', fontsize=12)
        ax.set_ylabel(f'{pct}% quantile of $D_{{KL}}$', fontsize=11)
        ax.set_title(f'Two-sample ($m=n={n}$), $k \\leq 8$, {pct}% quantile', fontsize=12)
        ax.legend(fontsize=9)

    plt.suptitle(
        f'Figure 2: Quantile vs Alphabet Size $k$ ($n={n}$, uniform $p$)',
        fontsize=14, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figures', 'exp5_figure2_quantiles_vs_k.png'), dpi=130)
    plt.close()
    print(f"  Saved Figure 2 to results/figures/exp5_figure2_quantiles_vs_k.png")


def compute_summary_table(fig1_data: dict, fig2_data: dict) -> pd.DataFrame:
    """Compute discrepancy table for all methods."""
    records = []

    for alpha in CONFIG['alpha_levels']:
        # One-sample varying n
        df = fig1_data['one_sample'][alpha]
        for _, row in df.iterrows():
            base = row['empirical']
            for method in ['asymptotic', 'sanov1', 'agrawal3', 'agrawal2']:
                val = row[method]
                if not np.isnan(val) and not np.isnan(base):
                    records.append({
                        'setting': 'one_sample_vary_n',
                        'grid_variable': 'n',
                        'grid_value': row['n'],
                        'alpha': alpha,
                        'method': method,
                        'quantile_estimate': val,
                        'empirical': base,
                        'gap': val - base,
                        'relative_gap': (val - base) / base if base > 0 else np.nan,
                        'valid': True,
                    })

        # Two-sample varying n
        df = fig1_data['two_sample'][alpha]
        for _, row in df.iterrows():
            base = row['empirical']
            for method in ['asymptotic', 'starred3', 'starred2']:
                val = row[method]
                if not np.isnan(val) and not np.isnan(base):
                    records.append({
                        'setting': 'two_sample_vary_n',
                        'grid_variable': 'n',
                        'grid_value': row['n'],
                        'alpha': alpha,
                        'method': method,
                        'quantile_estimate': val,
                        'empirical': base,
                        'gap': val - base,
                        'relative_gap': (val - base) / base if base > 0 else np.nan,
                        'valid': True,
                    })

    return pd.DataFrame(records)


def main():
    print("=== Experiment 5: Figure-style Replication Study ===")
    print(f"Config: R={CONFIG['R']}, seed={CONFIG['seed']}")
    print(f"n_grid: {CONFIG['n_grid']}")
    print(f"k_grid (one-sample): {CONFIG['k_grid_one_sample']}")
    print(f"k_grid (two-sample, k<=8): {CONFIG['k_grid_two_sample']}")

    # Build Figure 1 data
    print("\n[1/3] Building Figure 1 data (quantiles vs n, k=4)...")
    fig1_data = build_fig1_data()

    # Build Figure 2 data
    print("\n[2/3] Building Figure 2 data (quantiles vs k, n=100)...")
    fig2_data = build_fig2_data()

    # Plot
    print("\n[3/3] Generating figures...")
    plot_figure1(fig1_data)
    plot_figure2(fig2_data)

    # Summary table
    summary = compute_summary_table(fig1_data, fig2_data)

    # Print median absolute gaps per method
    print("\n=== Method Performance Summary (median |gap| from empirical) ===")
    summary_agg = summary.groupby(['setting', 'alpha', 'method'])['gap'].agg(
        ['median', 'max', 'mean']
    ).reset_index()
    print(summary_agg.to_string(index=False))

    # Qualitative checks
    print("\n=== Qualitative Checks ===")
    for alpha in CONFIG['alpha_levels']:
        df_os = fig1_data['one_sample'][alpha]
        asym_gap = np.nanmedian(np.abs(df_os['asymptotic'].values - df_os['empirical'].values))
        ag3_gap = np.nanmedian(np.abs(df_os['agrawal3'].values - df_os['empirical'].values))
        s1_gap = np.nanmedian(np.abs(df_os['sanov1'].values - df_os['empirical'].values))
        print(f"  One-sample alpha={alpha}: median|gap| asymptotic={asym_gap:.6f}, "
              f"agrawal3={ag3_gap:.6f}, sanov1={s1_gap:.6f}")
        print(f"  -> Asymptotic closest: {asym_gap < ag3_gap and asym_gap < s1_gap}")
        print(f"  -> Agrawal tighter than Sanov: {ag3_gap < s1_gap}")

    # Save
    summary.to_csv(os.path.join(RESULTS_DIR, 'exp5_summary_table.csv'), index=False)

    # Also save individual DataFrames as CSV
    for alpha in CONFIG['alpha_levels']:
        fig1_data['one_sample'][alpha].to_csv(
            os.path.join(RESULTS_DIR, f'exp5_fig1_one_sample_alpha{alpha}.csv'), index=False
        )
        fig1_data['two_sample'][alpha].to_csv(
            os.path.join(RESULTS_DIR, f'exp5_fig1_two_sample_alpha{alpha}.csv'), index=False
        )
        fig2_data['one_sample'][alpha].to_csv(
            os.path.join(RESULTS_DIR, f'exp5_fig2_one_sample_alpha{alpha}.csv'), index=False
        )
        fig2_data['two_sample'][alpha].to_csv(
            os.path.join(RESULTS_DIR, f'exp5_fig2_two_sample_alpha{alpha}.csv'), index=False
        )

    print("\n=== Experiment 5 Complete ===")
    print(f"Figures saved in {RESULTS_DIR}/figures/")

    return fig1_data, fig2_data, summary


if __name__ == '__main__':
    main()
