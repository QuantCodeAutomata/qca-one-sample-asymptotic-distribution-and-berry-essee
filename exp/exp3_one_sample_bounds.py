"""Experiment 3: One-sample finite-sample concentration bounds.

Compares Sanov (1,2), Mardia, and Agrawal (M1, M2, M3) tail bounds to
empirical MC quantiles and asymptotic chi-square quantiles.

Simulation: uniform p, k=4 varying n, n=100 varying k, 10,000 MC reps.
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from stat_kl.one_sample import simulate_one_sample
from stat_kl.one_sample_bounds import (
    sanov_bound_1,
    sanov_bound_2,
    mardia_bound,
    mardia_validity,
    agrawal_bound_1,
    agrawal_bound_2,
    agrawal_bound_3,
    invert_tail_bound,
    compute_all_bounds_quantile,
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
    'k_grid': [2, 3, 4, 5, 6, 7, 8, 10, 12],
}


def compute_bound_quantiles_for_config(n: int, k: int, alpha: float) -> dict:
    """Compute all bound-derived quantiles for a single (n, k, alpha) config."""
    # Bounds are for D_KL (unscaled); empirical quantile is also unscaled
    result = compute_all_bounds_quantile(n=n, k=k, alpha=alpha)
    return result


def run_varying_n_experiment() -> pd.DataFrame:
    """One-sample bounds: vary n at fixed k=4."""
    k = CONFIG['k_fixed']
    records = []

    for n in CONFIG['n_grid']:
        p = np.ones(k) / k
        sim = simulate_one_sample(k=k, n=n, p=p, R=CONFIG['R'], seed=CONFIG['seed'])

        for alpha in CONFIG['alpha_levels']:
            # Empirical quantile of UNSCALED D_KL = S_n / (2n)
            S_n = sim['S_n']
            kl_vals = S_n / (2.0 * n)
            empirical_q = float(np.quantile(kl_vals, alpha))

            # Bound-derived quantiles
            bounds = compute_bound_quantiles_for_config(n, k, alpha)

            records.append({
                'experiment': 'varying_n',
                'k': k,
                'n': n,
                'alpha': alpha,
                'empirical': empirical_q,
                'asymptotic': bounds['asymptotic'],
                'sanov1': bounds['sanov1'],
                'sanov2': bounds['sanov2'],
                'mardia': bounds['mardia'],
                'mardia_valid': bounds['mardia_valid'],
                'agrawal1': bounds['agrawal1'],
                'agrawal2': bounds['agrawal2'],
                'agrawal3': bounds['agrawal3'],
            })

    return pd.DataFrame(records)


def run_varying_k_experiment() -> pd.DataFrame:
    """One-sample bounds: vary k at fixed n=100."""
    n = CONFIG['n_fixed']
    records = []

    for k in CONFIG['k_grid']:
        p = np.ones(k) / k
        sim = simulate_one_sample(k=k, n=n, p=p, R=CONFIG['R'], seed=CONFIG['seed'])

        for alpha in CONFIG['alpha_levels']:
            S_n = sim['S_n']
            kl_vals = S_n / (2.0 * n)
            empirical_q = float(np.quantile(kl_vals, alpha))

            bounds = compute_bound_quantiles_for_config(n, k, alpha)

            records.append({
                'experiment': 'varying_k',
                'k': k,
                'n': n,
                'alpha': alpha,
                'empirical': empirical_q,
                'asymptotic': bounds['asymptotic'],
                'sanov1': bounds['sanov1'],
                'sanov2': bounds['sanov2'],
                'mardia': bounds['mardia'],
                'mardia_valid': bounds['mardia_valid'],
                'agrawal1': bounds['agrawal1'],
                'agrawal2': bounds['agrawal2'],
                'agrawal3': bounds['agrawal3'],
            })

    return pd.DataFrame(records)


def verify_agrawal_ordering(n: int = 100, k: int = 4) -> bool:
    """Verify M^1 <= M^2 <= M^3 on a grid of x values."""
    threshold = (k - 1) / n
    x_grid = np.linspace(threshold + 0.01, 1.0, 50)

    violations = 0
    for x in x_grid:
        a1 = agrawal_bound_1(x, n, k)
        a2 = agrawal_bound_2(x, n, k)
        a3 = agrawal_bound_3(x, n, k)
        if np.isnan(a1) or np.isnan(a2) or np.isnan(a3):
            continue
        if not (a1 <= a2 + 1e-8):
            violations += 1
        if not (a2 <= a3 + 1e-8):
            violations += 1

    print(f"  Agrawal ordering check (n={n}, k={k}): {violations} violations out of {len(x_grid)} points")
    return violations == 0


def plot_bounds_varying_n(df: pd.DataFrame) -> None:
    """Plot bound-derived quantiles vs n (Fig-1 style) for one-sample."""
    methods = {
        'empirical': ('Empirical (MC)', 'k', 'o-', 2.5),
        'asymptotic': (r'Asymptotic $\chi^2$', 'blue', '^--', 2.0),
        'sanov1': ('Sanov-1', 'purple', 's:', 1.5),
        'agrawal3': ('Agrawal $M^3$', 'green', 'D-.', 1.5),
        'agrawal2': ('Agrawal $M^2$', 'limegreen', 'v-.', 1.5),
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, alpha in zip(axes, [0.75, 0.95]):
        sub = df[(df['experiment'] == 'varying_n') & (df['alpha'] == alpha)].sort_values('n')
        for col, (label, color, style, lw) in methods.items():
            vals = sub[col].values
            if col == 'mardia':
                # Only plot where valid
                valid_mask = sub['mardia_valid'].values
                n_vals = sub['n'].values
                valid_n = n_vals[valid_mask]
                valid_q = vals[valid_mask]
                if len(valid_n) > 0:
                    ax.plot(valid_n, valid_q, color='brown', marker='*',
                            ls='--', lw=1.5, label='Mardia')
            else:
                ax.plot(sub['n'], vals, color=color, marker=style[0],
                        ls=style[1:], lw=lw, label=label)
        ax.set_xlabel('$n$', fontsize=12)
        ax.set_ylabel(f'{int(alpha*100)}% quantile of $D_{{KL}}$', fontsize=11)
        ax.set_title(f'One-sample bounds, $k=4$, {int(alpha*100)}% quantile', fontsize=11)
        ax.legend(fontsize=9)
        ax.set_xscale('log')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figures', 'exp3_bounds_varying_n.png'), dpi=120)
    plt.close()


def plot_bounds_varying_k(df: pd.DataFrame) -> None:
    """Plot bound-derived quantiles vs k (Fig-2 style) for one-sample."""
    methods = {
        'empirical': ('Empirical (MC)', 'k', 'o-', 2.5),
        'asymptotic': (r'Asymptotic $\chi^2$', 'blue', '^--', 2.0),
        'sanov1': ('Sanov-1', 'purple', 's:', 1.5),
        'agrawal3': ('Agrawal $M^3$', 'green', 'D-.', 1.5),
        'agrawal2': ('Agrawal $M^2$', 'limegreen', 'v-.', 1.5),
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, alpha in zip(axes, [0.75, 0.95]):
        sub = df[(df['experiment'] == 'varying_k') & (df['alpha'] == alpha)].sort_values('k')
        for col, (label, color, style, lw) in methods.items():
            vals = sub[col].values
            ax.plot(sub['k'], vals, color=color, marker=style[0],
                    ls=style[1:], lw=lw, label=label)
        # Mardia
        m_sub = sub[sub['mardia_valid']]
        if len(m_sub) > 0:
            ax.plot(m_sub['k'], m_sub['mardia'], color='brown', marker='*',
                    ls='--', lw=1.5, label='Mardia')
        ax.set_xlabel('$k$', fontsize=12)
        ax.set_ylabel(f'{int(alpha*100)}% quantile of $D_{{KL}}$', fontsize=11)
        ax.set_title(f'One-sample bounds, $n=100$, {int(alpha*100)}% quantile', fontsize=11)
        ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figures', 'exp3_bounds_varying_k.png'), dpi=120)
    plt.close()


def plot_tail_bounds_vs_x(n: int = 100, k: int = 4) -> None:
    """Plot the tail bound functions U(x) vs x for one configuration."""
    threshold = (k - 1) / n
    x_grid = np.linspace(threshold + 0.001, 1.0, 200)

    s1_vals = np.array([sanov_bound_1(x, n, k) for x in x_grid])
    s2_vals = np.array([sanov_bound_2(x, n, k) for x in x_grid])
    a3_vals = np.array([agrawal_bound_3(x, n, k) for x in x_grid])
    a2_vals = np.array([agrawal_bound_2(x, n, k) for x in x_grid])
    m_vals = np.array([mardia_bound(x, n, k)[0] for x in x_grid])

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.semilogy(x_grid, s1_vals, 'purple', ls=':', lw=2, label='Sanov $U_{S1}$')
    ax.semilogy(x_grid, s2_vals, 'violet', ls='--', lw=2, label='Sanov $U_{S2}$')
    if mardia_validity(n, k):
        ax.semilogy(x_grid, m_vals, 'brown', ls='-.', lw=2, label='Mardia $U_M$')
    ax.semilogy(x_grid, a3_vals, 'green', ls='-', lw=2, label='Agrawal $M^3$')
    ax.semilogy(x_grid, a2_vals, 'limegreen', ls='--', lw=1.5, label='Agrawal $M^2$')
    ax.axhline(y=0.05, color='red', ls=':', lw=1.5, label='$1-\\alpha=0.05$')
    ax.axhline(y=0.25, color='orange', ls=':', lw=1.5, label='$1-\\alpha=0.25$')
    ax.set_xlabel('$x$ (KL divergence threshold)', fontsize=12)
    ax.set_ylabel('Upper tail bound $U(x)$', fontsize=12)
    ax.set_title(f'Concentration bound functions, $k={k}$, $n={n}$', fontsize=12)
    ax.legend(fontsize=10)
    ax.set_ylim(1e-10, 2.0)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figures', 'exp3_tail_bound_functions.png'), dpi=120)
    plt.close()


def main():
    print("=== Experiment 3: One-sample Concentration Bounds ===")

    # Verify Agrawal ordering
    print("\n[1/4] Verifying Agrawal ordering M^1 <= M^2 <= M^3...")
    for n_test, k_test in [(100, 4), (50, 6), (200, 3)]:
        verify_agrawal_ordering(n=n_test, k=k_test)

    # Run varying-n
    print("\n[2/4] Running varying-n experiment (k=4)...")
    df_vn = run_varying_n_experiment()
    sub95 = df_vn[df_vn['alpha'] == 0.95].sort_values('n')
    print(sub95[['n', 'empirical', 'asymptotic', 'agrawal3', 'sanov1']].to_string(index=False))

    # Run varying-k
    print("\n[3/4] Running varying-k experiment (n=100)...")
    df_vk = run_varying_k_experiment()
    sub95k = df_vk[df_vk['alpha'] == 0.95].sort_values('k')
    print(sub95k[['k', 'empirical', 'asymptotic', 'agrawal3', 'sanov1', 'mardia_valid']].to_string(index=False))

    # Plot
    print("\n[4/4] Generating plots...")
    df_vn['experiment'] = 'varying_n'
    df_vk['experiment'] = 'varying_k'
    plot_bounds_varying_n(df_vn)
    plot_bounds_varying_k(df_vk)
    plot_tail_bounds_vs_x(n=100, k=4)

    # Summary: check all bounds are conservative (bound >= empirical)
    print("\n[Summary] Checking bounds are conservative (bound >= empirical quantile):")
    for alpha in CONFIG['alpha_levels']:
        sub = df_vn[df_vn['alpha'] == alpha]
        for method in ['sanov1', 'sanov2', 'agrawal3', 'agrawal2']:
            vals = sub[method].values
            emp = sub['empirical'].values
            valid = ~np.isnan(vals)
            conservative = np.all(vals[valid] >= emp[valid] - 1e-8)
            print(f"  alpha={alpha}, {method}: conservative={conservative}")

    # Save
    df_combined = pd.concat([df_vn, df_vk], ignore_index=True)
    df_combined.to_csv(os.path.join(RESULTS_DIR, 'exp3_bounds_quantiles.csv'), index=False)

    print("\n=== Experiment 3 Complete ===")
    return df_combined


if __name__ == '__main__':
    main()
