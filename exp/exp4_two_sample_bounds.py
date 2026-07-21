"""Experiment 4: Two-sample concentration bounds with Laplace regularization.

Implements and compares theorem-based bounds (M̃¹, M̃², M̃³) and heuristic
starred variants (M̃^{2,*}, M̃^{3,*}) for two-sample empirical KL divergence.

Key features:
- Laplace-regularized empirical reference distribution q̄_{m,i}
- Theorem parameters β_{k,m}, ζ_{k,m}, σ_{m,n,x}
- Heuristic starred simplification: β → 1, ζ → 0
- Comparison to empirical Monte Carlo quantiles

Simulation: uniform p, m=n, k<=8 for varying-k, 10,000 MC reps.
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from stat_kl.two_sample import simulate_two_sample
from stat_kl.two_sample_bounds import (
    regularized_q_hat,
    beta_km,
    zeta_km,
    sigma_mnx,
    starred_sigma,
    theorem_bound_3,
    theorem_bound_2,
    starred_bound_3,
    starred_bound_2,
    invert_tail_bound_two_sample,
    theorem_condition_check,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, 'figures'), exist_ok=True)

CONFIG = {
    'R': 10000,
    'seed': 42,
    'alpha_levels': [0.75, 0.95],
    'n_grid': [20, 30, 50, 75, 100, 150, 200, 300, 500],
    'k_fixed': 4,
    'n_fixed': 100,
    'k_grid': [2, 3, 4, 5, 6, 7, 8],  # k <= 8 per paper
}


def check_theorem_parameters(k: int = 4, m: int = 100, p: np.ndarray = None) -> dict:
    """Display theorem parameter values for a given configuration."""
    if p is None:
        p = np.ones(k) / k
    beta = beta_km(k, m)
    zeta = zeta_km(k, m, p)
    return {
        'k': k,
        'm': m,
        'beta_km': beta,
        'zeta_km': zeta,
        'note': 'zeta=0 under uniform p (since k*p_i=1 for all i)',
    }


def compute_starred_bound_quantile(
    n: int, m: int, k: int, alpha: float, bound_name: str
) -> float:
    """Invert the starred two-sample bound to get a conservative quantile."""
    if bound_name == 'starred3':
        def bfunc(x, n, m, k): return starred_bound_3(x, n, m, k)
    elif bound_name == 'starred2':
        def bfunc(x, n, m, k): return starred_bound_2(x, n, m, k)
    else:
        raise ValueError(f"Unknown bound: {bound_name}")

    # The bound is on D_KL (unscaled); invert to get unscaled quantile
    threshold = (k - 1) / n + 1e-8
    return invert_tail_bound_two_sample(
        bfunc, alpha, n, m, k, x_min=threshold, x_max=20.0
    )


def compute_theorem_bound_quantile(
    n: int, m: int, k: int, alpha: float, bound_name: str, p: np.ndarray
) -> float:
    """Invert the theorem-based two-sample bound."""
    if bound_name == 'theorem3':
        def bfunc(x, n, m, k, p): return theorem_bound_3(x, n, m, k, p)
    elif bound_name == 'theorem2':
        def bfunc(x, n, m, k, p): return theorem_bound_2(x, n, m, k, p)
    else:
        raise ValueError(f"Unknown bound: {bound_name}")

    threshold = (k - 1) / n + 1e-8
    return invert_tail_bound_two_sample(
        bfunc, alpha, n, m, k, p=p, x_min=threshold, x_max=20.0
    )


def run_varying_n_experiment() -> pd.DataFrame:
    """Two-sample bounds: vary n at fixed k=4."""
    k = CONFIG['k_fixed']
    records = []

    for n in CONFIG['n_grid']:
        p = np.ones(k) / k
        sim = simulate_two_sample(k=k, n=n, m=n, p=p, R=CONFIG['R'], seed=CONFIG['seed'])
        inf_rate = sim['inf_rate']

        for alpha in CONFIG['alpha_levels']:
            S_nm = sim['S_nm']
            finite_S = S_nm[np.isfinite(S_nm)]
            if len(finite_S) == 0:
                empirical_q = np.nan
            else:
                # Empirical quantile of UNSCALED D_KL = S_nm / (2nm/(n+m))
                scale = 2.0 * n * n / (2 * n)  # = n when m=n
                kl_vals = finite_S / scale
                empirical_q = float(np.quantile(kl_vals, alpha))

            chi2_q = stats.chi2.ppf(alpha, df=k - 1) / (2.0 * n)  # asymptotic unscaled

            # Starred bounds
            q_s3 = compute_starred_bound_quantile(n, n, k, alpha, 'starred3')
            q_s2 = compute_starred_bound_quantile(n, n, k, alpha, 'starred2')

            # Theorem bounds (potentially very conservative due to large beta)
            q_t3 = compute_theorem_bound_quantile(n, n, k, alpha, 'theorem3', p)
            q_t2 = compute_theorem_bound_quantile(n, n, k, alpha, 'theorem2', p)

            records.append({
                'experiment': 'varying_n',
                'k': k,
                'n': n,
                'm': n,
                'alpha': alpha,
                'empirical': empirical_q,
                'asymptotic': chi2_q,
                'starred3': q_s3,
                'starred2': q_s2,
                'theorem3': q_t3,
                'theorem2': q_t2,
                'inf_rate': inf_rate,
            })

    return pd.DataFrame(records)


def run_varying_k_experiment() -> pd.DataFrame:
    """Two-sample bounds: vary k at fixed n=100, k<=8."""
    n = CONFIG['n_fixed']
    records = []

    for k in CONFIG['k_grid']:
        p = np.ones(k) / k
        sim = simulate_two_sample(k=k, n=n, m=n, p=p, R=CONFIG['R'], seed=CONFIG['seed'])
        inf_rate = sim['inf_rate']

        for alpha in CONFIG['alpha_levels']:
            S_nm = sim['S_nm']
            finite_S = S_nm[np.isfinite(S_nm)]
            if len(finite_S) == 0:
                empirical_q = np.nan
            else:
                scale = float(n)  # 2nm/(n+m) = n when m=n
                kl_vals = finite_S / scale
                empirical_q = float(np.quantile(kl_vals, alpha))

            chi2_q = stats.chi2.ppf(alpha, df=k - 1) / (2.0 * n)

            q_s3 = compute_starred_bound_quantile(n, n, k, alpha, 'starred3')
            q_s2 = compute_starred_bound_quantile(n, n, k, alpha, 'starred2')

            records.append({
                'experiment': 'varying_k',
                'k': k,
                'n': n,
                'm': n,
                'alpha': alpha,
                'empirical': empirical_q,
                'asymptotic': chi2_q,
                'starred3': q_s3,
                'starred2': q_s2,
                'inf_rate': inf_rate,
            })

    return pd.DataFrame(records)


def analyze_theorem_parameters() -> pd.DataFrame:
    """Display theorem parameter analysis for different (k, m) configurations."""
    records = []
    for k in [2, 4, 6, 8]:
        for m in [50, 100, 200]:
            p = np.ones(k) / k
            params = check_theorem_parameters(k=k, m=m, p=p)
            # Theorem condition threshold at n=m
            n = m
            threshold = params['beta_km'] * (k - 1) * (m + n) / (m * n)
            params['theorem_threshold_x'] = threshold
            records.append(params)
    return pd.DataFrame(records)


def verify_starred_ordering(n: int = 100, k: int = 4) -> bool:
    """Verify M̃^{2,*} <= M̃^{3,*} on a grid."""
    threshold = (k - 1) / n
    x_grid = np.linspace(threshold + 0.01, 2.0, 50)

    violations = 0
    for x in x_grid:
        s2 = starred_bound_2(x, n, n, k)
        s3 = starred_bound_3(x, n, n, k)
        if np.isnan(s2) or np.isnan(s3):
            continue
        if not (s2 <= s3 + 1e-8):
            violations += 1

    print(f"  Starred ordering M̃^{{2,*}} <= M̃^{{3,*}} (n={n}, k={k}): {violations} violations")
    return violations == 0


def plot_bounds_varying_n(df: pd.DataFrame) -> None:
    """Plot two-sample starred bound quantiles vs n."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, alpha in zip(axes, [0.75, 0.95]):
        sub = df[(df['experiment'] == 'varying_n') & (df['alpha'] == alpha)].sort_values('n')
        ax.plot(sub['n'], sub['empirical'], 'ko-', lw=2, label='Empirical (MC)')
        ax.plot(sub['n'], sub['asymptotic'], 'b^--', lw=2, label=r'Asymptotic $\chi^2$')
        ax.plot(sub['n'], sub['starred3'], 'g*-', lw=1.5, label=r'$\widetilde{M}^{3,*}$ (starred)')
        ax.plot(sub['n'], sub['starred2'], 'gv--', lw=1.5, label=r'$\widetilde{M}^{2,*}$ (starred)')
        ax.set_xlabel('$n$', fontsize=12)
        ax.set_ylabel(f'{int(alpha*100)}% quantile of $D_{{KL}}$', fontsize=11)
        ax.set_title(f'Two-sample bounds, $k=4$, $m=n$, {int(alpha*100)}%', fontsize=11)
        ax.legend(fontsize=9)
        ax.set_xscale('log')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figures', 'exp4_bounds_varying_n.png'), dpi=120)
    plt.close()


def plot_bounds_varying_k(df: pd.DataFrame) -> None:
    """Plot two-sample starred bound quantiles vs k."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, alpha in zip(axes, [0.75, 0.95]):
        sub = df[(df['experiment'] == 'varying_k') & (df['alpha'] == alpha)].sort_values('k')
        ax.plot(sub['k'], sub['empirical'], 'ko-', lw=2, label='Empirical (MC)')
        ax.plot(sub['k'], sub['asymptotic'], 'b^--', lw=2, label=r'Asymptotic $\chi^2$')
        ax.plot(sub['k'], sub['starred3'], 'g*-', lw=1.5, label=r'$\widetilde{M}^{3,*}$')
        ax.plot(sub['k'], sub['starred2'], 'gv--', lw=1.5, label=r'$\widetilde{M}^{2,*}$')
        ax.set_xlabel('$k$', fontsize=12)
        ax.set_ylabel(f'{int(alpha*100)}% quantile of $D_{{KL}}$', fontsize=11)
        ax.set_title(f'Two-sample bounds, $n=m=100$, {int(alpha*100)}%', fontsize=11)
        ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figures', 'exp4_bounds_varying_k.png'), dpi=120)
    plt.close()


def plot_starred_bound_functions(n: int = 100, k: int = 4) -> None:
    """Plot the starred tail bound functions M̃^{2,*} and M̃^{3,*} vs x."""
    threshold = (k - 1) / n
    x_grid = np.linspace(threshold + 0.001, 0.5, 200)

    s2_vals = np.array([starred_bound_2(x, n, n, k) for x in x_grid])
    s3_vals = np.array([starred_bound_3(x, n, n, k) for x in x_grid])

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.semilogy(x_grid, s3_vals, 'g-', lw=2.5, label=r'$\widetilde{M}^{3,*}$')
    ax.semilogy(x_grid, s2_vals, 'g--', lw=2.0, label=r'$\widetilde{M}^{2,*}$')
    ax.axhline(y=0.05, color='red', ls=':', lw=1.5, label='$1-\\alpha=0.05$')
    ax.axhline(y=0.25, color='orange', ls=':', lw=1.5, label='$1-\\alpha=0.25$')
    ax.set_xlabel('$x$ (KL divergence threshold)', fontsize=12)
    ax.set_ylabel('Upper tail bound', fontsize=12)
    ax.set_title(f'Two-sample starred bound functions, $k={k}$, $n=m={n}$', fontsize=12)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'figures', 'exp4_starred_bound_functions.png'), dpi=120)
    plt.close()


def main():
    print("=== Experiment 4: Two-sample Concentration Bounds ===")

    # 1. Theorem parameter analysis
    print("\n[1/4] Analyzing theorem parameters...")
    df_params = analyze_theorem_parameters()
    print(df_params[['k', 'm', 'beta_km', 'zeta_km', 'theorem_threshold_x']].to_string(index=False))
    print("  Note: Large beta_km makes theorem-based bounds potentially very conservative.")

    # 2. Verify starred ordering
    print("\n[2/4] Verifying starred bound ordering...")
    for n_test, k_test in [(100, 4), (50, 4), (100, 6)]:
        verify_starred_ordering(n=n_test, k=k_test)

    # 3. Experiments
    print("\n[3/4] Running varying-n experiment (k=4)...")
    df_vn = run_varying_n_experiment()
    sub95 = df_vn[df_vn['alpha'] == 0.95].sort_values('n')
    print(sub95[['n', 'empirical', 'asymptotic', 'starred3', 'starred2', 'inf_rate']].to_string(index=False))

    print("\nRunning varying-k experiment (n=m=100, k<=8)...")
    df_vk = run_varying_k_experiment()
    sub95k = df_vk[df_vk['alpha'] == 0.95].sort_values('k')
    print(sub95k[['k', 'empirical', 'asymptotic', 'starred3', 'starred2', 'inf_rate']].to_string(index=False))

    # 4. Plots
    print("\n[4/4] Generating plots...")
    df_vn['experiment'] = 'varying_n'
    df_vk['experiment'] = 'varying_k'
    plot_bounds_varying_n(df_vn)
    plot_bounds_varying_k(df_vk)
    plot_starred_bound_functions(n=100, k=4)

    # Save
    df_combined = pd.concat([df_vn, df_vk], ignore_index=True)
    df_combined.to_csv(os.path.join(RESULTS_DIR, 'exp4_two_sample_bounds.csv'), index=False)

    print("\n=== Experiment 4 Complete ===")
    return df_combined


if __name__ == '__main__':
    main()
