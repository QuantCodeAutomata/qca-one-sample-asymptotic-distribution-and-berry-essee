"""One-sample empirical KL divergence: asymptotic theory and Berry-Esseen bounds.

Implements the one-sample statistics and finite-sample bracket from:
  2n D_KL(p_hat || p) -> chi2(k-1) as n -> infinity.

Custom -- Context7 found no library equivalent for Berry-Esseen cubic correction (paper methodology).
"""

import numpy as np
import pandas as pd
from scipy import stats, special, optimize
from typing import Tuple, Optional


def empirical_probabilities(counts: np.ndarray) -> np.ndarray:
    """Convert multinomial count vector to empirical probability vector.

    Parameters
    ----------
    counts : np.ndarray, shape (k,)
        Non-negative integer counts summing to n.

    Returns
    -------
    np.ndarray, shape (k,)
        Empirical probabilities summing to 1.
    """
    n = counts.sum()
    assert n > 0, "Total count must be positive."
    p_hat = counts / n
    assert abs(p_hat.sum() - 1.0) < 1e-10, "Empirical probabilities must sum to 1."
    return p_hat


def kl_divergence_one_sample(p_hat: np.ndarray, p: np.ndarray) -> float:
    """Compute D_KL(p_hat || p) with the convention 0*log(0/q) = 0.

    Parameters
    ----------
    p_hat : np.ndarray
        Empirical probability vector (>= 0, sums to 1).
    p : np.ndarray
        True probability vector (> 0, sums to 1).

    Returns
    -------
    float
        KL divergence value, >= 0.
    """
    p_hat = np.asarray(p_hat, dtype=float)
    p = np.asarray(p, dtype=float)
    assert np.all(p > 0), "True probabilities p must be strictly positive."
    # Use masked computation: 0*log(0/q) = 0 by convention
    mask = p_hat > 0
    kl = np.sum(p_hat[mask] * np.log(p_hat[mask] / p[mask]))
    assert kl >= -1e-10, f"KL divergence must be non-negative, got {kl}."
    return max(kl, 0.0)


def scaled_one_sample_stat(counts: np.ndarray, p: np.ndarray) -> float:
    """Compute the scaled one-sample statistic S_n = 2n D_KL(p_hat || p).

    Asymptotically distributed as chi2(k-1) under the true distribution p.

    Parameters
    ----------
    counts : np.ndarray, shape (k,)
        Multinomial count vector with total n.
    p : np.ndarray, shape (k,)
        True probability vector.

    Returns
    -------
    float
        Scaled statistic S_n >= 0.
    """
    n = counts.sum()
    p_hat = empirical_probabilities(counts)
    kl = kl_divergence_one_sample(p_hat, p)
    return 2.0 * n * kl


def theta_stat_one_sample(counts: np.ndarray, p: np.ndarray) -> float:
    """Compute the quadratic approximation statistic Theta = sum_i n*(p_hat_i - p_i)^2 / p_i.

    This is a second-order approximation to 2n D_KL(p_hat || p).

    Parameters
    ----------
    counts : np.ndarray, shape (k,)
        Multinomial count vector.
    p : np.ndarray, shape (k,)
        True probability vector.

    Returns
    -------
    float
        Quadratic approximation value.
    """
    n = counts.sum()
    p_hat = empirical_probabilities(counts)
    return float(np.sum(n * (p_hat - p) ** 2 / p))


def berry_esseen_error(n: int, p: np.ndarray) -> float:
    """Compute the explicit Berry-Esseen error term E_{n,k}.

    Formula: E_{n,k} = (42*(k-1)^(1/4) + 16) * sum_i (1-p_i)^(3/2) / (n*p_i)^(1/2)

    This bounds the CDF deviation from chi2(k-1) for the scaled KL statistic.
    Custom -- Context7 found no library equivalent (paper Berry-Esseen formula).

    Parameters
    ----------
    n : int
        Sample size.
    p : np.ndarray
        True probability vector.

    Returns
    -------
    float
        Berry-Esseen error bound E_{n,k}.
    """
    k = len(p)
    # Constant factor: (42*(k-1)^(1/4) + 16)
    constant = 42.0 * (k - 1) ** 0.25 + 16.0
    # Sum term: sum_i (1-p_i)^(3/2) / sqrt(n * p_i)
    sum_term = np.sum((1.0 - p) ** 1.5 / np.sqrt(n * p))
    return constant * sum_term


def solve_cubic_kappa(x: float, mu_n: float, direction: str) -> float:
    """Solve the cubic equation for Berry-Esseen correction kappa_up or kappa_down.

    For kappa_up: z - z^(3/2)/sqrt(mu*n) = x
      Substituting y = sqrt(z): -1/sqrt(mu*n) * y^3 + y^2 - x = 0
      i.e., a*y^3 + y^2 - x = 0 with a = -1/sqrt(mu*n)

    For kappa_down: z + z^(3/2)/sqrt(mu*n) = x
      Substituting y = sqrt(z): +1/sqrt(mu*n) * y^3 + y^2 - x = 0
      i.e., a*y^3 + y^2 - x = 0 with a = +1/sqrt(mu*n)

    Returns the smallest positive real root y, then kappa = y^2.
    If no positive real root exists, returns +infinity.

    Custom -- Context7 found no library equivalent (paper cubic correction).

    Parameters
    ----------
    x : float
        The target value (x-axis point for CDF bracket).
    mu_n : float
        Product mu * n where mu = min_i p_i.
    direction : str
        'up' for kappa_up, 'down' for kappa_down.

    Returns
    -------
    float
        kappa value (= y^2 for smallest positive root y), or np.inf.
    """
    if x <= 0:
        return 0.0 if direction == 'down' else 0.0

    sqrt_mun = np.sqrt(mu_n)

    if direction == 'up':
        # a*y^3 + y^2 - x = 0 with a = -1/sqrt(mu*n)
        a = -1.0 / sqrt_mun
    else:  # 'down'
        # a*y^3 + y^2 - x = 0 with a = +1/sqrt(mu*n)
        a = 1.0 / sqrt_mun

    # Polynomial coefficients: a*y^3 + 1*y^2 + 0*y - x = 0
    coeffs = [a, 1.0, 0.0, -x]
    roots = np.roots(coeffs)  # Using numpy's polynomial root finder

    # Extract real positive roots
    real_roots = []
    for r in roots:
        if np.isreal(r) or abs(r.imag) < 1e-10:
            y_real = r.real
            if y_real > 1e-14:
                real_roots.append(y_real)

    if not real_roots:
        return np.inf

    y_min = min(real_roots)
    return y_min ** 2


def kappa_up(x: float, p: np.ndarray, n: int) -> float:
    """Compute kappa^up_{n,k}(x) for the Berry-Esseen CDF bracket.

    kappa_up solves z - z^(3/2)/sqrt(mu*n) = x.
    Satisfies kappa_up(x) >= x.

    Parameters
    ----------
    x : float
    p : np.ndarray
    n : int

    Returns
    -------
    float
    """
    mu = np.min(p)
    return solve_cubic_kappa(x, mu * n, 'up')


def kappa_down(x: float, p: np.ndarray, n: int) -> float:
    """Compute kappa^down_{n,k}(x) for the Berry-Esseen CDF bracket.

    kappa_down solves z + z^(3/2)/sqrt(mu*n) = x.
    Satisfies kappa_down(x) <= x.

    Parameters
    ----------
    x : float
    p : np.ndarray
    n : int

    Returns
    -------
    float
    """
    mu = np.min(p)
    return solve_cubic_kappa(x, mu * n, 'down')


def cdf_bracket_one_sample(
    x_grid: np.ndarray, p: np.ndarray, n: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the one-sample Berry-Esseen CDF bracket for S_n = 2n D_KL(p_hat||p).

    lower(x) = F_chi2_{k-1}(kappa_down(x)) - E_{n,k}
    upper(x) = F_chi2_{k-1}(kappa_up(x)) + E_{n,k}

    Parameters
    ----------
    x_grid : np.ndarray
        Grid of x values at which to evaluate the bracket.
    p : np.ndarray
        True probability vector.
    n : int
        Sample size.

    Returns
    -------
    Tuple of (lower, upper, chi2_cdf) arrays, all clipped to [0, 1].
    """
    k = len(p)
    df = k - 1
    E = berry_esseen_error(n, p)

    chi2_cdf = np.array([stats.chi2.cdf(x, df=df) for x in x_grid])
    lower_arr = np.zeros(len(x_grid))
    upper_arr = np.zeros(len(x_grid))

    for i, x in enumerate(x_grid):
        kd = kappa_down(x, p, n)
        ku = kappa_up(x, p, n)

        if np.isinf(kd):
            lower_val = 1.0
        else:
            lower_val = stats.chi2.cdf(kd, df=df)

        if np.isinf(ku):
            upper_val = 1.0
        else:
            upper_val = stats.chi2.cdf(ku, df=df)

        lower_arr[i] = max(0.0, lower_val - E)
        upper_arr[i] = min(1.0, upper_val + E)

    return lower_arr, upper_arr, chi2_cdf


def simulate_one_sample(
    k: int,
    n: int,
    p: np.ndarray,
    R: int = 10000,
    seed: Optional[int] = 42,
) -> dict:
    """Run one-sample Monte Carlo simulation for empirical KL divergence.

    Generates R independent Multinomial(n, p) samples and computes:
    - S_n = 2n D_KL(p_hat || p)
    - Theta = sum_i n*(p_hat_i - p_i)^2 / p_i

    Parameters
    ----------
    k : int
        Alphabet size.
    n : int
        Sample size per replication.
    p : np.ndarray
        True probability vector, shape (k,).
    R : int
        Number of Monte Carlo replications.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    dict with keys:
        'S_n': array of scaled KL statistics
        'Theta': array of quadratic approximation statistics
        'E_nk': Berry-Esseen error term
        'empirical_quantiles': dict of quantile levels to empirical quantile values
    """
    rng = np.random.default_rng(seed)
    p = np.asarray(p, dtype=float)
    assert abs(p.sum() - 1.0) < 1e-10
    assert np.all(p > 0)

    # Simulate R count vectors: shape (R, k)
    counts_all = rng.multinomial(n, p, size=R)

    S_n_arr = np.zeros(R)
    Theta_arr = np.zeros(R)

    for r in range(R):
        counts = counts_all[r]
        S_n_arr[r] = scaled_one_sample_stat(counts, p)
        Theta_arr[r] = theta_stat_one_sample(counts, p)

    E_nk = berry_esseen_error(n, p)
    df = k - 1
    quantile_levels = [0.5, 0.75, 0.90, 0.95, 0.99]
    empirical_q = {alpha: float(np.quantile(S_n_arr, alpha)) for alpha in quantile_levels}
    chi2_q = {alpha: float(stats.chi2.ppf(alpha, df=df)) for alpha in quantile_levels}

    return {
        'S_n': S_n_arr,
        'Theta': Theta_arr,
        'E_nk': E_nk,
        'empirical_quantiles': empirical_q,
        'chi2_quantiles': chi2_q,
        'k': k,
        'n': n,
        'p': p,
        'R': R,
    }
