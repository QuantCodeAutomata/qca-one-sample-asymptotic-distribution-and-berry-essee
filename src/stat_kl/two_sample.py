"""Two-sample empirical KL divergence: asymptotic theory and simulation.

Implements two-sample statistics for D_KL(p_hat_n || q_hat_m) under the null p = q.
Custom -- Context7 found no library equivalent for two-sample KL asymptotic theory.
"""

import numpy as np
from scipy import stats
from typing import Optional, Tuple


def kl_divergence_two_sample(p_hat: np.ndarray, q_hat: np.ndarray) -> float:
    """Compute D_KL(p_hat || q_hat) for two empirical distributions.

    Convention:
    - 0 * log(0 / q) = 0 (by continuity)
    - p_i > 0, q_i = 0 => +infinity

    Parameters
    ----------
    p_hat : np.ndarray
        Empirical distribution from first sample.
    q_hat : np.ndarray
        Empirical distribution from second sample.

    Returns
    -------
    float
        KL divergence value, >= 0 or +inf.
    """
    p_hat = np.asarray(p_hat, dtype=float)
    q_hat = np.asarray(q_hat, dtype=float)

    kl = 0.0
    for pi, qi in zip(p_hat, q_hat):
        if pi == 0.0:
            continue  # 0 * log(0/q) = 0
        if qi == 0.0:
            return np.inf  # positive mass over zero denominator
        kl += pi * np.log(pi / qi)

    return max(kl, 0.0)


def scaled_two_sample_stat(
    counts_n: np.ndarray, counts_m: np.ndarray, n: int, m: int
) -> float:
    """Compute the scaled two-sample statistic S_{n,m} = 2nm/(n+m) D_KL(p_hat || q_hat).

    Asymptotically chi2(k-1) under the null p = q.

    Parameters
    ----------
    counts_n : np.ndarray
        Count vector from first sample of size n.
    counts_m : np.ndarray
        Count vector from second sample of size m.
    n, m : int
        Sample sizes.

    Returns
    -------
    float
        Scaled two-sample statistic.
    """
    p_hat = counts_n / n
    q_hat = counts_m / m
    kl = kl_divergence_two_sample(p_hat, q_hat)
    scale = 2.0 * n * m / (n + m)
    return scale * kl


def theta_hat_stat_two_sample(
    counts_n: np.ndarray, counts_m: np.ndarray, n: int, m: int, p: np.ndarray
) -> float:
    """Compute the two-sample quadratic approximation statistic.

    Theta_hat = nm/(n+m) * sum_i (p_hat_i - q_hat_i)^2 / p_i

    Note: denominator uses TRUE p_i (not empirical), so always finite.

    Parameters
    ----------
    counts_n, counts_m : np.ndarray
        Count vectors.
    n, m : int
        Sample sizes.
    p : np.ndarray
        True probability vector.

    Returns
    -------
    float
        Quadratic approximation value.
    """
    p_hat = counts_n / n
    q_hat = counts_m / m
    scale = n * m / (n + m)
    return float(scale * np.sum((p_hat - q_hat) ** 2 / p))


def berry_esseen_bound_two_sample(
    n: int, m: int, p: np.ndarray
) -> float:
    """Compute the Berry-Esseen bound for the two-sample quadratic approximation.

    |P(Theta_hat <= x) - F_chi2_{k-1}(x)| <= ((n^2 + m^2) / ((nm)^(1/2) * (n+m))) * E_{n+m,k}

    where E_{n+m,k} is the one-sample Berry-Esseen error with sample size n+m.

    Parameters
    ----------
    n, m : int
        Sample sizes.
    p : np.ndarray
        True probability vector.

    Returns
    -------
    float
        Berry-Esseen bound value.
    """
    from .one_sample import berry_esseen_error
    k = len(p)
    E_total = berry_esseen_error(n + m, p)
    prefactor = (n ** 2 + m ** 2) / (np.sqrt(n * m) * (n + m))
    return prefactor * E_total


def asymptotic_quantile_two_sample(
    alpha: float, k: int, n: int, m: int
) -> float:
    """Compute asymptotic quantile for the unscaled two-sample KL statistic.

    D_KL(p_hat_n || q_hat_m) is asymptotically chi2(k-1) / (2nm/(n+m)).
    So quantile = chi2_{k-1}(alpha) * (n+m) / (2nm).

    Parameters
    ----------
    alpha : float
        Quantile level in (0, 1).
    k : int
        Alphabet size.
    n, m : int
        Sample sizes.

    Returns
    -------
    float
        Asymptotic quantile of D_KL(p_hat_n || q_hat_m).
    """
    chi2_q = stats.chi2.ppf(alpha, df=k - 1)
    return chi2_q * (n + m) / (2.0 * n * m)


def simulate_two_sample(
    k: int,
    n: int,
    m: int,
    p: np.ndarray,
    R: int = 10000,
    seed: Optional[int] = 42,
) -> dict:
    """Run two-sample Monte Carlo simulation.

    Parameters
    ----------
    k : int
        Alphabet size.
    n, m : int
        Sample sizes for first and second samples.
    p : np.ndarray
        Common true probability vector.
    R : int
        Monte Carlo replications.
    seed : int, optional
        Random seed.

    Returns
    -------
    dict with simulation results.
    """
    rng = np.random.default_rng(seed)
    p = np.asarray(p, dtype=float)
    assert abs(p.sum() - 1.0) < 1e-10
    assert np.all(p > 0)

    counts_n_all = rng.multinomial(n, p, size=R)
    counts_m_all = rng.multinomial(m, p, size=R)

    S_nm_arr = np.zeros(R)
    Theta_arr = np.zeros(R)
    inf_count = 0

    for r in range(R):
        cn = counts_n_all[r]
        cm = counts_m_all[r]
        s = scaled_two_sample_stat(cn, cm, n, m)
        S_nm_arr[r] = s
        if np.isinf(s):
            inf_count += 1
        Theta_arr[r] = theta_hat_stat_two_sample(cn, cm, n, m, p)

    finite_mask = np.isfinite(S_nm_arr)
    df = k - 1
    quantile_levels = [0.5, 0.75, 0.90, 0.95, 0.99]

    # Empirical quantiles using only finite values
    empirical_q = {}
    for alpha in quantile_levels:
        if finite_mask.sum() > 0:
            empirical_q[alpha] = float(np.quantile(S_nm_arr[finite_mask], alpha))
        else:
            empirical_q[alpha] = np.inf

    chi2_q = {alpha: float(stats.chi2.ppf(alpha, df=df)) for alpha in quantile_levels}
    be_bound = berry_esseen_bound_two_sample(n, m, p)

    return {
        'S_nm': S_nm_arr,
        'Theta': Theta_arr,
        'empirical_quantiles': empirical_q,
        'chi2_quantiles': chi2_q,
        'be_bound': be_bound,
        'inf_rate': inf_count / R,
        'k': k,
        'n': n,
        'm': m,
        'p': p,
        'R': R,
    }
