"""Two-sample concentration bounds for empirical KL divergence.

Implements the Laplace-regularized theorem-based bounds and heuristic starred
variants for P(D_KL(p_hat_n || q_hat_m) >= x).

Custom -- Context7 found no library equivalent (paper Theorem 3 methodology).
"""

import numpy as np
from scipy import special, optimize, stats
from typing import Optional, Tuple
import warnings


def regularized_q_hat(counts_m: np.ndarray, m: int, k: int) -> np.ndarray:
    """Compute Laplace-regularized empirical distribution.

    q_bar_{m,i} = (1 + m * q_hat_{m,i}) / (m + k)
                = (1 + counts_m_i) / (m + k)

    Guarantees all coordinates are strictly positive.

    Parameters
    ----------
    counts_m : np.ndarray
        Count vector of size k from second sample.
    m : int
        Second sample size.
    k : int
        Alphabet size.

    Returns
    -------
    np.ndarray
        Laplace-smoothed reference distribution, shape (k,).
    """
    return (1.0 + counts_m) / (m + k)


def beta_km(k: int, m: int) -> float:
    """Compute beta_{k,m} = 2*(m + k).

    Parameters
    ----------
    k : int
    m : int

    Returns
    -------
    float
    """
    return 2.0 * (m + k)


def zeta_km(k: int, m: int, p: np.ndarray) -> float:
    """Compute zeta_{k,m} = -(1/(m+k)) * sum_i log(k * p_i).

    Under uniform p_i = 1/k: k*p_i = 1 so log(k*p_i) = 0 => zeta_{k,m} = 0.

    Parameters
    ----------
    k : int
    m : int
    p : np.ndarray
        True probability vector.

    Returns
    -------
    float
    """
    return -np.sum(np.log(k * p)) / (m + k)


def sigma_mnx(
    m: int, n: int, x: float, p: np.ndarray, k: int,
    beta: Optional[float] = None, zeta: Optional[float] = None
) -> float:
    """Compute sigma_{m,n,x} used in the two-sample theorem-based bounds.

    sigma = (n+m+k)/2 - beta*(k-1)/(x - beta*zeta)
            - sqrt(beta^2*(k-1)^2 / (x - beta*zeta)^2 + (m+k-n)^2/4)

    Parameters
    ----------
    m, n : int
        Sample sizes.
    x : float
        KL divergence threshold.
    p : np.ndarray
        True probability vector.
    k : int
        Alphabet size.
    beta, zeta : float, optional
        Override beta and zeta (used for starred heuristic versions).

    Returns
    -------
    float
        sigma value, or nan if conditions are not met.
    """
    if beta is None:
        beta = beta_km(k, m)
    if zeta is None:
        zeta = zeta_km(k, m, p)

    denom = x - beta * zeta
    if denom <= 0:
        return np.nan

    term1 = (n + m + k) / 2.0
    term2 = beta * (k - 1) / denom
    term3 = np.sqrt(beta ** 2 * (k - 1) ** 2 / denom ** 2 + (m + k - n) ** 2 / 4.0)
    return term1 - term2 - term3


def theorem_condition_check(
    x: float, n: int, m: int, k: int,
    beta: Optional[float] = None, zeta: Optional[float] = None,
    p: Optional[np.ndarray] = None
) -> bool:
    """Check whether theorem conditions hold for given parameters.

    Condition: x >= beta_{k,m} * (k-1) * (m+n) / (m*n)

    Parameters
    ----------
    x : float
    n, m, k : int
    beta, zeta : float, optional
    p : np.ndarray, optional

    Returns
    -------
    bool
    """
    if beta is None:
        beta = beta_km(k, m)
    if zeta is None and p is not None:
        zeta = zeta_km(k, m, p)
    threshold = beta * (k - 1) * (m + n) / (m * n)
    return x >= threshold


def theorem_bound_3(
    x: float, n: int, m: int, k: int, p: np.ndarray
) -> float:
    """Theorem-based M_tilde^3 two-sample bound (theorem-regularized).

    Uses effective sample size sigma_{m,n,x} in the M^3 Agrawal formula:
    bound = exp(-sigma*x) * (e*sigma*x/(k-1))^(k-1)

    Parameters
    ----------
    x, n, m, k, p : see sigma_mnx.

    Returns
    -------
    float
    """
    if not theorem_condition_check(x, n, m, k, p=p):
        return np.nan

    threshold = (k - 1.0) / n  # Agrawal-type validity
    if x <= threshold:
        return np.nan

    sigma = sigma_mnx(m, n, x, p, k)
    if np.isnan(sigma) or sigma <= 0:
        return np.nan

    sigma_x_ratio = sigma * x / (k - 1)
    if sigma_x_ratio <= 0:
        return np.nan

    log_bound = -sigma * x + (k - 1) * (1.0 + np.log(sigma_x_ratio))
    return min(1.0, float(np.exp(log_bound)))


def theorem_bound_2(
    x: float, n: int, m: int, k: int, p: np.ndarray
) -> float:
    """Theorem-based M_tilde^2 two-sample bound (theorem-regularized).

    Uses effective sample size sigma in the M^2 Agrawal formula.

    Parameters
    ----------
    x, n, m, k, p : see sigma_mnx.

    Returns
    -------
    float
    """
    if not theorem_condition_check(x, n, m, k, p=p):
        return np.nan

    threshold = (k - 1.0) / n
    if x <= threshold:
        return np.nan

    sigma = sigma_mnx(m, n, x, p, k)
    if np.isnan(sigma) or sigma <= 0:
        return np.nan

    # Use the M2 sum formula with effective sample size ceil(sigma)
    n_eff = max(1, int(np.round(sigma)))
    ratio = 1.0 - (k - 1.0) / (sigma * x)
    if ratio <= 0:
        return np.nan

    log_n_fact = special.gammaln(n_eff + 1)
    j_vals = np.arange(0, n_eff + 1)
    log_terms = (
        log_n_fact
        - j_vals * np.log(max(n_eff, 1))
        - special.gammaln(n_eff - j_vals + 1)
        + 1.0
        + j_vals * np.log(ratio)
    )
    log_sum = special.logsumexp(log_terms)
    log_bound = -sigma * x + (k - 1) * log_sum
    return min(1.0, float(np.exp(log_bound)))


def theorem_bound_1(
    x: float, n: int, m: int, k: int, p: np.ndarray
) -> float:
    """Theorem-based M_tilde^1 two-sample bound (theorem-regularized, tightest).

    Minimizes over t in [0, sigma) in the M^1 Agrawal formula.

    Parameters
    ----------
    x, n, m, k, p : see sigma_mnx.

    Returns
    -------
    float
    """
    if not theorem_condition_check(x, n, m, k, p=p):
        return np.nan

    threshold = (k - 1.0) / n
    if x <= threshold:
        return np.nan

    sigma = sigma_mnx(m, n, x, p, k)
    if np.isnan(sigma) or sigma <= 0:
        return np.nan

    n_eff = max(1, int(np.round(sigma)))

    def objective(t: float) -> float:
        if t <= 0:
            return 1.0
        log_n_fact = special.gammaln(n_eff + 1)
        j_vals = np.arange(0, n_eff + 1)
        log_terms = (
            log_n_fact
            - 2 * j_vals * np.log(max(n_eff, 1))
            - special.gammaln(n_eff - j_vals + 1)
            + j_vals * np.log(t)
        )
        log_sum = special.logsumexp(log_terms)
        log_val = -t * x + (k - 1) * log_sum
        return float(np.exp(log_val))

    try:
        result = optimize.minimize_scalar(
            objective,
            bounds=(0.0, max(sigma - 1e-6, 1e-6)),
            method='bounded',
            options={'xatol': 1e-6}
        )
        return min(1.0, float(result.fun))
    except Exception:
        return np.nan


def starred_sigma(m: int, n: int, x: float, k: int) -> float:
    """Compute sigma with starred (heuristic) substitution: beta=1, zeta=0.

    sigma* = (n+m+k)/2 - (k-1)/x - sqrt((k-1)^2/x^2 + (m+k-n)^2/4)

    Parameters
    ----------
    m, n : int
    x : float
    k : int

    Returns
    -------
    float
    """
    if x <= 0:
        return np.nan
    term1 = (n + m + k) / 2.0
    term2 = (k - 1) / x
    term3 = np.sqrt((k - 1) ** 2 / x ** 2 + (m + k - n) ** 2 / 4.0)
    return term1 - term2 - term3


def starred_bound_3(
    x: float, n: int, m: int, k: int
) -> float:
    """Heuristic starred M_tilde^{3,*} bound with beta=1, zeta=0.

    Uses sigma* instead of sigma in the M^3 formula.
    Not theorem-proved; heuristic simplification.

    Parameters
    ----------
    x, n, m, k : see starred_sigma.

    Returns
    -------
    float
    """
    threshold = (k - 1.0) / n
    if x <= threshold:
        return np.nan

    sigma = starred_sigma(m, n, x, k)
    if np.isnan(sigma) or sigma <= 0:
        return np.nan

    sigma_x_ratio = sigma * x / (k - 1)
    if sigma_x_ratio <= 0:
        return np.nan

    log_bound = -sigma * x + (k - 1) * (1.0 + np.log(sigma_x_ratio))
    return min(1.0, float(np.exp(log_bound)))


def starred_bound_2(
    x: float, n: int, m: int, k: int
) -> float:
    """Heuristic starred M_tilde^{2,*} bound with beta=1, zeta=0.

    Uses sigma* instead of sigma in the M^2 formula.
    Not theorem-proved; heuristic simplification.

    Parameters
    ----------
    x, n, m, k : see starred_sigma.

    Returns
    -------
    float
    """
    threshold = (k - 1.0) / n
    if x <= threshold:
        return np.nan

    sigma = starred_sigma(m, n, x, k)
    if np.isnan(sigma) or sigma <= 0:
        return np.nan

    ratio = 1.0 - (k - 1.0) / (sigma * x)
    if ratio <= 0:
        return np.nan

    n_eff = max(1, int(np.round(sigma)))
    log_n_fact = special.gammaln(n_eff + 1)
    j_vals = np.arange(0, n_eff + 1)
    log_terms = (
        log_n_fact
        - j_vals * np.log(max(n_eff, 1))
        - special.gammaln(n_eff - j_vals + 1)
        + 1.0
        + j_vals * np.log(ratio)
    )
    log_sum = special.logsumexp(log_terms)
    log_bound = -sigma * x + (k - 1) * log_sum
    return min(1.0, float(np.exp(log_bound)))


def invert_tail_bound_two_sample(
    bound_func,
    alpha: float,
    n: int,
    m: int,
    k: int,
    p: Optional[np.ndarray] = None,
    x_min: float = 1e-6,
    x_max: float = 20.0,
) -> float:
    """Invert a two-sample tail bound to obtain a conservative alpha-quantile.

    Finds inf{x: U(x) <= 1 - alpha}.

    Parameters
    ----------
    bound_func : callable (x, n, m, k, [p]) -> float
    alpha : float
    n, m, k : int
    p : np.ndarray, optional
    x_min, x_max : float

    Returns
    -------
    float
    """
    target = 1.0 - alpha

    def f(x: float) -> float:
        if p is not None:
            try:
                val = bound_func(x, n, m, k, p)
            except TypeError:
                val = bound_func(x, n, m, k)
        else:
            val = bound_func(x, n, m, k)
        if np.isnan(val):
            return np.nan
        return val - target

    # Grid search to find bracketing interval
    x_grid = np.linspace(x_min, x_max, 200)
    f_vals = np.array([f(xg) for xg in x_grid])
    valid = ~np.isnan(f_vals)

    if not valid.any():
        return np.nan

    # Find transition from positive to non-positive
    for i in range(len(x_grid) - 1):
        if valid[i] and valid[i+1] and f_vals[i] > 0 and f_vals[i+1] <= 0:
            try:
                root = optimize.brentq(lambda x: f(x), x_grid[i], x_grid[i+1])
                return float(root)
            except Exception:
                return float(x_grid[i+1])

    # If bound is always below target
    for i, v in enumerate(f_vals):
        if valid[i] and v <= 0:
            return float(x_grid[i])

    return np.nan
