"""One-sample concentration bounds for empirical KL divergence.

Implements Sanov (1,2), Mardia, and Agrawal (M1, M2, M3) tail bounds for
P(D_KL(p_hat_n || p) >= x).

Custom -- Context7 found no library equivalent for these specific concentration bounds.
"""

import numpy as np
from scipy import special, optimize, stats
from typing import Optional, Tuple
import warnings


def sanov_bound_1(x: float, n: int, k: int) -> float:
    """Sanov upper tail bound (multinomial coefficient form).

    U_S1(x) = C(n+k-1, k-1) * exp(-n*x)

    Uses log-space for numerical stability.

    Parameters
    ----------
    x : float
        KL divergence threshold (>= 0).
    n : int
        Sample size.
    k : int
        Alphabet size.

    Returns
    -------
    float
        Upper bound on P(D_KL(p_hat || p) >= x).
    """
    if x < 0:
        return 1.0
    # log C(n+k-1, k-1) = gammaln(n+k) - gammaln(n+1) - gammaln(k)
    log_bound = (
        special.gammaln(n + k)
        - special.gammaln(n + 1)
        - special.gammaln(k)
        - n * x
    )
    return min(1.0, float(np.exp(log_bound)))


def sanov_bound_2(x: float, n: int, k: int) -> float:
    """Simpler Sanov upper tail bound.

    U_S2(x) = (n+1)^k * exp(-n*x)

    Parameters
    ----------
    x : float
    n : int
    k : int

    Returns
    -------
    float
    """
    if x < 0:
        return 1.0
    log_bound = k * np.log(n + 1) - n * x
    return min(1.0, float(np.exp(log_bound)))


def mardia_validity(n: int, k: int) -> bool:
    """Check whether the Mardia bound is valid for given (n, k).

    Validity condition: 3 <= k <= 2 + sqrt(n * e^3 / (2 * pi))

    Parameters
    ----------
    n : int
    k : int

    Returns
    -------
    bool
    """
    if k < 3:
        return False
    upper_k = 2.0 + np.sqrt(n * np.exp(3.0) / (2.0 * np.pi))
    return k <= upper_k


def mardia_bound(x: float, n: int, k: int) -> Tuple[float, bool]:
    """Mardia upper tail bound for KL divergence.

    U_M(x) = (6*e^2 / pi^(3/2)) * (n*e^3 / (2*pi*k))^(k/2) * exp(-n*x)

    Only valid when 3 <= k <= 2 + sqrt(n*e^3/(2*pi)).

    Parameters
    ----------
    x : float
    n : int
    k : int

    Returns
    -------
    Tuple[float, bool]
        (bound_value, is_valid)
    """
    if not mardia_validity(n, k):
        return (np.nan, False)
    if x < 0:
        return (1.0, True)

    log_prefactor = np.log(6.0) + 2.0 - 1.5 * np.log(np.pi)
    log_bracket = (k / 2.0) * (np.log(n) + 3.0 - np.log(2.0 * np.pi) - np.log(k))
    log_bound = log_prefactor + log_bracket - n * x
    return (min(1.0, float(np.exp(log_bound))), True)


def agrawal_bound_3(x: float, n: int, k: int) -> float:
    """Agrawal M^3 upper tail bound (simplest form).

    U_A3(x) = exp(-n*x) * (e*n*x / (k-1))^(k-1), valid for x > (k-1)/n.

    log U_A3 = -n*x + (k-1)*log(e*n*x/(k-1))
              = -n*x + (k-1)*(1 + log(n*x/(k-1)))

    Parameters
    ----------
    x : float
    n : int
    k : int

    Returns
    -------
    float
        Bound value (nan if x <= (k-1)/n).
    """
    threshold = (k - 1.0) / n
    if x <= threshold:
        return np.nan  # Agrawal validity condition not met
    log_bound = -n * x + (k - 1) * (1.0 + np.log(n * x / (k - 1)))
    return min(1.0, float(np.exp(log_bound)))


def _log_agrawal_sum_m2(n: int, k: int, x: float) -> float:
    """Compute log of the sum term in M^2 for a single (n, k, x) configuration.

    M^2 uses: exp(-n*x) * (sum_{j=0}^n [n!*e / (n^j * (n-j)!)] * (1-(k-1)/(n*x))^j)^(k-1)

    We compute the inner sum for one factor (to the (k-1) power).
    """
    threshold = (k - 1.0) / n
    if x <= threshold:
        return np.nan

    ratio = 1.0 - (k - 1.0) / (n * x)  # This is (1 - (k-1)/(nx))
    if ratio <= 0:
        return np.nan

    # Compute log-terms for each j in [0, n]
    # log term_j = log(n!) - j*log(n) - log((n-j)!) + log(e) + j*log(ratio)
    #            = gammaln(n+1) - j*log(n) - gammaln(n-j+1) + 1 + j*log(ratio)
    log_n_fact = special.gammaln(n + 1)
    j_vals = np.arange(0, n + 1)
    log_terms = (
        log_n_fact
        - j_vals * np.log(n)
        - special.gammaln(n - j_vals + 1)
        + 1.0
        + j_vals * np.log(ratio)
    )
    # Use log-sum-exp for numerical stability
    log_sum = special.logsumexp(log_terms)
    return log_sum


def agrawal_bound_2(x: float, n: int, k: int) -> float:
    """Agrawal M^2 upper tail bound.

    U_A2(x) = exp(-n*x) * (sum_{j=0}^n [n!*e/(n^j*(n-j)!)] * (1-(k-1)/(n*x))^j)^(k-1)

    Valid for x > (k-1)/n.

    Parameters
    ----------
    x : float
    n : int
    k : int

    Returns
    -------
    float
    """
    threshold = (k - 1.0) / n
    if x <= threshold:
        return np.nan

    log_sum = _log_agrawal_sum_m2(n, k, x)
    if np.isnan(log_sum):
        return np.nan

    log_bound = -n * x + (k - 1) * log_sum
    return min(1.0, float(np.exp(log_bound)))


def _agrawal_sum_m1(t: float, n: int) -> float:
    """Compute the inner sum for M^1 at a given t.

    sum_{j=0}^n [n! / (n^(2j) * (n-j)!)] * t^j

    Returns the sum value.
    """
    log_n_fact = special.gammaln(n + 1)
    j_vals = np.arange(0, n + 1)
    log_terms = (
        log_n_fact
        - 2 * j_vals * np.log(max(n, 1))
        - special.gammaln(n - j_vals + 1)
        + j_vals * np.log(t) if t > 0 else np.zeros(n + 1)
    )
    # Handle t=0 case
    if t <= 0:
        return 1.0  # Only j=0 term survives: n!/(1 * n!) * 0^0 = 1
    log_sum = special.logsumexp(log_terms)
    return np.exp(log_sum)


def agrawal_bound_1(x: float, n: int, k: int) -> float:
    """Agrawal M^1 upper tail bound (tightest, requires optimization).

    U_A1(x) = inf_{t in [0,n)} exp(-t*x) * (sum_{j=0}^n [n!/(n^(2j)*(n-j)!)] t^j)^(k-1)

    Valid for x > (k-1)/n.

    Parameters
    ----------
    x : float
    n : int
    k : int

    Returns
    -------
    float
    """
    threshold = (k - 1.0) / n
    if x <= threshold:
        return np.nan

    def objective(t: float) -> float:
        s = _agrawal_sum_m1(t, n)
        if s <= 0:
            return np.inf
        log_val = -t * x + (k - 1) * np.log(s)
        return float(np.exp(log_val))

    # Search over t in [0, n) using scipy minimize_scalar
    try:
        result = optimize.minimize_scalar(
            objective,
            bounds=(0, n - 1e-6),
            method='bounded',
            options={'xatol': 1e-6}
        )
        val = result.fun
    except Exception:
        val = objective(0.0)

    return min(1.0, float(val))


def invert_tail_bound(
    bound_func,
    alpha: float,
    n: int,
    k: int,
    x_min: float = 1e-8,
    x_max: float = 50.0,
    tol: float = 1e-6,
) -> float:
    """Invert a tail bound to obtain a conservative alpha-quantile.

    Finds inf{x: U(x) <= 1 - alpha} by binary search.

    Parameters
    ----------
    bound_func : callable
        Function (x, n, k) -> float giving P(D_KL >= x) upper bound.
    alpha : float
        Quantile level.
    n, k : int
        Parameters.
    x_min, x_max : float
        Search range.
    tol : float
        Tolerance for root finding.

    Returns
    -------
    float
        Conservative quantile estimate, or np.nan if inversion fails.
    """
    target = 1.0 - alpha  # We want U(x) <= 1-alpha

    def f(x: float) -> float:
        val = bound_func(x, n, k)
        if np.isnan(val):
            return np.nan
        return val - target

    # Check if the bound is always above target in range
    val_at_min = f(x_min)
    val_at_max = f(x_max)

    if np.isnan(val_at_min) or np.isnan(val_at_max):
        # Try to find a valid range
        for x_try in np.linspace(x_min, x_max, 50):
            v = bound_func(x_try, n, k)
            if not np.isnan(v):
                if v <= target:
                    return x_try
        return np.nan

    if val_at_max > 0:
        # Bound never reaches target in range; return x_max as lower bound
        return np.nan

    if val_at_min <= 0:
        return x_min  # Bound is already below target at x_min

    try:
        root = optimize.brentq(f, x_min, x_max, xtol=tol)
        return float(root)
    except Exception:
        return np.nan


def compute_all_bounds_quantile(
    n: int, k: int, alpha: float, p: Optional[np.ndarray] = None
) -> dict:
    """Compute conservative quantiles from all tail bounds.

    Parameters
    ----------
    n : int
    k : int
    alpha : float
        Quantile level.
    p : np.ndarray, optional
        True probability (used for Agrawal validity threshold with x > (k-1)/n).

    Returns
    -------
    dict with keys: sanov1, sanov2, mardia, agrawal1, agrawal2, agrawal3, asymptotic
    """
    # Asymptotic chi2 quantile for D_KL (unscaled: divide by 2n)
    chi2_q = stats.chi2.ppf(alpha, df=k - 1) / (2.0 * n)

    threshold = (k - 1.0) / n  # Agrawal validity threshold
    x_min_agrawal = threshold + 1e-8

    def s1(x, n, k): return sanov_bound_1(x, n, k)
    def s2(x, n, k): return sanov_bound_2(x, n, k)
    def m(x, n, k): return mardia_bound(x, n, k)[0] if mardia_validity(n, k) else np.nan
    def a3(x, n, k): return agrawal_bound_3(x, n, k)
    def a2(x, n, k): return agrawal_bound_2(x, n, k)
    def a1(x, n, k): return agrawal_bound_1(x, n, k)

    # Adjust x_min for Agrawal
    q_s1 = invert_tail_bound(s1, alpha, n, k)
    q_s2 = invert_tail_bound(s2, alpha, n, k)
    q_m = invert_tail_bound(m, alpha, n, k) if mardia_validity(n, k) else np.nan
    q_a3 = invert_tail_bound(a3, alpha, n, k, x_min=x_min_agrawal)
    q_a2 = invert_tail_bound(a2, alpha, n, k, x_min=x_min_agrawal)
    q_a1 = invert_tail_bound(a1, alpha, n, k, x_min=x_min_agrawal)

    return {
        'sanov1': q_s1,
        'sanov2': q_s2,
        'mardia': q_m,
        'agrawal1': q_a1,
        'agrawal2': q_a2,
        'agrawal3': q_a3,
        'asymptotic': chi2_q,
        'mardia_valid': mardia_validity(n, k),
        'n': n,
        'k': k,
        'alpha': alpha,
    }
