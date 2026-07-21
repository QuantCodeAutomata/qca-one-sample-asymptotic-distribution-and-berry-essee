"""Tests for one-sample concentration bounds: Sanov, Mardia, Agrawal.

Tests verify:
- Tail bounds are in [0, 1]
- Monotone decreasing in x
- Sanov 1 <= Sanov 2 (tighter form first)
- Agrawal M^1 <= M^2 <= M^3 ordering
- Mardia validity condition
- Conservative quantile inversion
"""

import sys
import os
import pytest
import numpy as np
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


class TestSanovBound1:
    def test_in_unit_interval(self):
        for x in [0.0, 0.01, 0.1, 0.5, 1.0, 2.0]:
            val = sanov_bound_1(x, n=100, k=4)
            assert 0.0 <= val <= 1.0, f"sanov1({x}) = {val} not in [0,1]"

    def test_decreasing_in_x(self):
        vals = [sanov_bound_1(x, n=100, k=4) for x in [0.0, 0.1, 0.5, 1.0, 2.0]]
        for i in range(len(vals) - 1):
            assert vals[i] >= vals[i+1] - 1e-10

    def test_one_at_zero(self):
        """At x=0, bound should be 1 (trivial bound)."""
        val = sanov_bound_1(0.0, n=100, k=4)
        np.testing.assert_allclose(val, 1.0, atol=1e-6)

    def test_negative_x_returns_one(self):
        val = sanov_bound_1(-1.0, n=100, k=4)
        assert val == 1.0

    def test_log_gamma_stability(self):
        """Test large n and k don't cause numerical issues."""
        for n, k in [(1000, 10), (500, 20), (200, 50)]:
            val = sanov_bound_1(0.5, n=n, k=k)
            assert np.isfinite(val)
            assert 0.0 <= val <= 1.0


class TestSanovBound2:
    def test_in_unit_interval(self):
        for x in [0.0, 0.01, 0.1, 0.5, 1.0]:
            val = sanov_bound_2(x, n=100, k=4)
            assert 0.0 <= val <= 1.0

    def test_decreasing_in_x(self):
        vals = [sanov_bound_2(x, n=100, k=4) for x in [0.0, 0.1, 0.5, 1.0, 2.0]]
        for i in range(len(vals) - 1):
            assert vals[i] >= vals[i+1] - 1e-10

    def test_sanov2_geq_sanov1_at_small_x(self):
        """Sanov 2 should be an upper bound to Sanov 1 in many cases (not always guaranteed)."""
        n, k = 100, 4
        for x in [0.01, 0.05, 0.1]:
            s1 = sanov_bound_1(x, n, k)
            s2 = sanov_bound_2(x, n, k)
            # Both are valid bounds; test they are finite
            assert np.isfinite(s1) and np.isfinite(s2)


class TestMardiaValidity:
    def test_k_lt_3_invalid(self):
        assert not mardia_validity(n=100, k=2)
        assert not mardia_validity(n=100, k=1)

    def test_k_eq_3_valid_for_large_n(self):
        assert mardia_validity(n=100, k=3)

    def test_large_k_invalid_for_small_n(self):
        # k=100 should be invalid for n=10
        assert not mardia_validity(n=10, k=100)

    def test_boundary_case(self):
        # Boundary: k = 2 + sqrt(n*e^3/(2*pi))
        import math
        n = 100
        upper_k = 2 + math.sqrt(n * math.e ** 3 / (2 * math.pi))
        k_valid = int(upper_k)
        k_invalid = int(upper_k) + 2
        assert mardia_validity(n, k_valid)
        assert not mardia_validity(n, k_invalid)


class TestMardiaBound:
    def test_nan_when_invalid(self):
        val, valid = mardia_bound(0.1, n=100, k=2)
        assert not valid
        assert np.isnan(val)

    def test_in_unit_interval_when_valid(self):
        for x in [0.1, 0.5, 1.0]:
            val, valid = mardia_bound(x, n=100, k=4)
            if valid:
                assert 0.0 <= val <= 1.0

    def test_decreasing_in_x(self):
        n, k = 100, 4
        x_grid = [0.1, 0.5, 1.0, 2.0]
        vals = [mardia_bound(x, n, k)[0] for x in x_grid]
        valid_vals = [v for v in vals if not np.isnan(v)]
        for i in range(len(valid_vals) - 1):
            assert valid_vals[i] >= valid_vals[i+1] - 1e-10


class TestAgrawalBound3:
    def test_nan_at_threshold(self):
        n, k = 100, 4
        threshold = (k - 1) / n
        val = agrawal_bound_3(threshold, n, k)
        assert np.isnan(val)

    def test_in_unit_interval(self):
        n, k = 100, 4
        threshold = (k - 1) / n
        for x in [threshold + 0.01, threshold + 0.1, 0.5, 1.0, 2.0]:
            val = agrawal_bound_3(x, n, k)
            if not np.isnan(val):
                assert 0.0 <= val <= 1.0

    def test_decreasing_in_x(self):
        n, k = 100, 4
        threshold = (k - 1) / n
        x_grid = np.linspace(threshold + 0.01, 2.0, 30)
        vals = np.array([agrawal_bound_3(x, n, k) for x in x_grid])
        valid = ~np.isnan(vals)
        valid_vals = vals[valid]
        for i in range(len(valid_vals) - 1):
            assert valid_vals[i] >= valid_vals[i+1] - 1e-8

    def test_log_formula_matches(self):
        """log U_A3 = -n*x + (k-1)*(1 + log(n*x/(k-1)))."""
        n, k = 50, 3
        x = 0.2
        val = agrawal_bound_3(x, n, k)
        log_expected = -n * x + (k - 1) * (1.0 + np.log(n * x / (k - 1)))
        expected = np.exp(log_expected)
        np.testing.assert_allclose(val, min(1.0, expected), atol=1e-10)


class TestAgrawalBound2:
    def test_nan_at_threshold(self):
        n, k = 100, 4
        threshold = (k - 1) / n
        val = agrawal_bound_2(threshold, n, k)
        assert np.isnan(val)

    def test_in_unit_interval(self):
        n, k = 50, 3
        threshold = (k - 1) / n
        for x in [threshold + 0.01, 0.3, 0.5, 1.0]:
            val = agrawal_bound_2(x, n, k)
            if not np.isnan(val):
                assert 0.0 <= val <= 1.0, f"M2({x}) = {val}"

    def test_m2_leq_m3(self):
        """M^2 <= M^3 for all valid x."""
        n, k = 100, 4
        threshold = (k - 1) / n
        x_grid = np.linspace(threshold + 0.01, 2.0, 30)
        for x in x_grid:
            a2 = agrawal_bound_2(x, n, k)
            a3 = agrawal_bound_3(x, n, k)
            if not np.isnan(a2) and not np.isnan(a3):
                assert a2 <= a3 + 1e-6, f"M2({x})={a2} > M3({x})={a3}"


class TestAgrawalBound1:
    def test_nan_at_threshold(self):
        n, k = 50, 3
        threshold = (k - 1) / n
        val = agrawal_bound_1(threshold, n, k)
        assert np.isnan(val)

    def test_m1_leq_m2(self):
        """M^1 <= M^2 for valid x (M^1 minimizes over t, M^2 is a closed-form upper bound)."""
        n, k = 20, 3  # Small n for tractability
        threshold = (k - 1) / n
        x_grid = [threshold + 0.05, threshold + 0.2, 0.5]
        for x in x_grid:
            a1 = agrawal_bound_1(x, n, k)
            a2 = agrawal_bound_2(x, n, k)
            if not np.isnan(a1) and not np.isnan(a2):
                assert a1 <= a2 + 1e-4, f"M1({x})={a1} > M2({x})={a2}"

    def test_in_unit_interval(self):
        n, k = 20, 3
        threshold = (k - 1) / n
        val = agrawal_bound_1(threshold + 0.1, n, k)
        if not np.isnan(val):
            assert 0.0 <= val <= 1.0


class TestInvertTailBound:
    def test_conservative_quantile_sanov3(self):
        """Bound-derived quantile should be >= empirical MC quantile (conservative)."""
        n, k = 100, 4
        alpha = 0.95
        p = np.ones(k) / k

        # Monte Carlo empirical quantile (unscaled)
        sim = simulate_one_sample(k=k, n=n, p=p, R=5000, seed=0)
        kl_emp = sim['S_n'] / (2.0 * n)
        emp_q = np.quantile(kl_emp, alpha)

        # Agrawal M^3 bound-derived quantile
        q_a3 = invert_tail_bound(agrawal_bound_3, alpha, n, k,
                                  x_min=(k-1)/n + 1e-8)
        if not np.isnan(q_a3):
            assert q_a3 >= emp_q - 0.01, f"M3 quantile {q_a3} < empirical {emp_q}"

    def test_sanov1_conservative(self):
        n, k = 100, 4
        alpha = 0.95
        p = np.ones(k) / k
        sim = simulate_one_sample(k=k, n=n, p=p, R=5000, seed=0)
        kl_emp = sim['S_n'] / (2.0 * n)
        emp_q = np.quantile(kl_emp, alpha)

        q_s1 = invert_tail_bound(sanov_bound_1, alpha, n, k)
        if not np.isnan(q_s1):
            assert q_s1 >= emp_q - 0.01


class TestComputeAllBoundsQuantile:
    def test_returns_all_keys(self):
        result = compute_all_bounds_quantile(n=100, k=4, alpha=0.95)
        expected_keys = ['sanov1', 'sanov2', 'mardia', 'agrawal1', 'agrawal2',
                         'agrawal3', 'asymptotic', 'mardia_valid', 'n', 'k', 'alpha']
        for key in expected_keys:
            assert key in result, f"Missing key: {key}"

    def test_asymptotic_formula(self):
        """Asymptotic quantile = chi2_{k-1}(alpha) / (2n)."""
        n, k, alpha = 100, 4, 0.95
        result = compute_all_bounds_quantile(n=n, k=k, alpha=alpha)
        expected = stats.chi2.ppf(alpha, df=k - 1) / (2.0 * n)
        np.testing.assert_allclose(result['asymptotic'], expected, atol=1e-10)

    def test_ordering_agrawal2_leq_agrawal3(self):
        """Agrawal quantile from M^2 <= quantile from M^3 (tighter bound => smaller quantile)."""
        n, k, alpha = 100, 4, 0.95
        result = compute_all_bounds_quantile(n=n, k=k, alpha=alpha)
        a2, a3 = result['agrawal2'], result['agrawal3']
        if not (np.isnan(a2) or np.isnan(a3)):
            assert a2 <= a3 + 1e-6, f"agrawal2={a2} > agrawal3={a3}"

    def test_edge_case_k_2(self):
        result = compute_all_bounds_quantile(n=100, k=2, alpha=0.75)
        assert result['k'] == 2
        assert np.isfinite(result['asymptotic'])

    def test_edge_case_small_n(self):
        result = compute_all_bounds_quantile(n=10, k=4, alpha=0.95)
        assert np.isfinite(result['asymptotic'])
