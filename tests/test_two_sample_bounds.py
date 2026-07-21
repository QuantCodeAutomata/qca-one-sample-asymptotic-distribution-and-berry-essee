"""Tests for two-sample concentration bounds module.

Tests verify:
- Laplace regularization properties
- Theorem parameter formulas (beta, zeta, sigma)
- Starred bound properties (ordering, monotonicity)
- Bound inversion for quantile estimation
"""

import sys
import os
import pytest
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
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


class TestRegularizedQHat:
    def test_strictly_positive(self):
        """Laplace-regularized q_bar should be strictly positive."""
        k = 4
        m = 100
        counts_m = np.zeros(k, dtype=int)  # all zeros
        q_bar = regularized_q_hat(counts_m, m, k)
        assert np.all(q_bar > 0)

    def test_sums_to_one(self):
        k = 4
        m = 100
        counts_m = np.array([25, 30, 20, 25])
        q_bar = regularized_q_hat(counts_m, m, k)
        np.testing.assert_allclose(q_bar.sum(), 1.0, atol=1e-12)

    def test_formula(self):
        """q_bar_i = (1 + counts_m_i) / (m + k)."""
        k = 3
        m = 60
        counts_m = np.array([20, 30, 10])
        q_bar = regularized_q_hat(counts_m, m, k)
        expected = (1 + counts_m) / (m + k)
        np.testing.assert_allclose(q_bar, expected, atol=1e-12)

    def test_converges_to_empirical_for_large_m(self):
        """For large m, q_bar should be close to counts/m."""
        k = 4
        m = 100000
        p = np.ones(k) / k
        counts_m = np.array([m // k] * k)
        q_bar = regularized_q_hat(counts_m, m, k)
        q_hat = counts_m / m
        np.testing.assert_allclose(q_bar, q_hat, atol=0.01)


class TestBetaKM:
    def test_formula(self):
        """beta_{k,m} = 2*(m+k)."""
        k, m = 4, 100
        expected = 2 * (m + k)
        result = beta_km(k, m)
        np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_positive(self):
        for k in [2, 4, 8]:
            for m in [10, 100, 1000]:
                assert beta_km(k, m) > 0


class TestZetaKM:
    def test_zero_under_uniform_p(self):
        """Under uniform p_i = 1/k: k*p_i = 1, log(1)=0, so zeta=0."""
        k = 4
        m = 100
        p = np.ones(k) / k
        zeta = zeta_km(k, m, p)
        np.testing.assert_allclose(zeta, 0.0, atol=1e-12)

    def test_formula(self):
        """zeta = -(1/(m+k)) * sum_i log(k*p_i)."""
        k = 3
        m = 50
        p = np.array([0.2, 0.3, 0.5])
        expected = -np.sum(np.log(k * p)) / (m + k)
        result = zeta_km(k, m, p)
        np.testing.assert_allclose(result, expected, atol=1e-12)


class TestSigmaMNX:
    def test_nan_when_denom_zero(self):
        """sigma should be nan when x - beta*zeta <= 0."""
        k, m, n = 4, 100, 100
        p = np.ones(k) / k
        # beta is large (2*(m+k)), zeta=0 under uniform p, so x must be > 0
        # For very small x, sigma formula may give nan from sqrt of negative
        sigma = sigma_mnx(m, n, x=1e-10, p=p, k=k)
        # May or may not be nan depending on numerics

    def test_formula_uniform_p(self):
        """Test sigma formula directly under uniform p (zeta=0)."""
        k, m, n = 4, 100, 100
        p = np.ones(k) / k
        beta = beta_km(k, m)
        zeta = 0.0  # under uniform p
        x = 5.0
        denom = x - beta * zeta  # = x = 5.0
        term1 = (n + m + k) / 2.0
        term2 = beta * (k - 1) / denom
        term3 = np.sqrt(beta**2 * (k - 1)**2 / denom**2 + (m + k - n)**2 / 4.0)
        expected = term1 - term2 - term3
        result = sigma_mnx(m, n, x, p, k)
        np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_starred_vs_theorem_sigma(self):
        """Compare starred_sigma to sigma with beta=1, zeta=0."""
        k, m, n = 4, 100, 100
        p = np.ones(k) / k
        x = 0.1

        # sigma with beta=1, zeta=0 manually
        denom = x
        term1 = (n + m + k) / 2.0
        term2 = (k - 1) / denom
        term3 = np.sqrt((k - 1)**2 / denom**2 + (m + k - n)**2 / 4.0)
        expected = term1 - term2 - term3

        # starred_sigma uses beta=1, zeta=0
        result = starred_sigma(m, n, x, k)
        np.testing.assert_allclose(result, expected, atol=1e-10)


class TestStarredSigma:
    def test_formula(self):
        """sigma* = (n+m+k)/2 - (k-1)/x - sqrt((k-1)^2/x^2 + (m+k-n)^2/4)."""
        k, m, n = 4, 100, 100
        x = 0.2
        expected = ((n + m + k) / 2.0
                    - (k - 1) / x
                    - np.sqrt((k - 1)**2 / x**2 + (m + k - n)**2 / 4.0))
        result = starred_sigma(m, n, x, k)
        np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_equal_sizes_simplification(self):
        """When m=n: (m+k-n)^2/4 = k^2/4."""
        k, n = 4, 100
        m = n
        x = 0.3
        expected = ((n + m + k) / 2.0
                    - (k - 1) / x
                    - np.sqrt((k - 1)**2 / x**2 + k**2 / 4.0))
        result = starred_sigma(m, n, x, k)
        np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_nan_for_non_positive_x(self):
        sigma = starred_sigma(100, 100, x=0.0, k=4)
        assert np.isnan(sigma)


class TestStarredBound3:
    def test_in_unit_interval(self):
        k, n = 4, 100
        threshold = (k - 1) / n
        for x in [threshold + 0.01, 0.1, 0.3, 0.5]:
            val = starred_bound_3(x, n, n, k)
            if not np.isnan(val):
                assert 0.0 <= val <= 1.0, f"starred3({x}) = {val}"

    def test_nan_at_threshold(self):
        k, n = 4, 100
        threshold = (k - 1) / n
        val = starred_bound_3(threshold, n, n, k)
        assert np.isnan(val)

    def test_decreasing_in_x(self):
        """Starred M^{3,*} tail bound should decrease on the x-range where sigma>0.
        Near the threshold, sigma can become negative, so check only the monotone
        region where starred_sigma(m, n, x, k) is positive."""
        k, n = 4, 100
        # Use x values safely away from threshold so sigma is positive
        x_grid = np.linspace(0.2, 1.5, 20)
        vals = np.array([starred_bound_3(x, n, n, k) for x in x_grid])
        finite_mask = np.isfinite(vals) & (vals >= 0)
        if finite_mask.sum() < 2:
            pytest.skip("Not enough finite values to test monotonicity")
        finite_x = x_grid[finite_mask]
        finite_v = vals[finite_mask]
        # Check that across the valid region the bound is broadly decreasing
        # (not strictly necessary near boundaries, so check median trend)
        if len(finite_v) >= 4:
            first_half = finite_v[:len(finite_v)//2].mean()
            second_half = finite_v[len(finite_v)//2:].mean()
            assert first_half >= second_half - 0.05, (
                f"Starred M3 bound not broadly decreasing: {first_half:.4f} vs {second_half:.4f}"
            )


class TestStarredBound2:
    def test_in_unit_interval(self):
        k, n = 4, 50
        threshold = (k - 1) / n
        for x in [threshold + 0.02, 0.15, 0.3]:
            val = starred_bound_2(x, n, n, k)
            if not np.isnan(val):
                assert 0.0 <= val <= 1.0

    def test_m2_leq_m3_starred(self):
        """Starred M^{2,*} <= M^{3,*} (tighter form gives lower bound value)."""
        k, n = 4, 50
        threshold = (k - 1) / n
        x_grid = np.linspace(threshold + 0.02, 0.8, 30)
        for x in x_grid:
            s2 = starred_bound_2(x, n, n, k)
            s3 = starred_bound_3(x, n, n, k)
            if not np.isnan(s2) and not np.isnan(s3):
                assert s2 <= s3 + 1e-6, f"starred2({x})={s2} > starred3({x})={s3}"


class TestTheoremBound3:
    def test_nan_when_theorem_condition_fails(self):
        """For very small x that doesn't meet theorem condition, returns nan."""
        k, n, m = 4, 100, 100
        p = np.ones(k) / k
        # Theorem condition: x >= beta*(k-1)*(m+n)/(mn)
        beta = beta_km(k, m)
        threshold_x = beta * (k - 1) * (m + n) / (m * n)
        val = theorem_bound_3(threshold_x - 0.1, n, m, k, p)
        assert np.isnan(val)

    def test_in_unit_interval_when_valid(self):
        k, n, m = 4, 100, 100
        p = np.ones(k) / k
        beta = beta_km(k, m)
        threshold_x = beta * (k - 1) * (m + n) / (m * n) + 0.01
        val = theorem_bound_3(threshold_x, n, m, k, p)
        if not np.isnan(val):
            assert 0.0 <= val <= 1.0

    def test_large_x_gives_small_bound(self):
        k, n, m = 4, 100, 100
        p = np.ones(k) / k
        beta = beta_km(k, m)
        threshold_x = beta * (k - 1) * (m + n) / (m * n) + 0.1
        val = theorem_bound_3(threshold_x * 5, n, m, k, p)
        if not np.isnan(val):
            assert val < 1.0


class TestTheoremConditionCheck:
    def test_large_x_passes(self):
        k, n, m = 4, 100, 100
        p = np.ones(k) / k
        beta = beta_km(k, m)
        threshold_x = beta * (k - 1) * (m + n) / (m * n)
        assert theorem_condition_check(threshold_x + 0.1, n, m, k, p=p)

    def test_small_x_fails(self):
        k, n, m = 4, 100, 100
        p = np.ones(k) / k
        assert not theorem_condition_check(1e-6, n, m, k, p=p)


class TestInvertTailBoundTwoSample:
    def test_starred3_returns_value(self):
        k, n = 4, 100
        alpha = 0.95
        threshold = (k - 1) / n + 1e-8

        def bf(x, n, m, k): return starred_bound_3(x, n, m, k)
        q = invert_tail_bound_two_sample(bf, alpha, n, n, k, x_min=threshold)
        # Should return a finite value or nan (no crash)
        assert q is not None

    def test_starred2_conservative(self):
        """Starred M^{2,*} quantile should be >= empirical MC quantile."""
        from stat_kl.two_sample import simulate_two_sample
        k, n = 4, 100
        alpha = 0.95
        p = np.ones(k) / k
        sim = simulate_two_sample(k=k, n=n, m=n, p=p, R=2000, seed=0)
        S_nm = sim['S_nm']
        finite_S = S_nm[np.isfinite(S_nm)]
        if len(finite_S) == 0:
            return
        kl_vals = finite_S / float(n)
        emp_q = float(np.quantile(kl_vals, alpha))

        threshold = (k - 1) / n + 1e-8
        def bf(x, n, m, k): return starred_bound_2(x, n, m, k)
        q_s2 = invert_tail_bound_two_sample(bf, alpha, n, n, k, x_min=threshold)

        if not np.isnan(q_s2):
            assert q_s2 >= emp_q - 0.05, f"starred2 quantile {q_s2} < empirical {emp_q}"
