"""Tests for two-sample empirical KL divergence module.

Tests verify:
- KL divergence computation with zero-handling (inf convention)
- Scaled statistic properties
- Quadratic approximation formula
- Berry-Esseen bound formula
- Asymptotic quantile formula
- Monte Carlo convergence
"""

import sys
import os
import pytest
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from stat_kl.two_sample import (
    kl_divergence_two_sample,
    scaled_two_sample_stat,
    theta_hat_stat_two_sample,
    berry_esseen_bound_two_sample,
    asymptotic_quantile_two_sample,
    simulate_two_sample,
)


class TestKLDivergenceTwoSample:
    def test_kl_zero_when_equal(self):
        p = np.array([0.25, 0.25, 0.25, 0.25])
        kl = kl_divergence_two_sample(p, p)
        np.testing.assert_allclose(kl, 0.0, atol=1e-12)

    def test_kl_non_negative(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            k = rng.integers(2, 8)
            p = rng.dirichlet(np.ones(k))
            q = rng.dirichlet(np.ones(k))
            kl = kl_divergence_two_sample(p, q)
            assert kl >= -1e-10 or np.isinf(kl)

    def test_zero_numerator_contributes_zero(self):
        """0 * log(0/q) = 0."""
        p_hat = np.array([0.0, 1.0])
        q_hat = np.array([0.5, 0.5])
        kl = kl_divergence_two_sample(p_hat, q_hat)
        assert np.isfinite(kl)
        assert kl >= 0

    def test_positive_over_zero_gives_inf(self):
        """p_i > 0 and q_i = 0 => D_KL = +inf."""
        p_hat = np.array([0.5, 0.5])
        q_hat = np.array([0.0, 1.0])
        kl = kl_divergence_two_sample(p_hat, q_hat)
        assert np.isinf(kl)

    def test_known_value(self):
        """D_KL([1,0] || [0.5,0.5]) = 1*log(1/0.5) = log(2)."""
        p_hat = np.array([1.0, 0.0])
        q_hat = np.array([0.5, 0.5])
        kl = kl_divergence_two_sample(p_hat, q_hat)
        np.testing.assert_allclose(kl, np.log(2), atol=1e-10)

    def test_asymmetry(self):
        """D_KL(p||q) != D_KL(q||p) in general."""
        p = np.array([0.3, 0.7])
        q = np.array([0.6, 0.4])
        kl_pq = kl_divergence_two_sample(p, q)
        kl_qp = kl_divergence_two_sample(q, p)
        assert abs(kl_pq - kl_qp) > 1e-8


class TestScaledTwoSampleStat:
    def test_zero_when_equal_empiricals(self):
        n, m = 100, 100
        k = 4
        counts = np.array([25, 25, 25, 25])
        stat = scaled_two_sample_stat(counts, counts, n, m)
        np.testing.assert_allclose(stat, 0.0, atol=1e-10)

    def test_non_negative_finite_case(self):
        rng = np.random.default_rng(1)
        k = 4
        n, m = 50, 80
        p = np.ones(k) / k
        counts_n = rng.multinomial(n, p)
        counts_m = rng.multinomial(m, p)
        stat = scaled_two_sample_stat(counts_n, counts_m, n, m)
        assert stat >= 0 or np.isinf(stat)

    def test_scaling_formula(self):
        """Verify scale factor = 2nm/(n+m)."""
        n, m = 60, 40
        k = 3
        p = np.array([0.2, 0.3, 0.5])
        q = np.array([0.3, 0.4, 0.3])
        counts_n = np.array([12, 18, 30])
        counts_m = np.array([12, 16, 12])
        p_hat = counts_n / n
        q_hat = counts_m / m
        kl = kl_divergence_two_sample(p_hat, q_hat)
        expected_scale = 2.0 * n * m / (n + m)
        expected = expected_scale * kl
        actual = scaled_two_sample_stat(counts_n, counts_m, n, m)
        np.testing.assert_allclose(actual, expected, atol=1e-10)

    def test_convergence_to_chi2_under_null(self):
        """For large n=m, S_{n,m} ~ chi2(k-1) under null."""
        k = 4
        n = 1000
        p = np.ones(k) / k
        rng = np.random.default_rng(42)
        R = 2000
        stats_arr = []
        for _ in range(R):
            cn = rng.multinomial(n, p)
            cm = rng.multinomial(n, p)
            s = scaled_two_sample_stat(cn, cm, n, n)
            if np.isfinite(s):
                stats_arr.append(s)
        stats_arr = np.array(stats_arr)
        for q_lev in [0.5, 0.75, 0.95]:
            emp_q = np.quantile(stats_arr, q_lev)
            chi2_q = stats.chi2.ppf(q_lev, df=k - 1)
            rel_err = abs(emp_q - chi2_q) / chi2_q
            assert rel_err < 0.10, f"q={q_lev}: emp={emp_q:.3f}, chi2={chi2_q:.3f}"


class TestThetaHatStatTwoSample:
    def test_non_negative(self):
        rng = np.random.default_rng(2)
        k = 4
        n, m = 50, 50
        p = np.ones(k) / k
        cn = rng.multinomial(n, p)
        cm = rng.multinomial(m, p)
        theta = theta_hat_stat_two_sample(cn, cm, n, m, p)
        assert theta >= 0

    def test_zero_when_equal_proportions(self):
        k = 3
        n, m = 60, 90
        p = np.array([0.2, 0.3, 0.5])
        cn = np.array([12, 18, 30])  # exactly n*p
        cm = np.array([18, 27, 45])  # exactly m*p
        theta = theta_hat_stat_two_sample(cn, cm, n, m, p)
        np.testing.assert_allclose(theta, 0.0, atol=1e-10)

    def test_formula_matches(self):
        """Theta_hat = nm/(n+m) * sum_i (p_hat_i - q_hat_i)^2 / p_i."""
        k = 3
        n, m = 50, 70
        p = np.array([0.2, 0.5, 0.3])
        cn = np.array([12, 24, 14])
        cm = np.array([15, 40, 15])
        p_hat = cn / n
        q_hat = cm / m
        scale = n * m / (n + m)
        expected = scale * np.sum((p_hat - q_hat) ** 2 / p)
        theta = theta_hat_stat_two_sample(cn, cm, n, m, p)
        np.testing.assert_allclose(theta, expected, atol=1e-12)

    def test_always_finite(self):
        """Theta uses true p_i in denominator, so always finite."""
        k = 4
        n, m = 20, 20
        p = np.ones(k) / k
        rng = np.random.default_rng(10)
        for _ in range(100):
            cn = rng.multinomial(n, p)
            cm = rng.multinomial(m, p)
            theta = theta_hat_stat_two_sample(cn, cm, n, m, p)
            assert np.isfinite(theta)


class TestBerryEsseenBoundTwoSample:
    def test_positive(self):
        n, m, k = 100, 100, 4
        p = np.ones(k) / k
        bound = berry_esseen_bound_two_sample(n, m, p)
        assert bound > 0

    def test_decreases_with_n_equal_m(self):
        k = 4
        p = np.ones(k) / k
        b_small = berry_esseen_bound_two_sample(50, 50, p)
        b_large = berry_esseen_bound_two_sample(500, 500, p)
        assert b_small > b_large

    def test_formula_prefactor(self):
        """Prefactor = (n^2 + m^2) / (sqrt(nm) * (n+m))."""
        n, m = 100, 200
        k = 4
        p = np.ones(k) / k
        from stat_kl.one_sample import berry_esseen_error
        E_total = berry_esseen_error(n + m, p)
        prefactor = (n**2 + m**2) / (np.sqrt(n * m) * (n + m))
        expected = prefactor * E_total
        result = berry_esseen_bound_two_sample(n, m, p)
        np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_symmetric_in_n_m(self):
        """Bound is symmetric when n and m are swapped (prefactor is symmetric)."""
        k = 4
        p = np.ones(k) / k
        b1 = berry_esseen_bound_two_sample(100, 200, p)
        b2 = berry_esseen_bound_two_sample(200, 100, p)
        np.testing.assert_allclose(b1, b2, atol=1e-12)


class TestAsymptoticQuantileTwoSample:
    def test_formula(self):
        """q_alpha = chi2_{k-1}(alpha) * (n+m) / (2nm)."""
        n, m, k, alpha = 100, 150, 4, 0.95
        expected = stats.chi2.ppf(alpha, df=k - 1) * (n + m) / (2.0 * n * m)
        result = asymptotic_quantile_two_sample(alpha, k, n, m)
        np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_equal_sample_sizes(self):
        """For m=n: q = chi2_{k-1}(alpha) / n."""
        n, k, alpha = 100, 4, 0.75
        result = asymptotic_quantile_two_sample(alpha, k, n, n)
        expected = stats.chi2.ppf(alpha, df=k - 1) / n
        np.testing.assert_allclose(result, expected, atol=1e-12)


class TestSimulateTwoSample:
    def test_output_keys(self):
        sim = simulate_two_sample(k=3, n=50, m=50, p=np.array([0.3, 0.3, 0.4]), R=100, seed=0)
        assert 'S_nm' in sim
        assert 'Theta' in sim
        assert 'empirical_quantiles' in sim
        assert 'chi2_quantiles' in sim
        assert 'inf_rate' in sim

    def test_theta_always_finite(self):
        """Theta uses true p_i so should always be finite."""
        k = 6
        p = np.ones(k) / k
        sim = simulate_two_sample(k=k, n=20, m=20, p=p, R=500, seed=0)
        assert np.all(np.isfinite(sim['Theta']))

    def test_inf_rate_in_unit_interval(self):
        k = 6
        p = np.ones(k) / k
        sim = simulate_two_sample(k=k, n=20, m=20, p=p, R=500, seed=0)
        assert 0.0 <= sim['inf_rate'] <= 1.0

    def test_inf_rate_increases_with_k(self):
        """Larger k at same n should produce more zero-cell events."""
        n = 20
        p4 = np.ones(4) / 4
        p8 = np.ones(8) / 8
        sim4 = simulate_two_sample(k=4, n=n, m=n, p=p4, R=1000, seed=0)
        sim8 = simulate_two_sample(k=8, n=n, m=n, p=p8, R=1000, seed=0)
        assert sim8['inf_rate'] >= sim4['inf_rate']

    def test_inf_rate_zero_for_small_k_large_n(self):
        """For k=2 and large n, inf rate should be ~0."""
        k = 2
        p = np.array([0.5, 0.5])
        sim = simulate_two_sample(k=k, n=500, m=500, p=p, R=1000, seed=0)
        assert sim['inf_rate'] < 0.01

    def test_reproducibility(self):
        k = 4
        p = np.ones(k) / k
        sim1 = simulate_two_sample(k=k, n=50, m=50, p=p, R=200, seed=7)
        sim2 = simulate_two_sample(k=k, n=50, m=50, p=p, R=200, seed=7)
        np.testing.assert_array_equal(sim1['S_nm'], sim2['S_nm'])
