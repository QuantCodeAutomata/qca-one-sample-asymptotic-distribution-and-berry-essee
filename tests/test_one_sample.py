"""Tests for one-sample empirical KL divergence module.

Tests verify:
- Mathematical correctness of KL divergence and statistics
- Non-negativity and convergence properties
- Berry-Esseen error computation
- Cubic correction kappa_up/kappa_down properties
- Monte Carlo convergence to chi-square(k-1)
"""

import sys
import os
import pytest
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from stat_kl.one_sample import (
    empirical_probabilities,
    kl_divergence_one_sample,
    scaled_one_sample_stat,
    theta_stat_one_sample,
    berry_esseen_error,
    kappa_up,
    kappa_down,
    cdf_bracket_one_sample,
    simulate_one_sample,
)


class TestEmpiricalProbabilities:
    def test_basic_counts(self):
        counts = np.array([3, 7])
        p_hat = empirical_probabilities(counts)
        np.testing.assert_allclose(p_hat.sum(), 1.0, atol=1e-12)
        np.testing.assert_allclose(p_hat, [0.3, 0.7], atol=1e-12)

    def test_uniform_counts(self):
        k = 4
        counts = np.ones(k, dtype=int) * 25
        p_hat = empirical_probabilities(counts)
        np.testing.assert_allclose(p_hat, np.ones(k) / k, atol=1e-12)

    def test_single_category_all_mass(self):
        counts = np.array([0, 0, 100])
        p_hat = empirical_probabilities(counts)
        np.testing.assert_allclose(p_hat.sum(), 1.0, atol=1e-12)
        assert p_hat[2] == 1.0

    def test_sum_to_one_invariant(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            k = rng.integers(2, 10)
            n = rng.integers(10, 1000)
            counts = rng.multinomial(n, np.ones(k) / k)
            p_hat = empirical_probabilities(counts)
            assert abs(p_hat.sum() - 1.0) < 1e-10


class TestKLDivergenceOneSample:
    def test_kl_zero_when_p_hat_equals_p(self):
        p = np.array([0.25, 0.25, 0.25, 0.25])
        kl = kl_divergence_one_sample(p, p)
        assert kl >= 0
        np.testing.assert_allclose(kl, 0.0, atol=1e-12)

    def test_kl_non_negative(self):
        rng = np.random.default_rng(42)
        for _ in range(50):
            k = rng.integers(2, 8)
            p = rng.dirichlet(np.ones(k))
            p_hat = rng.dirichlet(np.ones(k))
            kl = kl_divergence_one_sample(p_hat, p)
            assert kl >= -1e-10

    def test_zero_mass_convention(self):
        """0 * log(0/q) = 0 by convention."""
        p = np.array([0.5, 0.5])
        p_hat = np.array([0.0, 1.0])
        kl = kl_divergence_one_sample(p_hat, p)
        assert np.isfinite(kl)
        assert kl >= 0

    def test_known_kl_value(self):
        """D_KL([0.5, 0.5] || [0.25, 0.75]) = 0.5*log(2) + 0.5*log(2/3)."""
        p_hat = np.array([0.5, 0.5])
        p = np.array([0.25, 0.75])
        expected = 0.5 * np.log(0.5 / 0.25) + 0.5 * np.log(0.5 / 0.75)
        kl = kl_divergence_one_sample(p_hat, p)
        np.testing.assert_allclose(kl, expected, atol=1e-12)

    def test_strict_positive_p_required(self):
        p = np.array([0.0, 1.0])  # contains zero
        p_hat = np.array([0.5, 0.5])
        with pytest.raises(AssertionError):
            kl_divergence_one_sample(p_hat, p)


class TestScaledOneSampleStat:
    def test_returns_non_negative(self):
        n = 100
        k = 4
        p = np.ones(k) / k
        rng = np.random.default_rng(0)
        counts = rng.multinomial(n, p)
        stat = scaled_one_sample_stat(counts, p)
        assert stat >= 0

    def test_zero_when_counts_match_p(self):
        """When counts exactly equal n*p, D_KL = 0."""
        n = 40
        k = 4
        p = np.ones(k) / k
        counts = np.array([10, 10, 10, 10], dtype=float)  # exactly n*p
        stat = scaled_one_sample_stat(counts, p)
        np.testing.assert_allclose(stat, 0.0, atol=1e-10)

    def test_convergence_to_chi2(self):
        """For large n, empirical distribution of S_n should match chi2(k-1)."""
        k = 4
        n = 1000
        p = np.ones(k) / k
        rng = np.random.default_rng(42)
        R = 3000
        stats_arr = np.zeros(R)
        for r in range(R):
            counts = rng.multinomial(n, p)
            stats_arr[r] = scaled_one_sample_stat(counts, p)

        # Empirical vs theoretical quantiles should be close
        for q_level in [0.5, 0.75, 0.95]:
            emp_q = np.quantile(stats_arr, q_level)
            chi2_q = stats.chi2.ppf(q_level, df=k - 1)
            rel_error = abs(emp_q - chi2_q) / chi2_q
            assert rel_error < 0.08, f"q={q_level}: empirical={emp_q:.3f}, chi2={chi2_q:.3f}"


class TestThetaStatOneSample:
    def test_non_negative(self):
        n = 100
        k = 4
        p = np.ones(k) / k
        rng = np.random.default_rng(1)
        counts = rng.multinomial(n, p)
        theta = theta_stat_one_sample(counts, p)
        assert theta >= 0

    def test_zero_at_true_p(self):
        n = 100
        k = 4
        p = np.ones(k) / k
        counts = np.array([25.0, 25.0, 25.0, 25.0])
        theta = theta_stat_one_sample(counts, p)
        np.testing.assert_allclose(theta, 0.0, atol=1e-10)

    def test_quadratic_form_formula(self):
        """Verify the formula: Theta = sum_i n*(p_hat_i - p_i)^2 / p_i."""
        n = 100
        p = np.array([0.2, 0.3, 0.5])
        counts = np.array([25.0, 35.0, 40.0])
        p_hat = counts / n
        expected = np.sum(n * (p_hat - p) ** 2 / p)
        theta = theta_stat_one_sample(counts, p)
        np.testing.assert_allclose(theta, expected, atol=1e-12)


class TestBerryEsseenError:
    def test_positive_value(self):
        n, k = 100, 4
        p = np.ones(k) / k
        E = berry_esseen_error(n, p)
        assert E > 0

    def test_decreases_with_n(self):
        k = 4
        p = np.ones(k) / k
        E_small = berry_esseen_error(50, p)
        E_large = berry_esseen_error(500, p)
        assert E_small > E_large

    def test_increases_with_k(self):
        n = 100
        p4 = np.ones(4) / 4
        p8 = np.ones(8) / 8
        E4 = berry_esseen_error(n, p4)
        E8 = berry_esseen_error(n, p8)
        # k=8 has more terms, E should be larger
        assert E8 > E4

    def test_uniform_p_large_n_below_1(self):
        """Paper's claim: E_{n,k} drops below 1 only for very large n (uniform p).
        For k=4, need n >> 10000; verify it decreases below 1 eventually."""
        k = 4
        p = np.ones(k) / k
        # At n=10000 E is still ~3.7 -- paper says this is expected (conservative)
        E_1e4 = berry_esseen_error(10000, p)
        E_1e6 = berry_esseen_error(1_000_000, p)
        # E should be strictly decreasing with n
        assert E_1e4 > E_1e6
        # At n=1e6, k=4 uniform: constant*(0.75^1.5 / sqrt(n/4))*4 → well below 1
        assert E_1e6 < 1.0, f"Expected E < 1 for n=1e6, k=4, got {E_1e6:.4f}"

    def test_formula_matches_manual(self):
        """Verify formula: (42*(k-1)^(1/4) + 16) * sum_i (1-p_i)^(3/2) / sqrt(n*p_i)."""
        n, k = 100, 4
        p = np.ones(k) / k
        constant = 42.0 * (k - 1) ** 0.25 + 16.0
        sum_term = np.sum((1.0 - p) ** 1.5 / np.sqrt(n * p))
        expected = constant * sum_term
        E = berry_esseen_error(n, p)
        np.testing.assert_allclose(E, expected, atol=1e-12)


class TestKappaCorrections:
    def test_kappa_up_geq_x(self):
        """kappa_up(x) >= x for x > 0."""
        p = np.ones(4) / 4
        n = 100
        for x in [1.0, 2.0, 5.0, 10.0, 15.0]:
            ku = kappa_up(x, p, n)
            assert ku >= x - 1e-8, f"kappa_up({x}) = {ku} < {x}"

    def test_kappa_down_leq_x(self):
        """kappa_down(x) <= x for x > 0."""
        p = np.ones(4) / 4
        n = 100
        for x in [1.0, 2.0, 5.0, 10.0, 15.0]:
            kd = kappa_down(x, p, n)
            assert kd <= x + 1e-8, f"kappa_down({x}) = {kd} > {x}"

    def test_kappa_small_correction_large_n(self):
        """Cubic corrections shrink as n grows. At n=1e6, correction at x=10 is tiny.
        Note: paper says corrections are 'numerically small'; at n=10000 they are ~0.7
        (≈7% relative) -- still conservative but not negligible. At n=1e6 they are ~0.06."""
        p = np.ones(4) / 4
        n_small = 10_000
        n_large = 1_000_000
        x = 10.0
        ku_small = kappa_up(x, p, n_small)
        ku_large = kappa_up(x, p, n_large)
        kd_small = kappa_down(x, p, n_small)
        kd_large = kappa_down(x, p, n_large)
        # Corrections should shrink as n increases
        assert abs(ku_large - x) < abs(ku_small - x)
        assert abs(kd_large - x) < abs(kd_small - x)
        # At n=1e6, correction should be < 0.1
        assert abs(ku_large - x) < 0.1, f"|kappa_up(n=1e6)| = {abs(ku_large-x):.4f}"
        assert abs(kd_large - x) < 0.1, f"|kappa_down(n=1e6)| = {abs(kd_large-x):.4f}"

    def test_kappa_up_geq_kappa_down(self):
        """kappa_up(x) >= kappa_down(x) for all tested x."""
        p = np.ones(4) / 4
        n = 100
        for x in [1.0, 3.0, 5.0, 10.0]:
            ku = kappa_up(x, p, n)
            kd = kappa_down(x, p, n)
            assert ku >= kd - 1e-8


class TestCDFBracket:
    def test_lower_leq_upper(self):
        p = np.ones(4) / 4
        n = 50
        x_grid = np.linspace(0.1, 15.0, 50)
        lower, upper, chi2_cdf = cdf_bracket_one_sample(x_grid, p, n)
        assert np.all(lower <= upper + 1e-8)

    def test_lower_geq_zero_upper_leq_one(self):
        p = np.ones(4) / 4
        n = 50
        x_grid = np.linspace(0.1, 15.0, 50)
        lower, upper, chi2_cdf = cdf_bracket_one_sample(x_grid, p, n)
        assert np.all(lower >= -1e-12)
        assert np.all(upper <= 1.0 + 1e-12)

    def test_chi2_cdf_is_correct(self):
        k = 4
        p = np.ones(k) / k
        n = 100
        x_grid = np.array([3.0, 7.0, 11.0])
        _, _, chi2_cdf = cdf_bracket_one_sample(x_grid, p, n)
        expected = stats.chi2.cdf(x_grid, df=k - 1)
        np.testing.assert_allclose(chi2_cdf, expected, atol=1e-10)

    def test_bracket_validity_mc(self):
        """Empirical CDF of S_n should roughly lie in the bracket (large E allows misses)."""
        k = 4
        p = np.ones(k) / k
        n = 100
        x_grid = np.linspace(1.0, 15.0, 50)
        lower, upper, chi2_cdf = cdf_bracket_one_sample(x_grid, p, n)

        sim = simulate_one_sample(k=k, n=n, p=p, R=3000, seed=0)
        S_n = sim['S_n']
        emp_cdf = np.array([np.mean(S_n <= x) for x in x_grid])

        # Empirical CDF should not exceed upper bracket by too much
        # (E_{n,k} may be large so the bracket is wide)
        violations = np.sum(emp_cdf > upper + 0.01)
        assert violations <= 5, f"{violations} upper bracket violations"


class TestSimulateOneSample:
    def test_output_keys(self):
        sim = simulate_one_sample(k=3, n=50, p=np.array([0.3, 0.3, 0.4]), R=100, seed=0)
        assert 'S_n' in sim
        assert 'Theta' in sim
        assert 'E_nk' in sim
        assert 'empirical_quantiles' in sim

    def test_S_n_shape(self):
        R = 500
        sim = simulate_one_sample(k=3, n=50, p=np.array([0.3, 0.3, 0.4]), R=R, seed=0)
        assert len(sim['S_n']) == R

    def test_S_n_non_negative(self):
        sim = simulate_one_sample(k=4, n=100, p=np.ones(4) / 4, R=500, seed=0)
        assert np.all(sim['S_n'] >= -1e-10)

    def test_quantile_ordering(self):
        sim = simulate_one_sample(k=4, n=100, p=np.ones(4) / 4, R=1000, seed=0)
        q = sim['empirical_quantiles']
        assert q[0.75] <= q[0.95]
        assert q[0.5] <= q[0.75]

    def test_reproducibility_with_seed(self):
        p = np.ones(4) / 4
        sim1 = simulate_one_sample(k=4, n=50, p=p, R=200, seed=99)
        sim2 = simulate_one_sample(k=4, n=50, p=p, R=200, seed=99)
        np.testing.assert_array_equal(sim1['S_n'], sim2['S_n'])

    def test_nonuniform_p(self):
        k = 3
        p = np.array([0.1, 0.6, 0.3])
        sim = simulate_one_sample(k=k, n=200, p=p, R=500, seed=42)
        assert np.all(sim['S_n'] >= 0)
        assert abs(sim['p'].sum() - 1.0) < 1e-10
