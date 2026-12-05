"""Conformal-quantile invariants, independent of any ML model."""
import math
import unittest

import numpy as np

from illiquid.conformal import (adaptive_conformal_online, conformal_quantile,
                                effective_sample_size, mondrian_quantiles,
                                weighted_conformal_quantiles)


class TestSplitConformal(unittest.TestCase):
    def test_exact_order_statistic(self):
        s = np.arange(1, 100, dtype=float)             # n = 99
        # k = ceil(100 * 0.9) = 90 -> 90th smallest = 90
        self.assertEqual(conformal_quantile(s, 0.1), 90.0)
        self.assertEqual(conformal_quantile(s[::-1].copy(), 0.1), 90.0)   # order-independent

    def test_too_few_points_gives_unbounded_not_undercover(self):
        self.assertTrue(math.isinf(conformal_quantile(np.arange(5.0), 0.1)))   # k = ceil(6*.9)=6 > 5
        self.assertFalse(math.isinf(conformal_quantile(np.arange(9.0), 0.1)))  # k = ceil(10*.9)=9 <= 9

    def test_rejects_bad_inputs(self):
        for a in (0.0, 1.0, -0.1, 1.5, float("nan")):
            with self.assertRaises(ValueError):
                conformal_quantile([1.0, 2.0], a)
        for s in ([], [1.0, float("nan")], [1.0, float("inf")]):
            with self.assertRaises(ValueError):
                conformal_quantile(s, 0.1)
        with self.assertRaises(ValueError):
            conformal_quantile(np.ones((2, 2)), 0.1)

    def test_quantile_monotone_in_alpha(self):
        rng = np.random.default_rng(1)
        s = rng.exponential(size=500)
        qs = [conformal_quantile(s, a) for a in (0.01, 0.05, 0.1, 0.2, 0.5)]
        self.assertTrue(all(x >= y for x, y in zip(qs, qs[1:])), "smaller alpha => wider quantile (nesting)")

    def test_finite_sample_coverage_is_exact_k_over_n_plus_1(self):
        # n = 99, alpha = .1 -> coverage = k/(n+1) = 0.90 exactly for continuous iid scores
        rng = np.random.default_rng(2)
        hits, trials = 0, 20000
        for _ in range(trials):
            cal, new = rng.standard_normal(99), rng.standard_normal()
            hits += abs(new) <= conformal_quantile(np.abs(cal), 0.1)
        cov, se = hits / trials, math.sqrt(0.9 * 0.1 / trials)
        self.assertGreaterEqual(cov, 0.9 - 4 * se)
        self.assertLessEqual(cov, 0.9 + 4 * se)       # also not wildly conservative


class TestMondrian(unittest.TestCase):
    def test_per_group_validity_and_empty_group(self):
        rng = np.random.default_rng(3)
        g = rng.integers(0, 2, size=2000)               # groups 0,1 ; group 2 empty
        s = np.where(g == 0, rng.exponential(1.0, 2000), rng.exponential(5.0, 2000))
        q = mondrian_quantiles(s, g, 0.1, 3)
        self.assertTrue(math.isinf(q[2]), "empty group must be unbounded, never silently narrow")
        self.assertGreater(q[1], 3 * q[0])
        test_g = rng.integers(0, 2, size=60000)
        test_s = np.where(test_g == 0, rng.exponential(1.0, 60000), rng.exponential(5.0, 60000))
        for grp in (0, 1):
            cov = np.mean(test_s[test_g == grp] <= q[grp])
            self.assertGreaterEqual(cov, 0.9 - 0.025)


class TestWeighted(unittest.TestCase):
    def test_uniform_weights_reduce_to_split_conformal(self):
        rng = np.random.default_rng(4)
        for n in (9, 10, 99, 100, 1000, 2999):
            s = rng.exponential(size=n)
            for a in (0.01, 0.05, 0.1, 0.25, 0.5):
                w = weighted_conformal_quantiles(s, np.ones(n), np.ones(3), a)
                ref = conformal_quantile(s, a)
                self.assertTrue(np.all(w == ref) or (np.all(np.isinf(w)) and math.isinf(ref)), (n, a, w, ref))

    def test_corrects_covariate_shift_where_unweighted_fails(self):
        # score scale grows with x. Calibrate on x~U(0,1); test on x~Beta(3,1) (density ratio 3x^2).
        rng = np.random.default_rng(5)
        n = 20000
        xc = rng.uniform(0, 1, n)
        sc = (0.2 + 2.0 * xc) * np.abs(rng.standard_normal(n))
        xt = rng.beta(3, 1, 60000)
        st = (0.2 + 2.0 * xt) * np.abs(rng.standard_normal(60000))
        q_unw = conformal_quantile(sc, 0.1)
        cov_unw = np.mean(st <= q_unw)
        q_w = weighted_conformal_quantiles(sc, 3 * xc**2, 3 * xt[:2000] ** 2, 0.1)
        # test-point-specific thresholds: evaluate on the first 2000 test points
        cov_w = np.mean(st[:2000] <= q_w)
        self.assertLess(cov_unw, 0.85, "sanity: the shift really breaks unweighted conformal")
        self.assertGreaterEqual(cov_w, 0.9 - 0.02)
        self.assertLessEqual(cov_w, 0.9 + 0.03)

    def test_rejects_bad_weights(self):
        with self.assertRaises(ValueError):
            weighted_conformal_quantiles([1.0, 2.0], [1.0, -1.0], [1.0], 0.1)
        with self.assertRaises(ValueError):
            weighted_conformal_quantiles([1.0, 2.0], [1.0, float("nan")], [1.0], 0.1)
        with self.assertRaises(ValueError):
            weighted_conformal_quantiles([1.0, 2.0], [1.0], [1.0], 0.1)


class TestAdaptiveAndDiagnostics(unittest.TestCase):
    def test_effective_sample_size_bounds(self):
        self.assertAlmostEqual(effective_sample_size(np.ones(50)), 50.0, places=10)
        one_hot = np.zeros(50)
        one_hot[0] = 10.0
        self.assertAlmostEqual(effective_sample_size(one_hot), 1.0, places=10)
        self.assertEqual(effective_sample_size(np.zeros(10)), 0.0)
        with self.assertRaises(ValueError):
            effective_sample_size([-1.0, 2.0])

    def test_aci_recovers_coverage_after_abrupt_scale_shock(self):
        rng = np.random.default_rng(42)
        window = 200
        pre = np.abs(rng.standard_normal(window + 200))
        post = 3.5 * np.abs(rng.standard_normal(800))
        stream = np.concatenate([pre, post])
        q_static = conformal_quantile(pre[:window], 0.1)
        static_post_cov = np.mean(post <= q_static)
        aci = adaptive_conformal_online(stream, alpha=0.1, gamma=0.05, window=window)
        aci_post_cov = np.mean(~aci["errors"][200:])
        self.assertLess(static_post_cov, 0.55)
        self.assertGreaterEqual(aci_post_cov, 0.85)
        self.assertTrue(np.all((aci["alphas"] >= -0.05) & (aci["alphas"] <= 1.05)))

    def test_aci_rejects_bad_params(self):
        with self.assertRaises(ValueError):
            adaptive_conformal_online(np.ones(20), alpha=0.1, gamma=0.0, window=5)
        with self.assertRaises(ValueError):
            adaptive_conformal_online(np.ones(5), alpha=0.1, gamma=0.05, window=5)


if __name__ == "__main__":
    unittest.main()
