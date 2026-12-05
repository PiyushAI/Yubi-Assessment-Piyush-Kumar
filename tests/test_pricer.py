"""System invariants for the full pricer (small fixture so the suite stays fast)."""
import math
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np

from illiquid.cli import build_splits
from illiquid.data import World, generate_market, sample_shifted
from illiquid.evaluate import repeated_split_coverage
from illiquid.model import METHODS, IlliquidPricer, _features, liquidity_bucket
from illiquid.schema import LABEL, Table, validate_features

SIZES = dict(train=2500, cal=1500, test=1500, shift=1500)
SEED = 11
ALPHA = 0.1
CONFORMAL = ("absolute", "split", "mondrian", "weighted")


def setUpModule():
    global train, cal, test, shift, pricer
    train, cal, test, shift = build_splits(SEED, SIZES)
    pricer = IlliquidPricer(seed=SEED).fit(train).calibrate(cal).fit_shift(shift.drop(LABEL))


def one_bond(**over):
    base = dict(coupon=5.0, maturity=5.0, curve_b0=0.045, curve_b1=-0.015, curve_b2=0.01, rating=5.0,
                sector=1.0, issue_size_mm=300.0, days_since_trade=20.0, trades_30d=2.0, bid_ask_bps=25.0)
    base.update(over)
    return Table(**{k: [v] for k, v in base.items()})


class TestIntervalInvariants(unittest.TestCase):
    def test_ordering_finiteness_and_floor(self):
        for tbl in (test, shift):
            for m in METHODS:
                e = pricer.predict_interval(tbl, ALPHA, m)
                self.assertTrue(np.all(np.isfinite(e.point)) and np.all(np.isfinite(e.lo)) and np.all(np.isfinite(e.hi)), m)
                self.assertTrue(np.all(e.lo <= e.point) and np.all(e.point <= e.hi), m)
                self.assertTrue(np.all(e.lo >= 0.0), m)
                self.assertTrue(np.all(e.sigma > 0), m)

    def test_marginal_coverage_in_distribution(self):
        y = test[LABEL]
        for m in ("split", "mondrian"):
            e = pricer.predict_interval(test, ALPHA, m)
            cov = np.mean((y >= e.lo) & (y <= e.hi))
            self.assertGreaterEqual(cov, 0.90 - 0.035, m)       # n=1500 -> se ~ .008 (+ calibration noise)
            self.assertLessEqual(cov, 0.90 + 0.05, m)           # not degenerate-wide

    def test_coverage_under_covariate_shift_for_weighted_and_normalised(self):
        y = shift[LABEL]
        for m in ("split", "weighted"):
            e = pricer.predict_interval(shift, ALPHA, m)
            cov = np.mean((y >= e.lo) & (y <= e.hi))
            self.assertGreaterEqual(cov, 0.90 - 0.04, m)

    def test_constant_width_baseline_breaks_under_shift(self):
        # documents WHY normalisation is used: if this stops failing the shift scenario is too weak
        y = shift[LABEL]
        e = pricer.predict_interval(shift, ALPHA, "absolute")
        self.assertLess(np.mean((y >= e.lo) & (y <= e.hi)), 0.85)

    def test_nested_intervals_across_confidence_levels(self):
        for m in CONFORMAL:
            prev = None
            for a in (0.30, 0.20, 0.10, 0.05, 0.02):            # decreasing alpha = higher confidence
                e = pricer.predict_interval(test, a, m)
                if prev is not None:
                    self.assertTrue(np.all(e.lo <= prev.lo + 1e-12) and np.all(e.hi >= prev.hi - 1e-12), (m, a))
                prev = e

    def test_per_liquidity_bucket_validity_over_random_splits(self):
        pool = Table.concat([cal, test])
        pt, sg, bk = pricer.point_and_sigma(pool)
        r = repeated_split_coverage(pool[LABEL], pt, sg, bk, ALPHA, n_cal=1500, reps=200, rng=np.random.default_rng(0))
        self.assertGreaterEqual(r["split"]["mean"], 0.90 - 0.01)
        self.assertGreaterEqual(r["mondrian"]["mean"], 0.90 - 0.01)
        for name, s in r["mondrian_by_bucket"].items():
            self.assertGreaterEqual(s["mean"], 0.90 - 0.015, name)

    def test_density_ratio_is_self_normalised(self):
        w = pricer._cal_w
        self.assertTrue(np.all(w > 0) and np.all(np.isfinite(w)))
        self.assertTrue(0.85 < w.mean() < 1.15, w.mean())       # E_P[dQ/dP] = 1


    def test_density_ratio_normalisation_with_unequal_sample_sizes(self):
        # E_P[w] = 1 must hold even when n_target != n_cal (guards the n_cal / n_target correction)
        small_target = shift.take(np.arange(300))
        large_target = Table.concat([shift, shift, shift])          # 4500 rows
        for target in (small_target, large_target):
            p = IlliquidPricer(seed=SEED).fit(train).calibrate(cal).fit_shift(target.drop(LABEL))
            self.assertTrue(0.8 < p._cal_w.mean() < 1.25, (len(target), p._cal_w.mean()))


class TestLeakageAndDeterminism(unittest.TestCase):
    def test_splits_are_disjoint(self):
        key = lambda t: set(zip(np.round(t["price"], 9), np.round(t["maturity"], 6), np.round(t["issue_size_mm"], 6)))
        k = [key(t) for t in (train, cal, test)]
        self.assertFalse(k[0] & k[1] or k[0] & k[2] or k[1] & k[2])

    def test_shifted_sample_is_actually_shifted(self):
        self.assertGreater(shift["rating"].mean(), test["rating"].mean() + 0.5)
        self.assertGreater(np.nanmean(np.log1p(shift["days_since_trade"])), np.nanmean(np.log1p(test["days_since_trade"])) + 0.3)

    def test_same_seed_is_bit_identical(self):
        p2 = IlliquidPricer(seed=SEED).fit(train).calibrate(cal)
        a = pricer.predict_interval(test, ALPHA, "mondrian")
        b = p2.predict_interval(test, ALPHA, "mondrian")
        for f in ("point", "lo", "hi", "sigma"):
            self.assertTrue(np.array_equal(getattr(a, f), getattr(b, f)), f)

    def test_prediction_is_row_independent(self):
        # a row's interval must not depend on which other rows are in the batch
        full = pricer.predict_interval(test, ALPHA, "mondrian")
        idx = np.array([5, 700, 33])
        part = pricer.predict_interval(test.take(idx), ALPHA, "mondrian")
        np.testing.assert_array_equal(full.lo[idx], part.lo)
        np.testing.assert_array_equal(full.hi[idx], part.hi)


class TestEdgeAndAdversarialInputs(unittest.TestCase):
    def test_missing_optional_fields_still_finite(self):
        cols = ("rating", "sector", "issue_size_mm", "days_since_trade", "trades_30d", "bid_ask_bps")
        e = pricer.predict_interval(one_bond(**{c: float("nan") for c in cols}), ALPHA)
        self.assertTrue(np.all(np.isfinite([e.point, e.lo, e.hi])))
        # unknown staleness is bucketed as the most conservative (illiquid) bucket
        self.assertEqual(int(liquidity_bucket(np.array([np.nan]))[0]), 2)

    def test_absent_optional_columns_equal_all_nan_columns(self):
        t = one_bond()
        stripped = t.drop("rating", "sector", "issue_size_mm", "days_since_trade", "trades_30d", "bid_ask_bps")
        e1 = pricer.predict_interval(stripped, ALPHA)
        e2 = pricer.predict_interval(one_bond(**{c: float("nan") for c in
                                     ("rating", "sector", "issue_size_mm", "days_since_trade", "trades_30d", "bid_ask_bps")}), ALPHA)
        np.testing.assert_array_equal(e1.hi, e2.hi)

    def test_impossible_optional_values_are_treated_as_missing(self):
        junk = one_bond(rating=99.0, sector=17.0, issue_size_mm=-5.0, days_since_trade=-3.0,
                        trades_30d=float("inf"), bid_ask_bps=-1.0)
        nan = one_bond(rating=float("nan"), sector=float("nan"), issue_size_mm=float("nan"),
                       days_since_trade=float("nan"), trades_30d=float("nan"), bid_ask_bps=float("nan"))
        a, b = pricer.predict_interval(junk, ALPHA), pricer.predict_interval(nan, ALPHA)
        np.testing.assert_array_equal(a.lo, b.lo)
        np.testing.assert_array_equal(a.hi, b.hi)

    def test_invalid_core_fields_are_rejected_not_imputed(self):
        for over in (dict(maturity=0.0), dict(maturity=-2.0), dict(maturity=float("nan")), dict(maturity=500.0),
                     dict(coupon=-1.0), dict(coupon=150.0), dict(coupon=100.5), dict(maturity=100.5), dict(coupon=float("nan")), dict(curve_b0=float("nan")),
                     dict(curve_b1=float("inf"))):
            with self.assertRaises(ValueError, msg=str(over)):
                pricer.predict_interval(one_bond(**over), ALPHA)
        with self.assertRaises(ValueError):
            pricer.predict_interval(one_bond().drop("curve_b0"), ALPHA)

    def test_extreme_but_valid_bonds(self):
        cases = [dict(maturity=0.01), dict(maturity=0.0833), dict(maturity=60.0), dict(coupon=0.0),
                 dict(coupon=30.0), dict(rating=10.0, days_since_trade=720.0, issue_size_mm=10.0),
                 dict(rating=1.0, days_since_trade=0.0, issue_size_mm=1e6), dict(curve_b0=0.0, curve_b1=0.0, curve_b2=0.0),
                 dict(curve_b0=0.25, curve_b1=-0.2, curve_b2=0.1)]
        for over in cases:
            for m in METHODS:
                e = pricer.predict_interval(one_bond(**over), ALPHA, m)
                self.assertTrue(np.all(np.isfinite([e.point, e.lo, e.hi])), (over, m))
                self.assertTrue(e.lo[0] <= e.point[0] <= e.hi[0] and e.lo[0] >= 0, (over, m))

    def test_calibration_set_too_small_yields_unbounded_interval(self):
        tiny = IlliquidPricer(seed=SEED).fit(train).calibrate(cal.take(np.arange(5)))
        e = tiny.predict_interval(test.take(np.arange(10)), 0.1, "split")
        self.assertTrue(np.all(np.isinf(e.hi)), "n=5 cannot support 90% coverage -> must be unbounded")
        self.assertTrue(np.all(e.lo == 0.0))

    def test_empty_liquidity_bucket_is_unbounded(self):
        liquid_only = cal.take(np.flatnonzero(cal["days_since_trade"] < 7))
        p = IlliquidPricer(seed=SEED).fit(train).calibrate(liquid_only)
        e = p.predict_interval(one_bond(days_since_trade=300.0), 0.1, "mondrian")
        self.assertTrue(math.isinf(e.hi[0]))

    def test_unusable_labels_rejected(self):
        bad = train.with_column("price", np.where(np.arange(len(train)) == 3, np.nan, train["price"]))
        with self.assertRaises(ValueError):
            IlliquidPricer(seed=1).fit(bad)

    def test_lifecycle_errors(self):
        with self.assertRaises(RuntimeError):
            IlliquidPricer().predict_interval(one_bond())
        fitted_only = IlliquidPricer(seed=1, n_folds=2).fit(train.take(np.arange(600)))
        with self.assertRaises(RuntimeError):
            fitted_only.predict_interval(one_bond())
        with self.assertRaises(RuntimeError):
            pricer_no_shift = IlliquidPricer(seed=1, n_folds=2).fit(train.take(np.arange(600))).calibrate(cal)
            pricer_no_shift.predict_interval(one_bond(), method="weighted")
        for a in (0.0, 1.0, -1.0):
            with self.assertRaises(ValueError):
                pricer.predict_interval(one_bond(), a)
        with self.assertRaises(ValueError):
            pricer.predict_interval(one_bond(), 0.1, "magic")

    def test_distribution_drift_in_curve_levels(self):
        # a rates regime never seen in training: benchmark anchoring must keep the point sane
        hi_rates = one_bond(curve_b0=0.12, curve_b1=-0.03, curve_b2=0.0)
        e = pricer.predict_interval(hi_rates, ALPHA, "mondrian")
        self.assertTrue(0.0 < e.point[0] < 100.0 * 1.2)


class TestGeneratorPrivacyOfLabels(unittest.TestCase):
    def test_world_is_reproducible(self):
        a = generate_market(50, np.random.default_rng(1), World.make(3))
        b = generate_market(50, np.random.default_rng(1), World.make(3))
        for c in a.columns:
            np.testing.assert_array_equal(np.nan_to_num(a[c], nan=-1), np.nan_to_num(b[c], nan=-1))

    def test_shift_sampler_returns_requested_n(self):
        s = sample_shifted(123, np.random.default_rng(0), World.make(0))
        self.assertEqual(len(s), 123)


class TestCompiledParityPersistenceAndConcurrency(unittest.TestCase):
    def test_compiled_fast_path_exact_parity_with_sklearn(self):
        probe = Table.concat([test.take(np.arange(40)).drop(LABEL), one_bond(sector=float("nan")), one_bond(sector=99.0)])
        X, _ = _features(validate_features(probe))
        ref_pt = pricer._point.predict(X)
        ref_sc = pricer._scale.predict(X)
        # Exercise both batch (>8 rows) and single-row (<=8 rows) compiled predictors
        np.testing.assert_allclose(pricer._point_fast.predict(X), ref_pt, rtol=0, atol=1e-12)
        np.testing.assert_allclose(pricer._scale_fast.predict(X), ref_sc, rtol=0, atol=1e-12)
        for i in range(len(X)):
            xi = X[i : i + 1]
            np.testing.assert_allclose(pricer._point_fast.predict(xi), ref_pt[i : i + 1], rtol=0, atol=1e-12)
            np.testing.assert_allclose(pricer._scale_fast.predict(xi), ref_sc[i : i + 1], rtol=0, atol=1e-12)

    def test_save_and_load_roundtrip_bit_identical(self):
        with tempfile.TemporaryDirectory() as d:
            art = Path(d) / "pricer.joblib"
            pricer.save(art)
            loaded = IlliquidPricer.load(art)
            a = pricer.predict_interval(test, ALPHA, "mondrian")
            b = loaded.predict_interval(test, ALPHA, "mondrian")
            for f in ("point", "lo", "hi", "sigma"):
                np.testing.assert_array_equal(getattr(a, f), getattr(b, f))
            bad = Path(d) / "bad.joblib"
            joblib.dump({"artifact_version": "0.0.0", "pricer": pricer}, bad)
            with self.assertRaises(ValueError):
                IlliquidPricer.load(bad)

    def test_concurrent_predict_interval_is_race_free_and_identical(self):
        ref = pricer.predict_interval(test.take(np.arange(100)), ALPHA, "mondrian")
        batches = [test.take(np.arange(100)) for _ in range(8)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            outs = list(pool.map(lambda tbl: pricer.predict_interval(tbl, ALPHA, "mondrian"), batches))
        for e in outs:
            np.testing.assert_array_equal(e.point, ref.point)
            np.testing.assert_array_equal(e.lo, ref.lo)
            np.testing.assert_array_equal(e.hi, ref.hi)

    def test_shift_diagnostics_invariants(self):
        p_id = IlliquidPricer(seed=SEED).fit(train).calibrate(cal).fit_shift(test.drop(LABEL))
        d_id = p_id.shift_diagnostics()
        p_sh = IlliquidPricer(seed=SEED).fit(train).calibrate(cal).fit_shift(shift.drop(LABEL))
        d_sh = p_sh.shift_diagnostics()
        self.assertGreater(d_id["ess_ratio"], 0.85)
        self.assertLess(d_sh["ess_ratio"], d_id["ess_ratio"])
        self.assertTrue(1.0 <= d_sh["ess"] <= d_sh["n_cal"])


if __name__ == "__main__":
    unittest.main()
