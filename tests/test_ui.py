"""Headless unit and invariant tests for the Streamlit workbench helpers."""
import math
import unittest
from pathlib import Path

from illiquid.cli import build_splits
from illiquid.model import METHODS, IlliquidPricer
from illiquid.schema import LABEL
from illiquid.ui_helpers import (
    build_sensitivity_sweep,
    build_yield_curve_rows,
    load_results_bundle,
    price_single_bond_all_methods,
    run_batch_csv_pricing,
    run_interactive_aci_trace,
)

SEED = 11
SIZES = dict(train=1800, cal=900, test=600, shift=600)


def setUpModule():
    global pricer
    tr, cal, _, sh = build_splits(SEED, SIZES)
    pricer = IlliquidPricer(seed=SEED).fit(tr).calibrate(cal).fit_shift(sh.drop(LABEL))


class TestUIHelpers(unittest.TestCase):
    def _base_bond(self):
        return {
            "coupon": 6.0,
            "maturity": 6.5,
            "curve_b0": 0.045,
            "curve_b1": -0.015,
            "curve_b2": 0.010,
            "rating": 6.0,
            "sector": 1.0,
            "issue_size_mm": 200.0,
            "days_since_trade": 65.0,
            "trades_30d": 2.0,
            "bid_ask_bps": 35.0,
        }

    def test_price_single_bond_all_methods_invariants(self):
        res = price_single_bond_all_methods(pricer, self._base_bond(), alpha=0.1)
        self.assertEqual(res["liquidity_bucket"], "illiquid")
        self.assertEqual([r["method"] for r in res["methods"]], list(METHODS))
        for r in res["methods"]:
            self.assertTrue(0.0 <= r["lo"] <= r["point"] <= r["hi"])
            self.assertGreater(r["sigma_hat"], 0.0)

    def test_price_single_bond_with_missing_optional_fields(self):
        bond = self._base_bond()
        for k in ("rating", "sector", "issue_size_mm", "days_since_trade", "trades_30d", "bid_ask_bps"):
            bond[k] = math.nan
        res = price_single_bond_all_methods(pricer, bond, alpha=0.1)
        self.assertEqual(res["liquidity_bucket"], "illiquid")
        for r in res["methods"]:
            self.assertTrue(math.isfinite(r["point"]) and math.isfinite(r["lo"]) and math.isfinite(r["hi"]))

    def test_yield_curve_and_sensitivity_sweeps(self):
        yc = build_yield_curve_rows(0.045, -0.015, 0.010)
        self.assertGreater(len(yc), 5)
        for p in ("days_since_trade", "rating", "delta_b0_bps"):
            rows = build_sensitivity_sweep(pricer, self._base_bond(), 0.1, "mondrian", p)
            self.assertGreaterEqual(len(rows), 8)
            for row in rows:
                self.assertTrue(0.0 <= row["lo"] <= row["point"] <= row["hi"])
        # Higher rate shock must monotonically reduce risk-free benchmark PV
        pv_rows = build_sensitivity_sweep(pricer, self._base_bond(), 0.1, "mondrian", "delta_b0_bps")
        self.assertGreater(pv_rows[0]["benchmark_pv"], pv_rows[-1]["benchmark_pv"])

    def test_batch_csv_pricing_sanitizes_and_rejects_bad_core(self):
        good_csv = (
            "coupon,maturity,curve_b0,curve_b1,curve_b2,rating,days_since_trade\n"
            "5.5,7.0,0.045,-0.015,0.01,99,-4\n"
            "4.0,3.0,0.040,-0.010,0.00,3,5\n"
        ).encode("utf-8")
        enriched, summary, out_bytes = run_batch_csv_pricing(pricer, good_csv, alpha=0.1, method="weighted")
        self.assertEqual(summary["n_bonds"], 2)
        self.assertEqual(summary["sanitized_optional_cells"], 2)
        self.assertEqual(len(enriched), 2)
        self.assertIn(b"price_point", out_bytes)

        bad_csv = b"coupon,maturity,curve_b0,curve_b1,curve_b2\n5.0,-2.0,0.04,0,0\n"
        with self.assertRaises(ValueError):
            run_batch_csv_pricing(pricer, bad_csv, alpha=0.1, method="mondrian")

    def test_interactive_aci_trace_recovers_after_shock(self):
        tr = run_interactive_aci_trace(seed=7, alpha=0.1, gamma=0.05, window=250, shock_mult=2.2)
        self.assertGreater(tr["aci_post_cov"], tr["static_post_cov"])
        self.assertGreater(len(tr["trajectory"]), 500)

    def test_load_results_bundle(self):
        res_dir = Path(__file__).resolve().parents[1] / "results"
        if (res_dir / "metrics.json").exists():
            bundle = load_results_bundle(res_dir)
            self.assertIn("metrics", bundle)
            self.assertIn("calibration_curve", bundle)


if __name__ == "__main__":
    unittest.main()
