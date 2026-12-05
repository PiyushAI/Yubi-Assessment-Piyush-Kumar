"""End-to-end: the one-command pipeline is deterministic and the CSV pricing path works."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from illiquid.cli import main, run
from illiquid.schema import Table

TINY = dict(train=1500, cal=900, test=900, shift=900)


class TestPipeline(unittest.TestCase):
    def test_metrics_json_is_byte_identical_across_runs(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            run(3, a, TINY, quiet=True, with_latency=False)
            run(3, b, TINY, quiet=True, with_latency=False)
            self.assertEqual((a / "metrics.json").read_bytes(), (b / "metrics.json").read_bytes())
            self.assertEqual((a / "calibration_curve.csv").read_bytes(), (b / "calibration_curve.csv").read_bytes())

    def test_different_seed_changes_results(self):
        with tempfile.TemporaryDirectory() as d:
            m1 = run(3, Path(d) / "a", TINY, quiet=True, with_latency=False)
            m2 = run(4, Path(d) / "b", TINY, quiet=True, with_latency=False)
            self.assertNotEqual(m1["in_distribution"]["split"]["mae"], m2["in_distribution"]["split"]["mae"])

    def test_artifacts_and_schema(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            m = run(3, out, TINY, quiet=True, with_latency=True)
            for f in ("metrics.json", "ablation.json", "calibration_curve.csv", "sample_predictions.csv", "benchmark.json"):
                self.assertTrue((out / f).exists(), f)
            loaded = json.loads((out / "metrics.json").read_text())
            self.assertEqual(set(loaded["in_distribution"]), {"absolute", "gaussian", "split", "mondrian", "weighted"})
            self.assertGreater(loaded["shift_diagnostics"]["in_distribution"]["ess_ratio"], 0.85)
            aci = loaded["non_stationary_aci"]
            self.assertGreater(aci["aci"]["post_shock_coverage"], aci["static_split"]["post_shock_coverage"])
            bench = json.loads((out / "benchmark.json").read_text())
            self.assertGreater(bench["latency"]["batch"]["bonds_per_second"], 0)
            self.assertEqual(m["alpha"], 0.1)


class TestPriceCommand(unittest.TestCase):
    def test_csv_roundtrip_with_missing_fields(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "bonds.csv", Path(d) / "out.csv"
            rows = [
                dict(coupon=5.5, maturity=7.0, curve_b0=0.045, curve_b1=-0.015, curve_b2=0.01, rating=6, sector=2,
                     issue_size_mm=150, days_since_trade=60, trades_30d=0, bid_ask_bps=45),
                dict(coupon=3.0, maturity=2.5, curve_b0=0.045, curve_b1=-0.015, curve_b2=0.01, rating="", sector="",
                     issue_size_mm="", days_since_trade="", trades_30d="", bid_ask_bps=""),
            ]
            with open(src, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            main(["price", "--input", str(src), "--output", str(dst), "--alpha", "0.2"])
            out = Table.from_csv(dst)
            self.assertEqual(len(out), 2)
            self.assertTrue(np.all(out["price_lo"] <= out["price_point"]) and np.all(out["price_point"] <= out["price_hi"]))
            self.assertTrue(np.all(out["sigma_hat"] > 0))

    def test_bad_input_file_fails_loudly(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "bad.csv"
            src.write_text("coupon,maturity,curve_b0,curve_b1,curve_b2\n5,-1,0.04,0,0\n")
            with self.assertRaises(ValueError):
                main(["price", "--input", str(src), "--output", str(Path(d) / "o.csv")])

    def test_model_persistence_and_weighted_cli(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst1, dst2 = Path(d) / "bonds.csv", Path(d) / "o1.csv", Path(d) / "o2.csv"
            mdl = Path(d) / "pricer.joblib"
            rows = [
                dict(coupon=5.5, maturity=7.0, curve_b0=0.045, curve_b1=-0.015, curve_b2=0.01, rating=6, sector=2,
                     issue_size_mm=150, days_since_trade=60, trades_30d=0, bid_ask_bps=45),
                dict(coupon=4.0, maturity=3.0, curve_b0=0.04, curve_b1=-0.01, curve_b2=0.0, rating=3, sector=1,
                     issue_size_mm=500, days_since_trade=4, trades_30d=25, bid_ask_bps=12),
            ]
            with open(src, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            main(["price", "--input", str(src), "--output", str(dst1), "--save-model", str(mdl), "--seed", "3"])
            main(["price", "--input", str(src), "--output", str(dst2), "--model", str(mdl)])
            self.assertEqual(dst1.read_bytes(), dst2.read_bytes())
            main(["price", "--input", str(src), "--output", str(dst2), "--model", str(mdl), "--method", "weighted"])
            out = Table.from_csv(dst2)
            self.assertEqual(len(out), 2)
            self.assertTrue(np.all(out["price_lo"] <= out["price_point"]) and np.all(out["price_point"] <= out["price_hi"]))


class TestAblation(unittest.TestCase):
    def test_benchmark_only_is_far_worse_than_learned_models(self):
        from illiquid.ablation import run_ablation
        r = run_ablation(seed=3, n_train=1500, n_test=800)
        for scen in r.values():
            self.assertLess(scen["mae_anchored_gbm"], scen["mae_benchmark_only"] / 5)
            self.assertLess(scen["mae_unanchored_gbm"], scen["mae_benchmark_only"] / 5)


if __name__ == "__main__":
    unittest.main()
