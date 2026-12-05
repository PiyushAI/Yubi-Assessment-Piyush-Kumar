"""Numerical-parity invariants for the deterministic benchmark price."""
import math
import unittest

import numpy as np

from illiquid.curve import ns_zero_rate, present_value


class TestPresentValue(unittest.TestCase):
    def test_zero_coupon_flat_curve_exact(self):
        for y in (0.0, 0.01, 0.05, 0.12):
            for T in (0.25, 1.0, 7.5, 30.0):
                pv = present_value([0.0], [T], [y], [0.0], [0.0])[0]
                self.assertAlmostEqual(pv, 100 * math.exp(-y * T), places=10)

    def test_par_bond_prices_at_par(self):
        # flat continuous yield y, semiannual coupon c = 200*(e^{y/2}-1) per 100  => PV == 100 exactly
        for y in (0.02, 0.05, 0.09):
            c = 200 * math.expm1(y / 2)
            for T in (0.5, 1.0, 5.0, 12.5):
                pv = present_value([c], [T], [y], [0.0], [0.0])[0]
                self.assertAlmostEqual(pv, 100.0, places=9)

    def test_maturity_on_coupon_date_has_no_zero_time_flow(self):
        T, c, y = 0.5, 6.0, 0.04
        pv = present_value([c], [T], [y], [0.0], [0.0])[0]
        self.assertAlmostEqual(pv, (100 + c / 2) * math.exp(-y * T), places=10)

    def test_stub_period_uses_full_next_coupon(self):
        # dirty price: T=0.8 -> flows at 0.8 (principal+coupon) and 0.3 (coupon)
        T, c, y = 0.8, 5.0, 0.03
        expected = (c / 2) * math.exp(-y * 0.3) + (100 + c / 2) * math.exp(-y * 0.8)
        self.assertAlmostEqual(present_value([c], [T], [y], [0], [0])[0], expected, places=10)

    def test_monotonicity(self):
        base = dict(coupon_pct=[5.0] * 3, maturity=[6.0] * 3, b0=0.04, b1=-0.01, b2=0.01)
        pv = present_value(**base, spread=np.array([0.0, 0.01, 0.02]))
        self.assertTrue(np.all(np.diff(pv) < 0), "price must fall as spread rises")
        pv_c = present_value([2.0, 4.0, 6.0], [6.0] * 3, 0.04, -0.01, 0.01)
        self.assertTrue(np.all(np.diff(pv_c) > 0), "price must rise with coupon")

    def test_vectorised_equals_scalar_loop(self):
        rng = np.random.default_rng(0)
        n = 200
        c, T = rng.uniform(0, 10, n), np.round(rng.uniform(0.1, 20, n) * 12) / 12
        b0, b1, b2 = rng.uniform(0.01, 0.08, n), rng.uniform(-0.03, 0.03, n), rng.uniform(-0.02, 0.02, n)
        sp = rng.uniform(0, 0.05, n)
        vec = present_value(c, T, b0, b1, b2, sp)
        loop = np.array([present_value([c[i]], [T[i]], [b0[i]], [b1[i]], [b2[i]], [sp[i]])[0] for i in range(n)])
        np.testing.assert_allclose(vec, loop, rtol=0, atol=1e-10)

    def test_short_end_limit_is_finite(self):
        z = ns_zero_rate(np.array([0.0, 1e-12, 1e-6]), 0.04, -0.01, 0.02)
        self.assertTrue(np.all(np.isfinite(z)))
        self.assertAlmostEqual(z[0], 0.04 - 0.01, places=7)     # f1 -> 1, f2 -> 0

    def test_invalid_inputs_raise(self):
        bad = [dict(coupon_pct=[5.0], maturity=[0.0]), dict(coupon_pct=[5.0], maturity=[-1.0]),
               dict(coupon_pct=[5.0], maturity=[float("nan")]), dict(coupon_pct=[-1.0], maturity=[5.0]),
               dict(coupon_pct=[float("inf")], maturity=[5.0])]
        for kw in bad:
            with self.assertRaises(ValueError):
                present_value(**kw, b0=0.04, b1=0.0, b2=0.0)


if __name__ == "__main__":
    unittest.main()
