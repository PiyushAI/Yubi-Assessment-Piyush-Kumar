"""Nelson-Siegel zero curve and dirty-price present value.

Conventions (fixed, documented in SUBMISSION.md):
  * zero rates are continuously compounded, decimals (0.05 == 5%)
  * coupons are paid semiannually, coupon given as annual percent of 100 face
  * price is the DIRTY price per 100 face = PV of all remaining cash flows
    (accrued interest is therefore implicitly included, no day-count needed)
  * `maturity` is the time in years from the pricing date to the last cash flow
"""
from __future__ import annotations

import numpy as np

TAU = 2.0          # Nelson-Siegel decay, fixed so that market data is 3 numbers
FREQ = 2           # coupons per year
FACE = 100.0


def ns_zero_rate(t, b0, b1, b2, tau: float = TAU) -> np.ndarray:
    """Continuously compounded zero rate at time(s) ``t`` (years)."""
    t = np.asarray(t, dtype=float)
    x = np.maximum(t, 1e-8) / tau
    f1 = -np.expm1(-x) / x            # (1 - e^-x) / x, stable as x -> 0
    f2 = f1 - np.exp(-x)
    return b0 + b1 * f1 + b2 * f2


def present_value(coupon_pct, maturity, b0, b1, b2, spread=0.0) -> np.ndarray:
    """Vectorised dirty price per 100 face.

    ``spread`` is an additive continuously-compounded discount spread (decimal).
    With spread=0 this is the *risk-free benchmark price* the ML model anchors to.
    """
    coupon_pct = np.asarray(coupon_pct, dtype=float)
    maturity = np.asarray(maturity, dtype=float)
    if np.any(~np.isfinite(maturity)) or np.any(maturity <= 0):
        raise ValueError("maturity must be finite and > 0")
    if np.any(~np.isfinite(coupon_pct)) or np.any(coupon_pct < 0):
        raise ValueError("coupon must be finite and >= 0")
    b0, b1, b2 = (np.broadcast_to(np.asarray(v, float), maturity.shape) for v in (b0, b1, b2))
    spread = np.broadcast_to(np.asarray(spread, float), maturity.shape)

    k_max = int(np.ceil(maturity.max() * FREQ)) + 1
    k = np.arange(k_max)
    t = maturity[:, None] - k[None, :] / FREQ            # cash-flow times, descending
    live = t > 1e-12                                      # only future flows
    t_safe = np.where(live, t, 1.0)
    z = ns_zero_rate(t_safe, b0[:, None], b1[:, None], b2[:, None]) + spread[:, None]
    df = np.exp(-z * t_safe)
    coupons = (coupon_pct / FREQ)[:, None] * live * df
    principal = FACE * df[:, 0]
    return coupons.sum(axis=1) + principal
