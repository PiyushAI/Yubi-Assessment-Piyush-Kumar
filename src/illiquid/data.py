"""Synthetic corporate-bond market (no real illiquid-bond data is available offline).

Data-generating process (all randomness flows from explicit ``numpy`` generators):
  price = PV(cash flows; Nelson-Siegel zero + credit spread + liquidity premium) + noise
  * credit spread grows exponentially with rating score (1 = best ... 10 = worst)
  * liquidity premium rises with days-since-last-trade and falls with issue size
  * noise is heavy-tailed (Student-t, 5 dof, unit variance) and heteroscedastic:
    scale grows with maturity, illiquidity and a *latent* illiquidity shock the
    model cannot observe directly (only through the noisy bid-ask proxy)

A ``World`` fixes the pricing-date curve paths once, so every split (train /
calibration / test) is an i.i.d. draw from the same distribution -- the
exchangeability assumption that the conformal guarantee needs.

``sample_shifted`` draws from an exponentially-tilted version of the same market
(more illiquid, lower-rated bonds) by *exact* rejection sampling with an analytic
envelope, so the covariate shift is real and known while P(y|x) is unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .curve import present_value
from .schema import Table

RATING_P = np.array([8, 12, 14, 16, 14, 12, 10, 6, 5, 3], dtype=float)
RATING_P /= RATING_P.sum()
SECTOR_BPS = np.array([0.0, 10.0, 25.0, -5.0, 40.0])
N_DATES = 250
MAX_DAYS = 720.0

# tilt features: z_rating in [-1.75, 2.75]; z_liq in [-2.0833.., 3.4..] (see _tilt_logweight)
_ZR = (-1.75, 2.75)
_ZL = ((0.0 - 2.5) / 1.2, (np.log1p(MAX_DAYS) - 2.5) / 1.2)


@dataclass(frozen=True)
class World:
    curves: np.ndarray            # (N_DATES, 3) Nelson-Siegel parameters per pricing date

    @staticmethod
    def make(seed: int) -> "World":
        rng = np.random.default_rng(seed)
        mean = np.array([0.045, -0.015, 0.010])
        sd = np.array([0.012, 0.010, 0.012])
        out = np.empty((N_DATES, 3))
        out[0] = mean
        for i in range(1, N_DATES):
            out[i] = mean + 0.97 * (out[i - 1] - mean) + sd * np.sqrt(1 - 0.97**2) * rng.standard_normal(3)
        out[:, 0] = np.clip(out[:, 0], 0.005, None)
        return World(curves=out)


def generate_market(n: int, rng: np.random.Generator, world: World) -> Table:
    date = rng.integers(0, N_DATES, size=n)
    b0, b1, b2 = world.curves[date].T

    rating = rng.choice(np.arange(1, 11), size=n, p=RATING_P).astype(float)
    sector = rng.integers(0, len(SECTOR_BPS), size=n).astype(float)
    maturity = np.round(rng.uniform(0.25, 15.0, size=n) * 12) / 12     # month grid
    rate_pct = 100.0 * (b0 + 0.01 + 0.004 * (rating - 1) + 0.004 * rng.standard_normal(n))
    coupon = np.clip(np.round(rate_pct * 4.0) / 4.0, 0.0, None)         # percent, 25bp steps
    size = np.clip(np.exp(rng.normal(5.5, 0.9, size=n)), 10.0, None)   # USD mm

    u = rng.standard_normal(n)                                           # latent illiquidity shock
    days = np.clip(
        np.exp(1.3 + 0.28 * (rating - 1) - 0.25 * np.log(size / 300.0) + 0.6 * u + rng.normal(0, 0.7, n)),
        0.0, MAX_DAYS)
    liq = np.clip(np.log1p(days) / np.log1p(365.0), 0.0, 1.0)
    trades = rng.poisson(30.0 * np.exp(-days / 30.0) + 0.1).astype(float)
    bid_ask = np.clip(5.0 + 40.0 * liq + 6.0 * u + rng.normal(0, 3.0, n), 1.0, None)
    bid_ask[rng.random(n) < 0.08] = np.nan                               # missing quotes

    spread_bps = 18.0 * np.exp(0.33 * (rating - 1)) * (1 + 0.03 * maturity) + SECTOR_BPS[sector.astype(int)]
    liq_prem_bps = 4.0 + 18.0 * liq + 12.0 / np.sqrt(size / 50.0)
    spread = (spread_bps + liq_prem_bps) / 1e4
    clean_pv = present_value(coupon, maturity, b0, b1, b2, spread)

    sigma = 0.10 * (0.5 + maturity / 10.0) * (1 + 0.9 * liq) * (1 + 0.12 * (rating - 1)) * np.exp(0.25 * u)
    eps = rng.standard_t(5, size=n) / np.sqrt(5.0 / 3.0)
    price = np.maximum(clean_pv + sigma * eps, 0.01)

    return Table(
        coupon=coupon, maturity=maturity, rating=rating, sector=sector, issue_size_mm=size,
        days_since_trade=days, trades_30d=trades, bid_ask_bps=bid_ask,
        curve_b0=b0, curve_b1=b1, curve_b2=b2, price=price,
    )


def _tilt_logweight(t: Table, theta: tuple[float, float]) -> np.ndarray:
    z_rating = (t["rating"] - 4.5) / 2.0
    z_liq = (np.log1p(t["days_since_trade"]) - 2.5) / 1.2
    return theta[0] * z_rating + theta[1] * z_liq


def _tilt_cap(theta: tuple[float, float]) -> float:
    """Analytic upper bound of theta . z over the support (needed for exact rejection)."""
    return max(theta[0] * _ZR[0], theta[0] * _ZR[1]) + max(theta[1] * _ZL[0], theta[1] * _ZL[1])


def sample_shifted(n: int, rng: np.random.Generator, world: World,
                   theta: tuple[float, float] = (0.6, 0.6)) -> Table:
    """Exact exponential-tilt sample: dQ/dP is proportional to exp(theta . z)."""
    cap = _tilt_cap(theta)
    kept: list[Table] = []
    have = 0
    while have < n:
        pool = generate_market(60_000, rng, world)
        keep = rng.random(len(pool["price"])) < np.exp(_tilt_logweight(pool, theta) - cap)
        sub = pool.take(np.flatnonzero(keep))
        kept.append(sub)
        have += len(sub["price"])
    return Table.concat(kept).take(np.arange(n))
