"""Column schema, a tiny column-store ``Table`` and strict input validation."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

# Required to price (a bad value here is a hard error: it makes the benchmark price undefined)
CORE = ("coupon", "maturity", "curve_b0", "curve_b1", "curve_b2")
# Optional / noisy: NaN is allowed and handled natively by the model
OPTIONAL = ("rating", "sector", "issue_size_mm", "days_since_trade", "trades_30d", "bid_ask_bps")
FEATURE_COLUMNS = CORE + OPTIONAL
LABEL = "price"
N_SECTORS = 5


class Table:
    """Immutable-ish dict of equal-length float64 columns."""

    def __init__(self, **cols):
        self._c = {k: np.asarray(v, dtype=float) for k, v in cols.items()}
        lens = {len(v) for v in self._c.values()}
        if len(lens) > 1:
            raise ValueError(f"columns have different lengths: {lens}")

    def __getitem__(self, k):
        return self._c[k]

    def __contains__(self, k):
        return k in self._c

    def __len__(self):
        return len(next(iter(self._c.values()))) if self._c else 0

    @property
    def columns(self):
        return tuple(self._c)

    def take(self, idx) -> "Table":
        idx = np.asarray(idx)
        return Table(**{k: v[idx] for k, v in self._c.items()})

    def drop(self, *names) -> "Table":
        return Table(**{k: v for k, v in self._c.items() if k not in names})

    def with_column(self, name, values) -> "Table":
        return Table(**{**self._c, name: values})

    @staticmethod
    def concat(tables) -> "Table":
        tables = list(tables)
        return Table(**{k: np.concatenate([t[k] for t in tables]) for k in tables[0].columns})

    @staticmethod
    def from_csv(path) -> "Table":
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"{path}: no data rows")
        cols = {k: [] for k in rows[0]}
        for r in rows:
            for k, v in r.items():
                cols[k].append(np.nan if v is None or v.strip() == "" else float(v))
        return Table(**cols)

    def to_csv(self, path, fmt="{:.6f}") -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(self.columns)
            for i in range(len(self)):
                w.writerow(["" if np.isnan(self._c[k][i]) else fmt.format(self._c[k][i]) for k in self.columns])


def validate_features(t: Table) -> Table:
    """Reject unusable rows loudly; sanitise (never silently drop) optional fields.

    * core fields must be present, finite, and in range  -> ValueError
    * optional fields may be NaN; impossible values (negative size, rating
      outside 1..10, unknown sector, +/-inf) are converted to NaN so the model
      treats them as *missing* rather than as an extreme-but-trusted number.
    """
    missing = [c for c in CORE if c not in t]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    for c in CORE:
        if not np.all(np.isfinite(t[c])):
            raise ValueError(f"column '{c}' contains NaN/inf")
    if np.any(t["maturity"] <= 0) or np.any(t["maturity"] > 100):
        raise ValueError("maturity must be in (0, 100] years")
    if np.any(t["coupon"] < 0) or np.any(t["coupon"] > 100):
        raise ValueError("coupon must be in [0, 100] percent")

    cleaned = {c: t[c] for c in CORE}
    n = len(t)
    for c in OPTIONAL:
        v = t[c].copy() if c in t else np.full(n, np.nan)
        v[~np.isfinite(v)] = np.nan
        if c == "rating":
            v[(v < 1) | (v > 10)] = np.nan
        elif c == "sector":
            v[(v < 0) | (v >= N_SECTORS) | (v != np.floor(v))] = np.nan
        elif c in ("issue_size_mm", "days_since_trade", "trades_30d", "bid_ask_bps"):
            v[v < 0] = np.nan
            if c == "issue_size_mm":
                v[v == 0] = np.nan
        cleaned[c] = v
    return Table(**cleaned)
