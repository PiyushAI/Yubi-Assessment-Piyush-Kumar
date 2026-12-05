"""Illiquid-bond pricer: point estimate + calibrated price interval.

Pipeline (see SUBMISSION.md section 4):
  1. benchmark   b(x)  = risk-free PV from the supplied Nelson-Siegel curve   (exact, deterministic)
  2. point model f(x)  = HistGradientBoosting on the residual  y - b(x)         -> y_hat = b + f
  3. scale model g(x)  = HistGradientBoosting on out-of-fold |y - y_hat|        -> sigma_hat > 0
  4. calibrate  s_i    = |y_i - y_hat_i| / sigma_hat_i on a HELD-OUT calibration set
  5. interval   y_hat -/+ q * sigma_hat,   q = conformal quantile of the s_i
     (global "split", per-liquidity-bucket "mondrian", or density-ratio "weighted")
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .conformal import (conformal_quantile, effective_sample_size,
                        mondrian_quantiles, weighted_conformal_quantiles)
from .curve import ns_zero_rate, present_value
from .schema import LABEL, N_SECTORS, Table, validate_features

METHODS = ("split", "mondrian", "weighted", "gaussian", "absolute")
BUCKET_EDGES_DAYS = (7.0, 45.0)      # <7d liquid | 7-45d semi-liquid | >45d (or unknown) illiquid
BUCKET_NAMES = ("liquid", "semi", "illiquid")
W_CLIP = (1e-2, 50.0)                # density-ratio clipping (documented trade-off)
ARTIFACT_VERSION = "1.1.0"

# Precomputed Nelson-Siegel slope weights at t=10y and t=2y (tau=2.0)
_F1_10 = float(-math.expm1(-5.0) / 5.0)
_F2_10 = _F1_10 - math.exp(-5.0)
_F1_2 = float(-math.expm1(-1.0) / 1.0)
_F2_2 = _F1_2 - math.exp(-1.0)
_SLOPE_DF1 = _F1_10 - _F1_2
_SLOPE_DF2 = _F2_10 - _F2_2


@dataclass(frozen=True)
class PriceEstimate:
    point: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    sigma: np.ndarray
    alpha: float
    method: str

    @property
    def width(self) -> np.ndarray:
        return self.hi - self.lo


def liquidity_bucket(days: np.ndarray) -> np.ndarray:
    d = np.where(np.isnan(days), np.inf, days)       # unknown staleness -> most conservative bucket
    return np.digitize(d, BUCKET_EDGES_DAYS).astype(int)


def _features(t: Table) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, benchmark price). Pure function of the validated table."""
    b0, b1, b2 = t["curve_b0"], t["curve_b1"], t["curve_b2"]
    b = present_value(t["coupon"], t["maturity"], b0, b1, b2)
    with np.errstate(invalid="ignore", divide="ignore"):
        log_size = np.log(t["issue_size_mm"])
        log_days = np.log1p(t["days_since_trade"])
    X = np.column_stack([
        t["coupon"], t["maturity"], t["rating"], t["sector"], log_size, log_days,
        t["trades_30d"], t["bid_ask_bps"],
        ns_zero_rate(t["maturity"], b0, b1, b2),     # benchmark yield at maturity
        b1 * _SLOPE_DF1 + b2 * _SLOPE_DF2,           # 10y - 2y curve slope
        b,
    ])
    return X, b


_CAT_MASK = [False, False, False, True, False, False, False, False, False, False, False]
_SHIFT_COLS = [1, 2, 4, 5, 6, 7]      # maturity, rating, log_size, log_days, trades, bid_ask


def _hgb(seed: int, **kw) -> HistGradientBoostingRegressor:
    params = dict(max_iter=250, learning_rate=0.06, max_leaf_nodes=24, min_samples_leaf=40,
                  l2_regularization=1.0, early_stopping=False, random_state=seed,
                  categorical_features=_CAT_MASK)
    params.update(kw)
    return HistGradientBoostingRegressor(**params)


class _CompiledHGB:
    """Bit-identical fast inference wrapper eliminating per-call sklearn dispatch overhead."""

    def __init__(self, model: HistGradientBoostingRegressor):
        self._model = model
        self._base = float(model._baseline_prediction.item())
        enc = model._preprocessor.named_transformers_["encoder"]
        cats = enc.categories_[0]
        # Valid sector values are integers in 0..N_SECTORS-1; unseen/NaN map to NaN
        lut = [math.nan] * N_SECTORS
        for code, val in enumerate(cats):
            if np.isfinite(val) and 0 <= int(val) < N_SECTORS:
                lut[int(val)] = float(code)
        self._sector_lut = tuple(lut)
        self._cat_map = {float(val): float(code) for code, val in enumerate(cats) if np.isfinite(val)}
        self._trees = [
            (
                pr[0].nodes["is_leaf"].tolist(),
                pr[0].nodes["feature_idx"].tolist(),
                pr[0].nodes["num_threshold"].tolist(),
                pr[0].nodes["missing_go_to_left"].tolist(),
                pr[0].nodes["left"].tolist(),
                pr[0].nodes["right"].tolist(),
                pr[0].nodes["value"].tolist(),
                pr[0].nodes["is_categorical"].tolist(),
                pr[0].nodes["bitset_idx"].tolist(),
                tuple(tuple(int(w) for w in bs) for bs in pr[0].raw_left_cat_bitsets),
            )
            for pr in model._predictors
        ]

    def _encode_sector_scalar(self, raw_sec: float) -> float:
        if raw_sec != raw_sec:
            return math.nan
        idx = int(raw_sec)
        if 0 <= idx < N_SECTORS and idx == raw_sec:
            return self._sector_lut[idx]
        return self._cat_map.get(raw_sec, math.nan)

    def _predict_row(self, row_list: list[float]) -> float:
        s = self._base
        for il, fi, th, ml, le, ri, va, ic, bi, bs in self._trees:
            idx = 0
            while not il[idx]:
                v = row_list[fi[idx]]
                if v != v:
                    idx = le[idx] if ml[idx] else ri[idx]
                elif ic[idx]:
                    code = int(v)
                    idx = le[idx] if (bs[bi[idx]][code >> 5] & (1 << (code & 31))) else ri[idx]
                else:
                    idx = le[idx] if v <= th[idx] else ri[idx]
            s += va[idx]
        return s

    def _preprocess_fast(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        Xp = np.empty((n, X.shape[1]), dtype=np.float64)
        sec = X[:, 3]
        enc_sec = np.full(n, math.nan, dtype=np.float64)
        for val, code in self._cat_map.items():
            enc_sec[sec == val] = code
        Xp[:, 0] = enc_sec
        Xp[:, 1:4] = X[:, :3]
        Xp[:, 4:] = X[:, 4:]
        return Xp

    def predict(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        if n <= 8:
            out = np.empty(n, dtype=np.float64)
            for i in range(n):
                r = X[i]
                sec = self._encode_sector_scalar(float(r[3]))
                row_list = [
                    sec, float(r[0]), float(r[1]), float(r[2]),
                    float(r[4]), float(r[5]), float(r[6]), float(r[7]),
                    float(r[8]), float(r[9]), float(r[10]),
                ]
                out[i] = self._predict_row(row_list)
            return out
        Xp = self._preprocess_fast(X)
        raw = np.empty((n, 1), dtype=np.float64, order="F")
        raw.fill(self._base)
        self._model._predict_iterations(Xp, self._model._predictors, raw, False, 1)
        return raw[:, 0]


class IlliquidPricer:
    def __init__(self, seed: int = 0, n_folds: int = 5):
        self.seed, self.n_folds = seed, n_folds
        self._fitted = self._calibrated = self._shifted = False

    # ------------------------------------------------------------------ training
    def fit(self, train: Table) -> "IlliquidPricer":
        t = validate_features(train.drop(LABEL))
        y = np.asarray(train[LABEL], float)
        if not np.all(np.isfinite(y)) or np.any(y <= 0):
            raise ValueError("training prices must be finite and > 0")
        X, b = _features(t)
        r = y - b
        with threadpool_limits(limits=1):       # single thread => bit-reproducible across machines
            oof = np.empty_like(r)
            for tr, va in KFold(self.n_folds, shuffle=True, random_state=self.seed).split(X):
                oof[va] = _hgb(self.seed).fit(X[tr], r[tr]).predict(X[va])
            self._point = _hgb(self.seed).fit(X, r)
            abs_oof = np.abs(r - oof)                       # out-of-fold => not shrunk by overfitting
            self._scale = _hgb(self.seed, max_iter=150, max_leaf_nodes=12).fit(X, abs_oof)
        self._point_fast = _CompiledHGB(self._point)
        self._scale_fast = _CompiledHGB(self._scale)
        self._sigma_floor = 0.05 * float(np.median(abs_oof)) + 1e-6
        self._fitted, self._calibrated, self._shifted = True, False, False
        return self

    def _ensure_fast(self) -> None:
        if not hasattr(self, "_point_fast"):
            self._point_fast = _CompiledHGB(self._point)
        if not hasattr(self, "_scale_fast"):
            self._scale_fast = _CompiledHGB(self._scale)

    def _components(self, raw: Table) -> tuple[np.ndarray, np.ndarray, np.ndarray, Table, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("fit() first")
        self._ensure_fast()
        t = validate_features(raw.drop(LABEL) if LABEL in raw else raw)
        X, b = _features(t)
        point = b + self._point_fast.predict(X)
        sigma = np.maximum(self._scale_fast.predict(X), self._sigma_floor)
        return np.maximum(point, 0.0), sigma, X, t, b

    # --------------------------------------------------------------- calibration
    def calibrate(self, cal: Table) -> "IlliquidPricer":
        point, sigma, X, t, _ = self._components(cal)
        y = np.asarray(cal[LABEL], float)
        if not np.all(np.isfinite(y)) or np.any(y < 0):
            raise ValueError("calibration prices must be finite and >= 0")
        self._cal_abs = np.abs(y - point)
        self._cal_scores = self._cal_abs / sigma
        self._cal_bucket = liquidity_bucket(t["days_since_trade"])
        self._cal_X = X
        self._calibrated, self._shifted = True, False
        return self

    def fit_shift(self, target_features: Table) -> "IlliquidPricer":
        """Estimate w(x) = dQ/dP from *unlabelled* target features vs calibration features."""
        self._require_calibrated()
        _, _, Xt, _, _ = self._components(target_features)
        Xc = self._cal_X
        Z = np.vstack([Xc[:, _SHIFT_COLS], Xt[:, _SHIFT_COLS]])
        lab = np.r_[np.zeros(len(Xc)), np.ones(len(Xt))]
        self._ratio = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                    LogisticRegression(C=1.0, max_iter=2000))
        with threadpool_limits(limits=1):
            self._ratio.fit(Z, lab)
        self._n_ratio = (len(Xc), len(Xt))
        self._cal_w = self._weights(Xc)
        self._shifted = True
        return self

    def _weights(self, X: np.ndarray) -> np.ndarray:
        with threadpool_limits(limits=1):
            p = np.clip(self._ratio.predict_proba(X[:, _SHIFT_COLS])[:, 1], 1e-9, 1 - 1e-9)
        w = p / (1.0 - p) * (self._n_ratio[0] / self._n_ratio[1])
        return np.clip(w, *W_CLIP)

    def shift_diagnostics(self) -> dict:
        if not self._shifted:
            raise RuntimeError("fit_shift() first")
        w = self._cal_w
        ess = effective_sample_size(w)
        clipped = np.mean((w <= W_CLIP[0] + 1e-12) | (w >= W_CLIP[1] - 1e-12))
        return {
            "n_cal": int(len(w)),
            "weight_mean": float(w.mean()),
            "weight_min": float(w.min()),
            "weight_max": float(w.max()),
            "ess": float(ess),
            "ess_ratio": float(ess / len(w)),
            "clipped_fraction": float(clipped),
        }

    def _require_calibrated(self):
        if not self._calibrated:
            raise RuntimeError("calibrate() first")

    # ---------------------------------------------------------------- prediction
    def predict_interval(self, raw: Table, alpha: float = 0.1, method: str = "mondrian") -> PriceEstimate:
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        self._require_calibrated()
        if not (0.0 < alpha < 1.0) or not math.isfinite(alpha):
            raise ValueError("alpha must be in (0, 1)")
        point, sigma, X, t, _ = self._components(raw)
        n = len(point)

        if method == "gaussian":      # parametric baseline: E|r| = sigma * sqrt(2/pi)
            z = NormalDist().inv_cdf(1 - alpha / 2)
            half = z * sigma * math.sqrt(math.pi / 2)
        elif method == "absolute":    # constant-width baseline: ignores heteroscedasticity
            half = np.full(n, conformal_quantile(self._cal_abs, alpha))
        elif method == "split":
            half = np.full(n, conformal_quantile(self._cal_scores, alpha)) * sigma
        elif method == "mondrian":
            q = mondrian_quantiles(self._cal_scores, self._cal_bucket, alpha, len(BUCKET_NAMES))
            half = q[liquidity_bucket(t["days_since_trade"])] * sigma
        else:
            if not self._shifted:
                raise RuntimeError("fit_shift() first for method='weighted'")
            half = weighted_conformal_quantiles(self._cal_scores, self._cal_w, self._weights(X), alpha) * sigma

        lo = np.maximum(point - half, 0.0)                       # prices cannot be negative
        hi = point + half
        return PriceEstimate(point=point, lo=lo, hi=hi, sigma=sigma, alpha=alpha, method=method)

    def point_and_sigma(self, raw: Table) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        point, sigma, _, t, _ = self._components(raw)
        return point, sigma, liquidity_bucket(t["days_since_trade"])

    # ---------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> Path:
        self._require_calibrated()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"artifact_version": ARTIFACT_VERSION, "pricer": self}, p, compress=3)
        return p

    @staticmethod
    def load(path: str | Path) -> "IlliquidPricer":
        obj = joblib.load(path)
        if not isinstance(obj, dict) or obj.get("artifact_version") != ARTIFACT_VERSION:
            raise ValueError(f"incompatible or corrupt model artifact (expected v{ARTIFACT_VERSION})")
        pricer = obj.get("pricer")
        if not isinstance(pricer, IlliquidPricer) or not pricer._calibrated:
            raise ValueError("model artifact is incomplete or uncalibrated")
        pricer._ensure_fast()
        return pricer
