"""Conformal quantiles with finite-sample guarantees.

Split conformal (Vovk; Lei et al. 2018): given n exchangeable calibration scores
s_1..s_n and a new exchangeable score s, P(s <= s_(k)) >= 1 - alpha for
k = ceil((n + 1)(1 - alpha)). If k > n the only valid interval is unbounded, and
we return +inf instead of silently under-covering.

Weighted conformal (Tibshirani et al. 2019): under covariate shift with known
density ratio w(x) = dQ_X/dP_X, put the test point's own mass w(x) on +inf and
take the weighted (1 - alpha) quantile of the calibration scores.
"""
from __future__ import annotations

import math

import numpy as np


def _check_alpha(alpha: float) -> None:
    if not (0.0 < alpha < 1.0) or not math.isfinite(alpha):
        raise ValueError("alpha must be in (0, 1)")


def conformal_quantile(scores, alpha: float) -> float:
    """Finite-sample-valid conformal quantile; +inf when n is too small for alpha."""
    _check_alpha(alpha)
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or s.size == 0:
        raise ValueError("scores must be a non-empty 1-D array")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must be finite")
    n = s.size
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return math.inf
    return float(np.partition(s, k - 1)[k - 1])


def mondrian_quantiles(scores, groups, alpha: float, n_groups: int) -> np.ndarray:
    """One conformal quantile per group -> coverage holds *conditionally on each group*."""
    scores = np.asarray(scores, float)
    groups = np.asarray(groups)
    q = np.full(n_groups, math.inf)
    for g in range(n_groups):
        m = groups == g
        if m.any():
            q[g] = conformal_quantile(scores[m], alpha)
    return q


def weighted_conformal_quantiles(scores, cal_weights, test_weights, alpha: float) -> np.ndarray:
    """Per-test-point quantile of the weighted calibration scores (+ mass at +inf).

    For test point j the threshold is the smallest score s_(i) such that
        sum_{l<=i} w_(l)  >=  (1 - alpha) * (sum_l w_l + w_test_j)
    and +inf if no calibration score reaches it.
    """
    _check_alpha(alpha)
    s = np.asarray(scores, float)
    w = np.asarray(cal_weights, float)
    wt = np.asarray(test_weights, float)
    if s.shape != w.shape or s.ndim != 1 or s.size == 0:
        raise ValueError("scores and cal_weights must be equal-length non-empty 1-D arrays")
    if np.any(w < 0) or np.any(wt < 0) or not (np.all(np.isfinite(w)) and np.all(np.isfinite(wt))):
        raise ValueError("weights must be finite and non-negative")
    order = np.argsort(s, kind="stable")
    s_sorted, cum = s[order], np.cumsum(w[order])
    target = (1.0 - alpha) * (cum[-1] + wt)
    idx = np.searchsorted(cum, target - 1e-12 * cum[-1], side="left")
    out = np.full(wt.shape, math.inf)
    ok = idx < s_sorted.size
    out[ok] = s_sorted[idx[ok]]
    return out


def effective_sample_size(weights) -> float:
    """Kish effective sample size (sum w)^2 / sum w^2 for non-negative weights."""
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or w.size == 0:
        raise ValueError("weights must be a non-empty 1-D array")
    if np.any(w < 0) or not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite and non-negative")
    s1 = float(w.sum())
    if s1 == 0.0:
        return 0.0
    s2 = float(np.dot(w, w))
    return (s1 * s1) / s2


def adaptive_conformal_online(scores, alpha: float = 0.1, gamma: float = 0.05, window: int = 300) -> dict:
    """Adaptive Conformal Inference (Gibbs & Candes, 2021) for non-exchangeable streams.

    Maintains a rolling calibration window of the most recent ``window`` scores and updates
    the effective miscoverage level via ``alpha_{t+1} = alpha_t + gamma * (alpha - err_t)``.
    Returns per-step thresholds, ``alpha_t`` trajectory, and miscoverage indicators.
    """
    _check_alpha(alpha)
    if not (0.0 < gamma <= 1.0) or not math.isfinite(gamma):
        raise ValueError("gamma must be in (0, 1]")
    if window < 1:
        raise ValueError("window must be >= 1")
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or s.size <= window:
        raise ValueError("scores must be 1-D with length > window")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must be finite")

    n_eval = s.size - window
    thresholds = np.empty(n_eval, dtype=float)
    alpha_traj = np.empty(n_eval, dtype=float)
    errors = np.empty(n_eval, dtype=bool)
    alpha_t = float(alpha)

    for i in range(n_eval):
        t = window + i
        alpha_traj[i] = alpha_t
        if alpha_t <= 0.0:
            q = math.inf
        elif alpha_t >= 1.0:
            q = 0.0
        else:
            q = conformal_quantile(s[t - window:t], alpha_t)
        thresholds[i] = q
        err = bool(s[t] > q)
        errors[i] = err
        alpha_t = min(1.0 + gamma, max(-gamma, alpha_t + gamma * (alpha - float(err))))

    return {"thresholds": thresholds, "alphas": alpha_traj, "errors": errors}
