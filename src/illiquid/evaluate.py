"""Interval-quality metrics: coverage, sharpness, interval score, calibration, and ACI stress."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from .conformal import adaptive_conformal_online, conformal_quantile, mondrian_quantiles
from .data import World, generate_market
from .model import BUCKET_NAMES, IlliquidPricer, PriceEstimate, liquidity_bucket
from .schema import LABEL, Table


def interval_metrics(y, est: PriceEstimate, bucket: np.ndarray, rating: np.ndarray | None = None) -> dict:
    y = np.asarray(y, float)
    abs_err = np.abs(y - est.point)
    inside = (y >= est.lo) & (y <= est.hi)
    finite = np.isfinite(est.width)
    w = est.width[finite]
    a = est.alpha
    # Winkler / interval score (lower is better); only over finite intervals
    iscore = w + (2 / a) * np.maximum(est.lo[finite] - y[finite], 0) + (2 / a) * np.maximum(y[finite] - est.hi[finite], 0)
    rho = float(spearmanr(est.sigma, abs_err).statistic) if len(y) > 2 and np.std(est.sigma) > 0 else 0.0
    liq_w = est.width[(bucket == 0) & finite]
    ill_w = est.width[(bucket == 2) & finite]
    width_ratio = float(ill_w.mean() / liq_w.mean()) if liq_w.size and ill_w.size and liq_w.mean() > 0 else None

    out = {
        "n": int(len(y)),
        "nominal": round(1 - a, 4),
        "coverage": float(inside.mean()),
        "mean_width": float(w.mean()) if w.size else float("inf"),
        "median_width": float(np.median(w)) if w.size else float("inf"),
        "interval_score": float(iscore.mean()) if w.size else float("inf"),
        "n_infinite": int((~finite).sum()),
        "mae": float(np.mean(abs_err)),
        "rmse": float(np.sqrt(np.mean((y - est.point) ** 2))),
        "sigma_abs_err_spearman": rho,
        "illiquid_to_liquid_width_ratio": width_ratio,
        "coverage_by_liquidity": {
            name: float(inside[bucket == i].mean()) if np.any(bucket == i) else None
            for i, name in enumerate(BUCKET_NAMES)
        },
    }
    if rating is not None:
        hi_r = rating >= 7
        out["coverage_by_credit"] = {
            "rating_1_6": float(inside[~hi_r].mean()) if (~hi_r).any() else None,
            "rating_7_10": float(inside[hi_r].mean()) if hi_r.any() else None,
        }
        slices = {}
        for i, name in enumerate(BUCKET_NAMES):
            for tier, mask in (("ig", ~hi_r), ("hy", hi_r)):
                m = (bucket == i) & mask
                if int(m.sum()) >= 20:
                    slices[f"{name}_{tier}"] = float(inside[m].mean())
        out["min_slice_coverage"] = min(slices.values()) if slices else None
    return out


def calibration_curve(y, pricer, table, method: str, nominal=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)) -> list[dict]:
    rows = []
    for lvl in nominal:
        est = pricer.predict_interval(table, alpha=1 - lvl, method=method)
        emp = float(((y >= est.lo) & (y <= est.hi)).mean())
        rows.append({"method": method, "nominal": lvl, "empirical": emp, "gap": emp - lvl})
    return rows


def expected_calibration_error(rows: list[dict]) -> float:
    return float(np.mean([abs(r["gap"]) for r in rows]))


def repeated_split_coverage(y, point, sigma, bucket, alpha: float, n_cal: int, reps: int,
                            rng: np.random.Generator) -> dict:
    """Re-draw the calibration/test split ``reps`` times from one exchangeable pool.

    Verifies the *distributional* guarantee: E[coverage] >= 1 - alpha, and shows
    the spread of realised coverage (theory: Beta(k, n + 1 - k)).
    """
    y, point, sigma = (np.asarray(v, float) for v in (y, point, sigma))
    n = len(y)
    scores = np.abs(y - point) / sigma
    split, mond = [], []
    nb = len(BUCKET_NAMES)
    mond_b = [[] for _ in range(nb)]
    for _ in range(reps):
        perm = rng.permutation(n)
        c, t = perm[:n_cal], perm[n_cal:]
        q = conformal_quantile(scores[c], alpha)
        split.append(float(np.mean(scores[t] <= q)))
        qm = mondrian_quantiles(scores[c], bucket[c], alpha, nb)
        mond.append(float(np.mean(scores[t] <= qm[bucket[t]])))
        for b in range(nb):
            m = bucket[t] == b
            if m.any():
                mond_b[b].append(float(np.mean(scores[t][m] <= qm[b])))

    def summ(v):
        v = np.asarray(v)
        return {"mean": float(v.mean()), "std": float(v.std(ddof=1)),
                "p05": float(np.percentile(v, 5)), "min": float(v.min())}
    return {"alpha": alpha, "n_cal": n_cal, "reps": reps, "split": summ(split), "mondrian": summ(mond),
            "mondrian_by_bucket": {BUCKET_NAMES[b]: summ(mond_b[b]) for b in range(nb) if len(mond_b[b]) > 1}}


def non_stationary_aci_stress(seed: int = 7, n_train: int = 4000, n_cal: int = 1000,
                              n_pre: int = 400, n_post: int = 1000, alpha: float = 0.1,
                              gamma: float = 0.05, window: int = 300) -> dict:
    """Stress test under abrupt concept drift (P(y|x) breaks exchangeability).

    Mid-stream, a market shock doubles residual scale and shifts prices down by 1.5 pts.
    Static split conformal silently under-covers, while ACI adapts online.
    """
    world = World.make(seed)
    rng = np.random.default_rng(seed + 101)
    train = generate_market(n_train, rng, world)
    cal = generate_market(n_cal, rng, world)
    pre = generate_market(n_pre, rng, world)
    post_raw = generate_market(n_post, rng, world)

    pricer = IlliquidPricer(seed=seed).fit(train).calibrate(cal)
    pt_post, sg_post, _ = pricer.point_and_sigma(post_raw)
    # Induce abrupt P(y|x) regime break: widen residual shock 2.0x + -1.25 pt liquidity dislocation
    y_post_shock = np.maximum(pt_post + 2.0 * (post_raw[LABEL] - pt_post) - 1.25, 0.01)
    post = post_raw.with_column(LABEL, y_post_shock)

    stream = Table.concat([cal.take(np.arange(n_cal - window, n_cal)), pre, post])
    pt_s, sg_s, _ = pricer.point_and_sigma(stream)
    scores_s = np.abs(stream[LABEL] - pt_s) / sg_s

    aci = adaptive_conformal_online(scores_s, alpha=alpha, gamma=gamma, window=window)
    static_q = conformal_quantile(pricer._cal_scores, alpha)

    eval_scores = scores_s[window:]
    static_cov_pre = float(np.mean(eval_scores[:n_pre] <= static_q))
    static_cov_post = float(np.mean(eval_scores[n_pre:] <= static_q))
    aci_cov = ~aci["errors"]
    aci_cov_pre = float(np.mean(aci_cov[:n_pre]))
    aci_cov_post = float(np.mean(aci_cov[n_pre:]))
    aci_cov_tail = float(np.mean(aci_cov[n_pre + n_post // 2:]))
    aci_w_all = 2.0 * aci["thresholds"][n_pre:] * sg_s[window + n_pre:]
    aci_fin = np.isfinite(aci_w_all)
    aci_w_post = float(np.mean(aci_w_all[aci_fin])) if aci_fin.any() else float("inf")
    static_w_post = float(np.mean(2.0 * static_q * sg_s[window + n_pre:]))

    return {
        "nominal": round(1.0 - alpha, 4),
        "gamma": gamma,
        "window": window,
        "n_pre": n_pre,
        "n_post": n_post,
        "static_split": {
            "pre_shock_coverage": static_cov_pre,
            "post_shock_coverage": static_cov_post,
            "post_shock_mean_width": static_w_post,
        },
        "aci": {
            "pre_shock_coverage": aci_cov_pre,
            "post_shock_coverage": aci_cov_post,
            "post_shock_second_half_coverage": aci_cov_tail,
            "post_shock_finite_mean_width": aci_w_post,
            "post_shock_n_infinite": int((~aci_fin).sum()),
            "final_alpha_t": float(aci["alphas"][-1]),
        },
    }
