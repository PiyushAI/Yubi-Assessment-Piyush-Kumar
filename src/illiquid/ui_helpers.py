"""Pure, headless-testable backend helpers for the Streamlit valuation workbench."""
from __future__ import annotations

import copy
import csv
import io
import json
import math
import time
from pathlib import Path

import numpy as np

from .conformal import adaptive_conformal_online, conformal_quantile
from .curve import ns_zero_rate, present_value
from .data import World, generate_market, sample_shifted
from .model import BUCKET_NAMES, METHODS, IlliquidPricer, liquidity_bucket
from .schema import CORE, FEATURE_COLUMNS, LABEL, Table, validate_features

SECTOR_LABELS = {
    0: "0 - Financials",
    1: "1 - Industrials",
    2: "2 - Utilities / Infra",
    3: "3 - Technology / Media",
    4: "4 - Energy / Materials",
}


def build_workbench_pricer(seed: int = 7, n_train: int = 6000, n_cal: int = 3000,
                           n_shift: int = 1500) -> tuple[IlliquidPricer, Table, Table]:
    """Train & calibrate a fresh pricer plus a default shifted reference table."""
    world = World.make(seed)
    rng = np.random.default_rng(seed + 1)
    train = generate_market(n_train, rng, world)
    cal = generate_market(n_cal, rng, world)
    shift_ref = sample_shifted(n_shift, rng, world)
    pricer = IlliquidPricer(seed=seed).fit(train).calibrate(cal)
    pricer.fit_shift(shift_ref.drop(LABEL))
    return pricer, cal, shift_ref


def bond_dict_to_table(bond: dict[str, float]) -> Table:
    """Convert a single bond parameter dict into a validated 1-row Table."""
    cols = {k: [float(bond.get(k, math.nan))] for k in FEATURE_COLUMNS}
    return validate_features(Table(**cols))


def price_single_bond_all_methods(pricer: IlliquidPricer, bond: dict[str, float], alpha: float) -> dict:
    """Price one bond across all calibration methods and compute PV anchor diagnostics."""
    tbl = bond_dict_to_table(bond)
    b = float(present_value(tbl["coupon"], tbl["maturity"], tbl["curve_b0"], tbl["curve_b1"], tbl["curve_b2"])[0])
    bucket_idx = int(liquidity_bucket(tbl["days_since_trade"])[0])
    bucket_name = BUCKET_NAMES[bucket_idx]

    rows = []
    t0 = time.perf_counter()
    for m in METHODS:
        est = pricer.predict_interval(tbl, alpha=alpha, method=m)
        rows.append({
            "method": m,
            "point": float(est.point[0]),
            "lo": float(est.lo[0]),
            "hi": float(est.hi[0]),
            "width": float(est.width[0]),
            "sigma_hat": float(est.sigma[0]),
        })
    elapsed_ms = (time.perf_counter() - t0) * 1e3 / len(METHODS)

    default_row = next(r for r in rows if r["method"] == "mondrian")
    return {
        "benchmark_pv": b,
        "residual_spread_pts": default_row["point"] - b,
        "liquidity_bucket": bucket_name,
        "latency_ms_avg": elapsed_ms,
        "methods": rows,
    }


def build_yield_curve_rows(b0: float, b1: float, b2: float,
                           tenors: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0)) -> list[dict]:
    """Evaluate the continuously-compounded Nelson-Siegel zero curve across tenors."""
    t_arr = np.asarray(tenors, dtype=float)
    z_pct = 100.0 * ns_zero_rate(t_arr, b0, b1, b2)
    return [{"tenor_years": float(t), "zero_rate_pct": float(z)} for t, z in zip(t_arr, z_pct)]


def build_sensitivity_sweep(pricer: IlliquidPricer, bond: dict[str, float], alpha: float,
                            method: str, sweep_param: str) -> list[dict]:
    """Sweep a single risk driver (days_since_trade, rating, or delta_b0) to show interval adaptivity."""
    if sweep_param == "days_since_trade":
        grid = [0.0, 2.0, 7.0, 15.0, 30.0, 45.0, 90.0, 180.0, 365.0, 720.0]
        label = "Days Since Trade"
    elif sweep_param == "rating":
        grid = [float(r) for r in range(1, 11)]
        label = "Credit Rating (1=Best, 10=Worst)"
    elif sweep_param == "delta_b0_bps":
        grid = [-200.0, -100.0, -50.0, 0.0, 50.0, 100.0, 200.0, 300.0]
        label = "Parallel Rate Shock (bps)"
    else:
        raise ValueError(f"unsupported sweep_param: {sweep_param}")

    cols = {k: [] for k in FEATURE_COLUMNS}
    for val in grid:
        row = dict(bond)
        if sweep_param == "delta_b0_bps":
            row["curve_b0"] = max(0.0, float(bond["curve_b0"]) + val / 1e4)
        else:
            row[sweep_param] = float(val)
        for k in FEATURE_COLUMNS:
            cols[k].append(float(row.get(k, math.nan)))

    tbl = validate_features(Table(**cols))
    b_arr = present_value(tbl["coupon"], tbl["maturity"], tbl["curve_b0"], tbl["curve_b1"], tbl["curve_b2"])
    est = pricer.predict_interval(tbl, alpha=alpha, method=method)

    out = []
    for i, val in enumerate(grid):
        out.append({
            "x": float(val),
            "param_label": label,
            "benchmark_pv": float(b_arr[i]),
            "point": float(est.point[i]),
            "lo": float(est.lo[i]),
            "hi": float(est.hi[i]),
            "width": float(est.width[i]),
            "sigma_hat": float(est.sigma[i]),
        })
    return out


def parse_csv_bytes_to_table(raw_bytes: bytes) -> Table:
    """Parse uploaded CSV bytes into a Table, treating empty cells as NaN."""
    text = raw_bytes.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    rows = list(reader)
    if not rows:
        raise ValueError("Uploaded CSV contains no data rows.")
    missing_core = [c for c in CORE if c not in rows[0]]
    if missing_core:
        raise ValueError(f"Missing required core columns: {missing_core}")
    cols = {k: [] for k in rows[0] if k is not None}
    for idx, r in enumerate(rows, start=1):
        for k in cols:
            v = r.get(k, "")
            if v is None or v.strip() == "":
                cols[k].append(math.nan)
            else:
                try:
                    cols[k].append(float(v))
                except ValueError as exc:
                    raise ValueError(f"Row {idx}, column '{k}': non-numeric value '{v}'") from exc
    return Table(**cols)


def table_to_csv_bytes(tbl: Table, fmt: str = "{:.6f}") -> bytes:
    """Serialize a Table to UTF-8 CSV bytes for download."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(tbl.columns)
    for i in range(len(tbl)):
        w.writerow(["" if np.isnan(tbl[k][i]) else fmt.format(tbl[k][i]) for k in tbl.columns])
    return buf.getvalue().encode("utf-8")


def run_batch_csv_pricing(pricer: IlliquidPricer, raw_bytes: bytes, alpha: float,
                          method: str = "mondrian") -> tuple[Table, dict, bytes]:
    """Validate and price an uploaded CSV batch, returning (result_table, summary, csv_bytes)."""
    raw_tbl = parse_csv_bytes_to_table(raw_bytes)
    features = raw_tbl.drop(LABEL) if LABEL in raw_tbl else raw_tbl
    validated = validate_features(features)

    # Track how many impossible optional values were sanitized to NaN
    sanitized_count = 0
    for col in FEATURE_COLUMNS:
        if col not in CORE and col in features:
            orig_nan = np.isnan(features[col])
            new_nan = np.isnan(validated[col])
            sanitized_count += int(np.sum(new_nan & ~orig_nan))

    active_pricer = pricer
    if method == "weighted":
        # Copy shallowly so fit_shift never mutates a shared/cached pricer instance
        active_pricer = copy.copy(pricer)
        active_pricer.fit_shift(validated)

    est = active_pricer.predict_interval(validated, alpha=alpha, method=method)
    buckets = liquidity_bucket(validated["days_since_trade"])

    enriched = (
        validated
        .with_column("price_point", est.point)
        .with_column("price_lo", est.lo)
        .with_column("price_hi", est.hi)
        .with_column("interval_width", est.width)
        .with_column("sigma_hat", est.sigma)
        .with_column("liquidity_bucket_id", buckets.astype(float))
    )
    finite_w = est.width[np.isfinite(est.width)]
    summary = {
        "n_bonds": len(enriched),
        "mean_point": float(np.mean(est.point)),
        "mean_width": float(np.mean(finite_w)) if finite_w.size else float("inf"),
        "n_infinite": int(np.sum(~np.isfinite(est.width))),
        "sanitized_optional_cells": sanitized_count,
        "bucket_counts": {name: int(np.sum(buckets == i)) for i, name in enumerate(BUCKET_NAMES)},
    }
    return enriched, summary, table_to_csv_bytes(enriched)


def load_results_bundle(results_dir: str | Path) -> dict:
    """Load precomputed pipeline JSON/CSV artifacts if available."""
    root = Path(results_dir)
    bundle: dict = {}
    for key, fname in (("metrics", "metrics.json"), ("benchmark", "benchmark.json"), ("ablation", "ablation.json")):
        p = root / fname
        if p.exists():
            bundle[key] = json.loads(p.read_text(encoding="utf-8"))
    cal_p = root / "calibration_curve.csv"
    if cal_p.exists():
        with open(cal_p, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            r["nominal"] = float(r["nominal"])
            r["empirical"] = float(r["empirical"])
            r["gap"] = float(r["gap"])
        bundle["calibration_curve"] = rows
    samp_p = root / "sample_predictions.csv"
    if samp_p.exists():
        bundle["sample_csv_bytes"] = samp_p.read_bytes()
    return bundle


def run_interactive_aci_trace(seed: int = 7, alpha: float = 0.1, gamma: float = 0.05,
                              window: int = 300, shock_mult: float = 2.0) -> dict:
    """Run an interactive online ACI vs static split shock trajectory for visualization."""
    world = World.make(seed)
    rng = np.random.default_rng(seed + 101)
    train = generate_market(2500, rng, world)
    cal = generate_market(800, rng, world)
    pre = generate_market(250, rng, world)
    post_raw = generate_market(600, rng, world)

    pricer = IlliquidPricer(seed=seed).fit(train).calibrate(cal)
    pt_post, _, _ = pricer.point_and_sigma(post_raw)
    y_post = np.maximum(pt_post + shock_mult * (post_raw[LABEL] - pt_post) - 1.25, 0.01)
    post = post_raw.with_column(LABEL, y_post)

    stream = Table.concat([cal.take(np.arange(len(cal) - window, len(cal))), pre, post])
    pt_s, sg_s, _ = pricer.point_and_sigma(stream)
    scores_s = np.abs(stream[LABEL] - pt_s) / sg_s

    aci = adaptive_conformal_online(scores_s, alpha=alpha, gamma=gamma, window=window)
    q_static = conformal_quantile(pricer._cal_scores, alpha)
    eval_scores = scores_s[window:]
    static_ok = (eval_scores <= q_static).astype(float)
    aci_ok = (~aci["errors"]).astype(float)

    # 50-step rolling coverage for smooth charting
    roll = 50
    traj = []
    for t in range(len(eval_scores)):
        lo = max(0, t - roll + 1)
        traj.append({
            "step": t + 1,
            "regime": "Pre-Shock" if t < len(pre) else "Crisis Shock",
            "static_rolling_cov": float(np.mean(static_ok[lo : t + 1])),
            "aci_rolling_cov": float(np.mean(aci_ok[lo : t + 1])),
            "alpha_t": float(aci["alphas"][t]),
        })

    return {
        "static_post_cov": float(np.mean(static_ok[len(pre):])),
        "aci_post_cov": float(np.mean(aci_ok[len(pre):])),
        "n_pre": len(pre),
        "trajectory": traj,
    }
