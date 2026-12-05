"""Command line interface.

  python -m illiquid.cli run   [--seed 7] [--out results]      full pipeline + benchmark
  python -m illiquid.cli price --input bonds.csv --output out.csv [--method mondrian] [--model m.joblib]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .ablation import run_ablation
from .benchmark import environment, latency_benchmark
from .data import World, generate_market, sample_shifted
from .evaluate import (calibration_curve, expected_calibration_error, interval_metrics,
                       non_stationary_aci_stress, repeated_split_coverage)
from .model import METHODS, IlliquidPricer, liquidity_bucket
from .schema import LABEL, Table

ALPHA = 0.1
SIZES = dict(train=6000, cal=3000, test=3000, shift=3000)


def _r(o, nd=6):
    if isinstance(o, dict):
        return {k: _r(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_r(v, nd) for v in o]
    if isinstance(o, (float, np.floating)):
        return round(float(o), nd) if np.isfinite(o) else str(o)
    return o


def build_splits(seed: int, sizes: dict | None = None):
    sizes = sizes or SIZES
    world = World.make(seed)
    rng = np.random.default_rng(seed + 1)
    train = generate_market(sizes["train"], rng, world)
    cal = generate_market(sizes["cal"], rng, world)
    test = generate_market(sizes["test"], rng, world)
    shift = sample_shifted(sizes["shift"], rng, world)
    return train, cal, test, shift


def run(seed: int, out: Path, sizes: dict | None = None, quiet: bool = False,
        with_latency: bool = True, save_model: Path | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    log = (lambda *a: None) if quiet else print
    eff_sizes = sizes or SIZES
    train, cal, test, shift = build_splits(seed, eff_sizes)
    log(f"[1/6] generated train={len(train)} cal={len(cal)} test={len(test)} shifted-test={len(shift)} (seed={seed})")

    pricer = IlliquidPricer(seed=seed).fit(train).calibrate(cal)
    if save_model is not None:
        pricer.save(save_model)
    log("[2/6] trained point+scale models and calibrated conformal scores")

    metrics: dict = {
        "seed": seed,
        "alpha": ALPHA,
        "sizes": eff_sizes,
        "in_distribution": {},
        "covariate_shift": {},
        "shift_diagnostics": {},
    }
    curve_rows = []
    for scenario, tbl in (("in_distribution", test), ("covariate_shift", shift)):
        # Fit target density ratio against the ACTUAL target scenario's unlabelled features
        pricer.fit_shift(tbl.drop(LABEL))
        metrics["shift_diagnostics"][scenario] = pricer.shift_diagnostics()
        bucket = liquidity_bucket(tbl["days_since_trade"])
        for m in ("absolute", "gaussian", "split", "mondrian", "weighted"):
            est = pricer.predict_interval(tbl, alpha=ALPHA, method=m)
            metrics[scenario][m] = interval_metrics(tbl[LABEL], est, bucket, tbl["rating"])
            rows = calibration_curve(tbl[LABEL], pricer, tbl, m)
            for r in rows:
                r["scenario"] = scenario
            metrics[scenario][m]["ece"] = expected_calibration_error(rows)
            curve_rows += rows
    log("[3/6] evaluated 5 interval methods + density-ratio diagnostics across both regimes")

    pool = Table.concat([cal, test])
    point, sigma, bucket = pricer.point_and_sigma(pool)
    rng = np.random.default_rng(seed + 2)
    metrics["repeated_splits"] = {
        f"n_cal_{n}": repeated_split_coverage(pool[LABEL], point, sigma, bucket, ALPHA, n, 300, rng)
        for n in (100, 500, 3000) if n <= len(pool) // 2
    }
    log("[4/6] repeated-split coverage experiment (300 random calibration/test splits)")

    metrics["non_stationary_aci"] = non_stationary_aci_stress(
        seed=seed,
        n_train=min(4000, eff_sizes["train"]),
        n_cal=min(1000, eff_sizes["cal"]),
        n_pre=300,
        n_post=min(1000, eff_sizes["test"]),
        alpha=ALPHA,
        gamma=0.05,
        window=min(300, eff_sizes["cal"] // 2),
    )
    ablation = run_ablation(seed=seed, n_train=eff_sizes["train"], n_test=eff_sizes["test"])
    log("[5/6] non-stationary ACI stress test & domain-anchoring ablation")

    (out / "metrics.json").write_text(json.dumps(_r(metrics), indent=2, sort_keys=True))
    (out / "ablation.json").write_text(json.dumps(_r(ablation), indent=2, sort_keys=True))
    with open(out / "calibration_curve.csv", "w") as f:
        f.write("scenario,method,nominal,empirical,gap\n")
        for r in curve_rows:
            f.write(f"{r['scenario']},{r['method']},{r['nominal']},{r['empirical']:.6f},{r['gap']:.6f}\n")
    est = pricer.predict_interval(test.take(np.arange(25)), alpha=ALPHA, method="mondrian")
    sample = test.take(np.arange(25)).with_column("price_point", est.point) \
        .with_column("price_lo", est.lo).with_column("price_hi", est.hi)
    sample.to_csv(out / "sample_predictions.csv")
    if with_latency:
        bench = {"environment": environment(), "latency": latency_benchmark(pricer, test)}
        (out / "benchmark.json").write_text(json.dumps(_r(bench), indent=2, sort_keys=True))
    log("[6/6] wrote metrics.json, ablation.json, calibration_curve.csv, sample_predictions.csv, benchmark.json\n")
    if not quiet:
        _print_summary(metrics, out)
    return metrics


def _print_summary(m: dict, out: Path) -> None:
    for scen in ("in_distribution", "covariate_shift"):
        print(f"== {scen}  (nominal {1 - m['alpha']:.0%}) ==")
        print(f"{'method':<10}{'coverage':>9}{'width':>9}{'int.score':>10}{'ECE':>8}   cov[liquid/semi/illiquid]")
        for meth, r in m[scen].items():
            c = r["coverage_by_liquidity"]
            print(f"{meth:<10}{r['coverage']:>9.3f}{r['mean_width']:>9.3f}{r['interval_score']:>10.3f}{r['ece']:>8.3f}"
                  f"   {c['liquid']:.3f} / {c['semi']:.3f} / {c['illiquid']:.3f}")
        sd = m["shift_diagnostics"][scen]
        print(f"point MAE = {m[scen]['mondrian']['mae']:.4f} | shift ESS ratio = {sd['ess_ratio']:.3f}\n")
    print("== repeated-split coverage (alpha=0.1, 300 splits) ==")
    for k, v in m["repeated_splits"].items():
        mb = " ".join(f"{b}={d['mean']:.3f}" for b, d in v["mondrian_by_bucket"].items())
        print(f"{k:<12} split mean={v['split']['mean']:.4f} sd={v['split']['std']:.4f} | "
              f"mondrian mean={v['mondrian']['mean']:.4f} sd={v['mondrian']['std']:.4f} | per-bucket {mb}")
    aci = m["non_stationary_aci"]
    print(f"\n== non-stationary shock stress (gamma={aci['gamma']}) ==")
    print(f"post-shock coverage: static={aci['static_split']['post_shock_coverage']:.3f} | "
          f"ACI={aci['aci']['post_shock_coverage']:.3f} (tail={aci['aci']['post_shock_second_half_coverage']:.3f})")
    print(f"\nartifacts in {out}/")


def price(args) -> None:
    if args.model:
        pricer = IlliquidPricer.load(args.model)
    else:
        if args.train:
            data = Table.from_csv(args.train)
            n = len(data)
            idx = np.random.default_rng(args.seed).permutation(n)
            k = int(0.65 * n)
            train, cal = data.take(idx[:k]), data.take(idx[k:])
        else:
            world = World.make(args.seed)
            rng = np.random.default_rng(args.seed + 1)
            train, cal = generate_market(6000, rng, world), generate_market(3000, rng, world)
        pricer = IlliquidPricer(seed=args.seed).fit(train).calibrate(cal)
        if args.save_model:
            pricer.save(args.save_model)

    bonds = Table.from_csv(args.input)
    features_only = bonds.drop(LABEL) if LABEL in bonds else bonds
    if args.method == "weighted":
        pricer.fit_shift(features_only)
    est = pricer.predict_interval(features_only, alpha=args.alpha, method=args.method)
    res = features_only.with_column("price_point", est.point).with_column("price_lo", est.lo) \
        .with_column("price_hi", est.hi).with_column("sigma_hat", est.sigma)
    res.to_csv(args.output)
    print(f"priced {len(bonds)} bonds -> {args.output} ({1 - args.alpha:.0%} {args.method} intervals)")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="illiquid")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="full pipeline + benchmark on synthetic market data")
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--out", type=Path, default=Path("results"))
    r.add_argument("--save-model", type=Path, default=None, help="optional path to persist fitted pricer")
    q = sub.add_parser("price", help="price bonds from a CSV with calibrated intervals")
    q.add_argument("--input", required=True)
    q.add_argument("--output", required=True)
    q.add_argument("--train", help="labelled CSV (needs a 'price' column); default: synthetic market")
    q.add_argument("--model", help="pre-trained pricer .joblib artifact (skips training)")
    q.add_argument("--save-model", help="optional path to persist fitted pricer after training")
    q.add_argument("--method", choices=METHODS, default="mondrian")
    q.add_argument("--alpha", type=float, default=0.1)
    q.add_argument("--seed", type=int, default=7)
    ab = sub.add_parser("ablation", help="anchored vs unanchored point model, incl. unseen rate regime")
    ab.add_argument("--seed", type=int, default=7)
    ab.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args(argv)
    if a.cmd == "run":
        run(a.seed, a.out, save_model=a.save_model)
    elif a.cmd == "ablation":
        res = run_ablation(a.seed)
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "ablation.json").write_text(json.dumps(_r(res), indent=2, sort_keys=True))
        print(json.dumps(_r(res, 4), indent=2, sort_keys=True))
    else:
        price(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
