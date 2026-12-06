# Yubi Challenge — Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

An inference engine that prices non-actively-traded bonds and returns, for every bond, a **point price plus a
prediction interval with a finite-sample coverage guarantee** (not a heuristic ± band).

## Run it (one command)

```bash
make run          # builds the pinned Docker image and runs the full pipeline (~25 s); artifacts -> ./results/
```

No `make`?
- **Linux/macOS:** `docker build -t yubi-p2 . && docker run --rm -v "$PWD/results:/app/results" yubi-p2`
- **Windows PowerShell:** `docker build -t yubi-p2 . ; docker run --rm -v "${PWD}/results:/app/results" yubi-p2`

Without Docker (needs `pip install -r requirements.lock.txt`): `make run-local` (or `PYTHONPATH=src python -m illiquid.cli run --seed 7 --out results`).
Tests: `make test` (Docker) or `make test-local` — **61** unit / edge-case / concurrency / invariant / UI tests.

## Interactive Streamlit Workbench

```bash
pip install -r requirements-ui.lock.txt
make ui-local     # or: streamlit run src/illiquid/app.py
```

Includes 5 analytical tabs: (1) Single-Bond Pricer with live method comparison, Nelson-Siegel curve, missing-quote toggle, and stress sweeps; (2) Batch CSV Desk Pricing with schema validation and export; (3) Calibration Reliability Curves & Shift ESS Diagnostics; (4) Interactive Online ACI Crisis Shock Simulator & Anchoring Ablation; (5) Runtime Latency & Invariants.

## What the pipeline does

```
 synthetic market (data.py)         train 6000 | calibration 3000 | test 3000 | shifted test 3000
        │
        ▼
 benchmark b(x) = risk-free PV from Nelson-Siegel curve          (curve.py, exact, deterministic)
        │
        ▼
 point model   f(x): GBM on (price − b)        ──►  ŷ = b + f(x)
 scale model   g(x): GBM on out-of-fold |error| ──►  σ̂(x) > 0     (_CompiledHGB fast path, model.py)
        │
        ▼
 conformal calibration on HELD-OUT set: s = |y − ŷ| / σ̂          (conformal.py)
        │
        ├─ split     : one global quantile q
        ├─ mondrian  : one quantile per liquidity bucket (liquid / semi / illiquid)   ← default
        ├─ weighted  : density-ratio-weighted quantile for covariate shift (+ ESS diagnostics)
        ├─ aci       : online Adaptive Conformal Inference for non-stationary regime shocks
        └─ baselines : constant-width ("absolute") and Gaussian
        ▼
 interval = ŷ ± q · σ̂   (floored at 0)    →  coverage, width, interval score, calibration curve (evaluate.py)
```

## Headline results (seed 7, 90% nominal, `results/metrics.json`)

| Scenario | Method | Coverage | Mean width | Coverage on illiquid bucket |
|---|---|---|---|---|
| In-distribution | constant-width | 0.906 | 1.97 | **0.731** |
| In-distribution | Gaussian | 0.916 | 1.94 | 0.898 |
| In-distribution | **Mondrian conformal** | 0.905 | 1.87 | 0.867 (0.901 averaged over 300 splits) |
| In-distribution | Weighted conformal | 0.909 | 1.89 | 0.895 (ESS ratio 0.995) |
| Covariate shift | constant-width | **0.758** | 1.97 | **0.641** |
| Covariate shift | Mondrian conformal | 0.892 | 3.19 | 0.858 |
| Covariate shift | Weighted conformal | 0.890 | 3.20 | 0.885 (ESS ratio 0.355) |
| Non-stationary shock | Static split vs **ACI** | **0.309** vs **0.900** | 2.09 vs 7.92 | Online recovery via $\alpha_t$ updates |

Point error: MAE 0.43 price points per 100 face in-distribution (0.77 under shift).
Single-bond latency (compiled flat-tree fast path, 1 thread): **p50 0.63 ms / p99 2.42 ms**; batch throughput **≈ 39.4k bonds/s**. See `SUBMISSION.md` §6 for details.

## Price your own bonds

```bash
# Train once and persist the calibrated model artifact:
PYTHONPATH=src python -m illiquid.cli price --input bonds.csv --output priced.csv --save-model pricer.joblib

# Sub-millisecond inference from a persisted artifact (supports split / mondrian / weighted):
PYTHONPATH=src python -m illiquid.cli price --input bonds.csv --output priced.csv --model pricer.joblib --method mondrian --alpha 0.1
```

Required columns: `coupon` (% p.a.), `maturity` (years), `curve_b0, curve_b1, curve_b2` (Nelson-Siegel zero curve).
Optional (may be blank): `rating` (1 best … 10 worst), `sector` (0-4), `issue_size_mm`, `days_since_trade`,
`trades_30d`, `bid_ask_bps`. Output adds `price_point, price_lo, price_hi, sigma_hat`.
Without `--train` or `--model` the model trains on the built-in synthetic market.

## Layout

```
pyproject.toml · Dockerfile · Makefile · requirements.lock.txt · requirements-ui.lock.txt
src/illiquid/  curve.py (PV math) · data.py (synthetic market + exact covariate-shift sampler) · schema.py (validation)
               conformal.py (split / Mondrian / weighted / ACI) · model.py (IlliquidPricer + _CompiledHGB + persistence)
               evaluate.py (metrics + ACI shock stress) · benchmark.py · ablation.py · cli.py
               ui_helpers.py (headless UI logic) · app.py (Streamlit desk workbench)
tests/         test_curve · test_conformal · test_pricer · test_cli · test_ui
results/       metrics.json · ablation.json · calibration_curve.csv · sample_predictions.csv · benchmark.json
```

## Conventions & honest limitations

* **Synthetic data.** No real illiquid-bond data is available offline, so the market is simulated (heavy-tailed,
  heteroscedastic noise; known covariate shift). Coverage guarantees hold for *any* exchangeable data; absolute error
  numbers would differ on real data.
* **Dirty price** per 100 face, semiannual coupons, continuously-compounded Nelson-Siegel zero curve ($\tau = 2$). No day-count
  or accrued-interest modelling — that is Problem 1's scope.
* **Guarantee scope:** marginal coverage $\ge 1 - \alpha$ for exchangeable data; Mondrian gives it per liquidity bucket;
  weighted conformal relies on logistic density-ratio estimation (weights clipped to `[0.01, 50]`); non-stationary $P(y \mid x)$
  breaks exchangeability and requires online recalibration (demonstrated via ACI).
* Latency figures are wall-clock on Windows 11 / Python 3.14.7 (single-threaded) and vary by machine; coverage/accuracy numbers are deterministic.
