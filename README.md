# Yubi Challenge — Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](#)
[![Tests: 61 Passed](https://img.shields.io/badge/tests-61%20passed-10B981)](#)
[![Single-Bond p50](https://img.shields.io/badge/latency%20p50-0.60%20ms-0EA5E9)](#)
[![Batch Throughput](https://img.shields.io/badge/throughput-42.8k%20bonds%2Fs-6366F1)](#)

An institutional inference engine that prices non-actively-traded corporate bonds and returns, for every bond, a **point dirty price plus a distribution-free prediction interval with finite-sample coverage guarantees** across in-distribution markets, covariate shifts, and non-stationary regime shocks.

---

## Quick Start (One Command)

```bash
make run          # builds the pinned Docker image and runs the full pipeline (~25 s); artifacts -> ./results/
```

No `make`?
- **Linux / macOS:** `docker build -t yubi-p2 . && docker run --rm -v "$PWD/results:/app/results" yubi-p2`
- **Windows PowerShell:** `docker build -t yubi-p2 . ; docker run --rm -v "${PWD}/results:/app/results" yubi-p2`

Without Docker (requires `pip install -r requirements.lock.txt`):
- **Pipeline:** `make run-local` (or `PYTHONPATH=src python -m illiquid.cli run --seed 7 --out results`)
- **Tests (61 automated tests):** `make test` (Docker) or `make test-local`

### Interactive Streamlit Workbench

```bash
pip install -r requirements-ui.lock.txt
make ui-local     # or: streamlit run src/illiquid/app.py
```

---

## System Architecture

The engine separates **exact financial physics** from **residual ML estimation** and **distribution-free conformal calibration**, ensuring strict train/calibration/test isolation and bit-reproducible single-threaded execution.

```mermaid
flowchart TB
    subgraph IN["1. Ingestion & Hygiene (schema.py)"]
        CSV["Bond Terms + Curve + Optional Liquidity Fields"] --> VAL{"validate_features()"}
        VAL -->|"Invalid core terms"| ERR["Raise ValueError (Loud Failure)"]
        VAL -->|"Impossible / missing optional"| NAN["Sanitize to NaN (Native Missingness)"]
    end

    subgraph FEAT["2. Financial Anchor & Feature Map (curve.py · model.py)"]
        NAN --> PV["Nelson-Siegel Risk-Free PV b(x)<br/>(exact continuous zero curve, tau=2)"]
        NAN --> ENG["Features X: coupon, T, z(T), z(10)-z(2),<br/>rating, sector, log(size), log1p(days), bid-ask"]
    end

    subgraph ML["3. Dual Residual & Scale Learning (model.py)"]
        ENG --> F["Point Model f(x): HistGradientBoosting<br/>Target: residual y - b(x)"]
        F --> OOF["5-Fold Out-of-Fold |r - oof|"]
        OOF --> G["Scale Model g(x): HistGradientBoosting<br/>Predicts per-bond error scale sigma_hat(x) > 0"]
        F & G --> FAST["_CompiledHGB Fast Path<br/>Flat-tree walker (N <= 8) · 12.6x latency speedup"]
    end

    subgraph CAL["4. Distribution-Free Conformal Engine (conformal.py)"]
        FAST --> SCORE["Held-Out Nonconformity Scores<br/>s_i = |y_i - y_hat_i| / sigma_hat_i"]
        SCORE -->|"Global"| SPLIT["Split Conformal: ceil((n+1)(1-alpha))"]
        SCORE -->|"Liquidity Buckets"| MOND["Mondrian Conformal (Default)<br/>liquid <7d · semi 7-45d · illiquid >45d/NaN"]
        SCORE -->|"Covariate Shift"| WGHT["Weighted Conformal (Tibshirani 2019)<br/>Logistic dQ/dP + ESS diagnostics"]
        SCORE -->|"Concept Drift"| ACI["Online ACI (Gibbs & Candes 2021)<br/>alpha_{t+1} = alpha_t + gamma*(alpha - err_t)"]
    end

    subgraph OUT["5. Outputs & Interfaces (cli.py · app.py · evaluate.py)"]
        SPLIT & MOND & WGHT & ACI --> INT["Calibrated Interval: max(0, y_hat - q*sigma_hat) .. y_hat + q*sigma_hat"]
        INT --> ART["results/: metrics.json · ablation.json · calibration_curve.csv<br/>sample_predictions.csv · benchmark.json · .joblib artifacts"]
        INT --> UI["5-Tab Streamlit Desk Workbench"]
    end
```

### Module Breakdown

| Module | Responsibility | Key Architectural Choice |
|---|---|---|
| [curve.py](src/illiquid/curve.py) | Nelson-Siegel zero rates & vectorized dirty PV | Anchors ML to exact rate-level math so unseen `+3pp` rate shifts generalize cleanly (`-12%` MAE vs unanchored GBM). |
| [schema.py](src/illiquid/schema.py) | Columnar `Table` store & strict input validation | Zero pandas dependency in the core runtime; separates required core terms from `NaN`-safe optional liquidity fields. |
| [data.py](src/illiquid/data.py) | `World` AR(1) curve simulator & `sample_shifted` | Shared `World` preserves exchangeability across splits; exact rejection sampling creates known covariate shift. |
| [model.py](src/illiquid/model.py) | `IlliquidPricer`, `_CompiledHGB`, `.joblib` persistence | Out-of-fold residual scale avoids overfitting shrinkage; compiled flat-tree walker eliminates per-call sklearn dispatch overhead. |
| [conformal.py](src/illiquid/conformal.py) | `split`, `mondrian`, `weighted`, `ACI`, `ESS` | Emits `+inf` when `ceil((n+1)(1-alpha)) > n` or a bucket is empty—never silently under-covers. |
| [evaluate.py](src/illiquid/evaluate.py) | Coverage, Winkler score, ECE, min-slice, ACI stress | Verifies conditional slice validity, Spearman risk-ranking (`sigma_hat` vs `|err|`), and post-shock ACI recovery. |
| [cli.py](src/illiquid/cli.py) | `run`, `price`, `ablation` CLI subcommands | Supports `--model` / `--save-model` persistence and automatic `--method weighted` target shift adaptation. |
| [app.py](src/illiquid/app.py) & [ui_helpers.py](src/illiquid/ui_helpers.py) | 5-tab Streamlit Workbench & pure UI backend | Isolates UI logic in headless-testable helpers; shallow-copies pricer before shift fitting to keep cached sessions pure. |

---

## Streamlit Workbench Snapshots

### 1. Single-Bond Pricer, Method Comparison & Live Sensitivity
Interactive term-sheet pricing with a **Simulate Missing Optional Fields (`NaN`)** toggle, side-by-side interval comparison across all 5 methods, Nelson-Siegel zero curve, and live stress sweeps (`Days Since Trade`, `Credit Rating`, `Parallel Rate Shock`).

![Single-Bond Pricer & Sensitivity](docs/images/ui-single-bond-pricer.png)

### 2. Batch CSV Desk Pricing & Schema Hygiene
Upload bond portfolios (or price the built-in 25-bond sample), enforce strict core validation, sanitize out-of-range optional fields to `NaN`, inspect interval-width histograms by liquidity bucket, and export priced CSVs.

![Batch CSV Desk Pricing](docs/images/ui-batch-csv.png)

### 3. Calibration Reliability & Covariate-Shift ESS Diagnostics
Compare empirical vs. nominal coverage (`50%–99%`), min-slice worst-subgroup coverage, illiquid-to-liquid adaptive width ratios, and logistic density-ratio Effective Sample Size (`ESS`).

![Calibration & Shift Diagnostics](docs/images/ui-calibration-shift.png)

### 4. Non-Stationary ACI Crisis Shock Simulator & Domain-Anchoring Ablation
Interactive online **Adaptive Conformal Inference (ACI)** simulator under abrupt market shocks alongside in-distribution and `+3pp` rate-regime anchoring ablations.

![ACI Crisis Shock & Ablation](docs/images/ui-aci-ablation.png)

---

## Headline Empirical Results (Seed 7, 90% Nominal, `results/metrics.json`)

| Scenario | Method | Coverage | Mean Width | Coverage on Illiquid Bucket |
|---|---|---|---|---|
| In-distribution | constant-width | 0.906 | 1.97 | **0.731** |
| In-distribution | Gaussian | 0.916 | 1.94 | 0.898 |
| In-distribution | **Mondrian conformal** | 0.905 | 1.87 | 0.867 (0.901 over 300 splits) |
| In-distribution | Weighted conformal | 0.909 | 1.89 | 0.895 (ESS ratio 0.995) |
| Covariate shift | constant-width | **0.758** | 1.97 | **0.641** |
| Covariate shift | Mondrian conformal | 0.892 | 3.19 | 0.858 |
| Covariate shift | Weighted conformal | 0.890 | 3.20 | 0.885 (ESS ratio 0.355) |
| Non-stationary shock | Static split vs **ACI** | **0.309** vs **0.900** | 2.09 vs 7.92 | Online recovery via $\alpha_t$ updates |

* **Point accuracy:** MAE `0.43` price points per `100` face in-distribution (`0.77` under shift); anchoring cuts MAE `19%` in-distribution and `12%` in an unseen `+3pp` rate regime.
* **Latency (`results/benchmark.json`):** Single-bond `p50 = 0.60 ms / p99 = 2.25 ms` (**12.6×** speedup via `_CompiledHGB`); batch throughput **≈ 42.8k bonds/s** (1 thread).

---

## CLI Usage for Custom Portfolios

```bash
# Train once and persist the calibrated model artifact:
PYTHONPATH=src python -m illiquid.cli price --input bonds.csv --output priced.csv --save-model pricer.joblib

# Sub-millisecond inference from a persisted artifact (supports split / mondrian / weighted):
PYTHONPATH=src python -m illiquid.cli price --input bonds.csv --output priced.csv --model pricer.joblib --method mondrian --alpha 0.1
```

* **Required columns:** `coupon` (% p.a.), `maturity` (years), `curve_b0`, `curve_b1`, `curve_b2` (Nelson-Siegel zero curve).
* **Optional columns (may be blank):** `rating` (`1` best … `10` worst), `sector` (`0–4`), `issue_size_mm`, `days_since_trade`, `trades_30d`, `bid_ask_bps`.
* **Output adds:** `price_point`, `price_lo`, `price_hi`, `sigma_hat`.

---

## Repository Layout

```
yubi-challenge-piyushkumar/
├── README.md                 # Architecture, UI snapshots, benchmarks & run commands
├── SUBMISSION.md             # Concise technical engineering report (<= 800 words)
├── Dockerfile                # Pinned Python 3.12.3 production container
├── Makefile                  # One-command run / test / UI routines
├── pyproject.toml            # Package metadata & optional UI extras
├── requirements.lock.txt     # Pinned core runtime dependencies (direct + transitive)
├── requirements-ui.lock.txt  # Pinned Streamlit workbench dependencies
├── docs/images/              # Live UI screenshots embedded in README
├── src/illiquid/             # Modular pricing, conformal calibration & UI codebase
├── tests/                    # 61 automated unit, edge-case, concurrency & invariant tests
└── results/                  # Deterministic JSON/CSV benchmark & calibration artifacts
```

---

## Conventions & Honest Limitations

* **Synthetic market data:** Offline evaluation simulates heavy-tailed (`t_5`), heteroscedastic corporate-bond prices with a latent liquidity shock and exact exponential-tilt covariate shift. Conformal coverage guarantees hold for any exchangeable dataset; absolute MAE scales with real-world spreads.
* **Dirty price convention:** Semiannual coupons per `100` face discounted along a continuously-compounded Nelson-Siegel zero curve ($\tau = 2$). Day-count fractions and accrued-interest conventions belong to Problem 1's scope.
* **Guarantee scope:** Split conformal guarantees marginal coverage $\ge 1 - \alpha$ under exchangeability; Mondrian gives per-bucket guarantees; weighted conformal depends on logistic density-ratio accuracy (weights clipped to `[0.01, 50]`); non-stationary $P(y \mid x)$ breaks exchangeability and requires online recalibration (demonstrated via ACI).
* **Timing:** Wall-clock latency varies by CPU; coverage, intervals, and accuracy metrics are bit-reproducible for a given seed.
