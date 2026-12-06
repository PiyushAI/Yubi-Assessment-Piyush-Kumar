- **Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
- **Candidate Name:** Piyush Kumar
- **Institution & Roll Identifier:** Vellore Institute of Technology, Bhopal | 23BCE10572
- **GitHub Repository Link:** `https://github.com/PiyushAI/Yubi-Assessment-Piyush-Kumar`
- **Target Commit Hash:** `99dd61e68726fad58a963a164a5d4d05c54de3c8`

## 1. Problem Definition
- Illiquid corporate bonds lack observable market prints, so point estimates alone hide risk.
- A production engine must emit a point price **and** a prediction interval whose stated confidence holds empirically (`>=90%` coverage at `90%` nominal), including on illiquid bonds and under distribution shift.

## 2. Solution Approach with Use Case
- **User Workflow:**
  - Analyst submits bond CSVs (or uses the UI/built-in synthetic market) and picks confidence `1-alpha` and calibration method.
  - Core terms are validated strictly (`ValueError` on invalid inputs); impossible optional values sanitize to `NaN`.
  - Risk-free Nelson-Siegel PV benchmark `b(x)` is computed deterministically.
  - ML predicts credit/liquidity residual and per-bond scale `sigma_hat(x)`; conformal calibration returns `price_point, price_lo, price_hi`.
- **Decision Trade-offs:**
  - Conformal over Gaussian intervals for distribution-free finite-sample guarantees, with Mondrian buckets preventing illiquid under-coverage.
  - `HistGradientBoostingRegressor` over neural nets for native `NaN`/categorical handling and bit-reproducibility.

## 3. User Interface Design
- Headless CLI (`illiquid run | price | ablation`) supporting `.joblib` persistence (`--model`, `--save-model`) and automated Docker runs.
- 5-tab **Streamlit Workbench** (`app.py`, `ui_helpers.py`) for single-bond pricing, sensitivity sweeps, CSV batch export, calibration/ESS diagnostics, and live ACI shock simulation.

## 4. System Architecture & Technical Approach
- **Formulation:** `y = PV(c, T; z(t) + s) + eps` with Nelson-Siegel zero `z`, spread `s`, and heavy-tailed heteroscedastic `eps`. Benchmark `b(x) = PV(s=0)`. Point `y_hat = b + f(x)` (`f` GBM on `y-b`); scale `sigma_hat(x)` fits **out-of-fold** `|y - y_hat|`. Held-out score `s_i = |y_i - y_hat_i| / sigma_hat_i`; interval `y_hat +/- q * sigma_hat` where `q` is the `ceil((n+1)(1-alpha))`-th smallest score.
- **Methods & Primitives:**
  - *Split*, *Mondrian* (liquidity buckets, default), *Weighted* (Tibshirani 2019 logistic `dQ/dP`), and *ACI* (Gibbs & Candes 2021 sliding-window `alpha_t` update).
  - `_CompiledHGB` flattens trees for `N<=8` inference without `ColumnTransformer` or `threadpool_limits` overhead, and uses single-threaded `_predict_iterations` for batches.

## 5. Invariants, Concurrency & Edge Conditions
- **Guaranteed Invariants:**
  - `0 <= lo <= point <= hi`; intervals nest monotonically across confidence levels; identical seeds yield byte-identical artifacts.
  - Row predictions are batch-independent and thread-safe; tiny calibration sets or empty buckets emit `+inf` rather than under-covering.
  - Uniform weights equal split conformal; zero-coupon/par PVs match closed forms to `1e-9`.
- **Adversarial & Edge Tests (61 tests):**
  - Corrupt/missing optional fields, rejected invalid core terms, extreme bonds, +3pp rate regime, `n_cal=5`, disjoint splits, `_CompiledHGB` sklearn parity, `ThreadPoolExecutor` concurrency, `.joblib` roundtrip, ACI recovery, `weighted` ESS, and UI helpers.

## 6. Empirical Benchmarks & Performance Metrics
- **Environment & Baseline:** Synthetic market, seed 7, `train/cal/test/shift = 6000/3000/3000/3000`, `alpha=0.1`, 1 thread, Python 3.14.7, scikit-learn 1.9.1; pipeline runtime `~26 s`.

| 90% Target | Cov (in-dist) | Cov (shift) | Width (shift) | Min-Slice (in / shift) |
|---|---|---|---|---|
| Constant-width | 0.906 (illiquid **0.731**) | **0.758** | 1.97 | 0.634 / 0.605 |
| Gaussian | 0.916 | 0.912 | 3.43 | 0.885 / 0.897 |
| Mondrian | 0.905 | 0.892 | 3.19 | 0.863 / 0.836 |
| Weighted | 0.909 | 0.890 | 3.20 | 0.885 / 0.873 |

- **Quantitative Findings:**
  - Over 300 splits (`n_cal=3000`), Mondrian averages `0.8999` (`sd=0.0081`; buckets `0.899/0.901/0.901`); seed-7 illiquid `0.867` is sampling noise (`sd=0.022`).
  - Scale tracks risk (`Spearman=0.447` in-dist, `0.538` shift; illiquid/liquid width `2.21x`); shift ECE is `0.004` (Mondrian) / `0.003` (Weighted) vs `0.027` (Gaussian); ESS ratio is `0.995` in-dist vs `0.355` shifted.
  - Under abrupt shock (2x noise, -1.25pt shift), static split drops to `0.309` while ACI hits `0.900` (`0.902` second half, finite width `7.92`).
  - Anchoring cuts MAE `19%` (`0.44` vs `0.54`) and `12%` at +3pp rates (`0.57` vs `0.65`); single-bond latency dropped **12.6x** (`p50=0.60 ms`, `p99=2.25 ms` vs `7.91/12.77 ms`; batch `42.8k bonds/s`).

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** Mondrian ensures per-bucket validity at higher small-bucket variance (`n_cal=100` illiquid `sd=0.075`); weight clipping (`[0.01, 50]`) trades exact guarantees for variance control; non-stationary shocks motivate ACI (`44` transient `inf` steps).
- **10x Scale:** Compiled single-bond inference removes Python dispatch overhead; at 10x batch (`>=30M` cash-flow cells), `present_value` `N x K` grid requires `~10k`-row chunking.

## 8. AI Assistance Audit Log
- **Tools:** Claude (Anthropic) and Gemini (Google Antigravity) assisted coding, tests, UI, and optimization.
- **Flaws Diagnosed & Fixed:**
  - *Wrong target density ratio in `cli.py`:* `fit_shift(shift)` ran once and was wrongly reused on `in_distribution` (`0.896` cov, `1.80` width); fixed per-scenario `fit_shift`, restoring `0.909` cov and `0.995` ESS.
  - *Generator, lock & UI concurrency flaws:* Fixed per-split curve redraws and adaptive rejection bounds; fixed silent test discovery failure; pinned omitted transitive deps; built `_CompiledHGB`; shallow-copied `pricer` in `run_batch_csv_pricing` to prevent shared-cache mutation.
