**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Piyush Kumar
**Institution & Roll Identifier:** Vellore Institute of Technology, Bhopal | 23BCE10572
**GitHub Repository Link:** `https://github.com/PiyushAI/Yubi-Assessment-Piyush-Kumar`
**Target Commit Hash:** `0e9fc81f6be223e4cc59240611de208829e527e5`

## 1. Problem Definition
Illiquid bonds lack reliable market prints. A valuation engine must emit both a point price and an interval whose stated confidence holds empirically: a 90% interval must cover realized prices >=90% of the time, including on illiquid bonds and under distribution shift.

## 2. Solution Approach with Use Case
An analyst submits bond CSVs (terms, curve, optional liquidity fields) and receives `price_point, price_lo, price_hi, sigma_hat` at chosen `1-alpha` using synthetic training or a persisted `.joblib` model.
1. Validate inputs: bad core terms raise `ValueError`; impossible optional values become `NaN`.
2. Compute risk-free PV benchmark `b(x)`.
3. ML learns credit/liquidity residual and error scale `sigma_hat(x)`.
4. Conformal calibration produces finite-sample-valid intervals.

**Trade-offs:** Conformal over Gaussian (distribution-free guarantee; Mondrian prevents illiquid under-coverage). Histogram GBM over deep nets (tabular, `NaN`-native, fast, reproducible).

## 3. User Interface Design
Headless CLI (`illiquid run | price | ablation`) plus a 5-tab **Streamlit Workbench** (`app.py` / `ui_helpers.py`) for interactive pricing, sensitivity sweeps, CSV batch export, calibration/ESS diagnostics, and ACI shock simulation.

## 4. System Architecture & Technical Approach
**Formulation.** `y = PV(c, T; z(t) + s) + eps`, with Nelson-Siegel zero `z`, spread `s`, and heavy-tailed heteroscedastic `eps`. Benchmark `b(x) = PV(s=0)`. Point `y_hat = b + f(x)`, `f` a `HistGradientBoostingRegressor` on `y - b`. Scale `sigma_hat(x)` fits **out-of-fold** `|y - y_hat|` (preventing in-sample shrinkage). Score `s_i = |y_i - y_hat_i| / sigma_hat_i` on held-out calibration data; interval `y_hat +/- q * sigma_hat` with `q` the `ceil((n+1)(1-alpha))`-th smallest score.
**Variants:** *split*; *Mondrian* (per liquidity bucket, default); *weighted* (Tibshirani 2019) via logistic density ratio `dQ/dP` on unlabelled target features; *ACI* (Gibbs & Candes 2021) updating `alpha_{t+1} = alpha_t + gamma*(alpha - err_t)` over a sliding window.
**Speed:** `_CompiledHGB` flattens trees for `N<=8` inference without `ColumnTransformer` or `threadpool_limits` overhead, and uses single-threaded `_predict_iterations` for batches.

## 5. Invariants, Concurrency & Edge Conditions
**Guaranteed:** `0 <= lo <= point <= hi`; intervals nest across confidence levels; identical seeds are byte-identical; outputs are batch-independent and thread-safe; tiny calibration sets or empty buckets return `+inf`; uniform weights equal split conformal; zero-coupon/par PVs match closed forms to `1e-9`.
**Tested (61 tests):** corrupt/missing optional fields, rejected bad core fields, extreme bonds, +3pp rate shift, `n_cal=5`, disjoint splits, lifecycle errors, `_CompiledHGB` parity, `ThreadPoolExecutor` concurrency, `.joblib` roundtrip, ACI recovery, `weighted` ESS, and UI helpers.

## 6. Empirical Benchmarks & Performance Metrics
*Setup:* synthetic market, seed 7, train/cal/test/shifted = 6000/3000/3000/3000, `alpha=0.1`, 1 thread, Python 3.14.7, scikit-learn 1.9.1. Runtime: 25.6 s.

| 90% Target | Cov (in-dist) | Cov (shift) | Width (shift) | Min-Slice (in / shift) |
|---|---|---|---|---|
| Constant-width | 0.906 (illiquid **0.731**) | **0.758** | 1.97 | 0.634 / 0.605 |
| Gaussian | 0.916 | 0.912 | 3.43 | 0.885 / 0.897 |
| Mondrian | 0.905 | 0.892 | 3.19 | 0.863 / 0.836 |
| Weighted | 0.909 | 0.890 | 3.20 | 0.885 / 0.873 |

Across 300 splits (`n_cal=3000`), Mondrian averages `0.8999` (sd `0.0081`; buckets `0.899/0.901/0.901`); seed-7 illiquid `0.867` is sampling noise (`sd=0.022`). Scale correlates with `|error|` (Spearman `0.447` in-dist, `0.538` shift; illiquid/liquid width `2.21x`). Under shift, ECE is `0.004` (Mondrian) / `0.003` (Weighted) vs `0.027` (Gaussian); ESS ratio is `0.995` in-dist vs `0.355` shifted. Under abrupt shock (2x noise, -1.25pt shift), static split drops to `0.309` while ACI hits `0.900` (`0.902` second half, finite width `7.92`). Anchoring cuts MAE `19%` (`0.44` vs `0.54`) and `12%` at +3pp rates (`0.57` vs `0.65`). Single-bond latency dropped **12.6x**: p50 `0.63 ms`, p99 `2.42 ms` (vs `7.91 / 12.77 ms`); batch `39.4k bonds/s`.

## 7. Trade-Off Analysis & Scalability Limits
*Trade-offs:* Mondrian ensures conditional validity but raises small-bucket variance (`n_cal=100`: illiquid sd `0.075`). Weight clipping (`[0.01, 50]`) bounds variance under severe shift at the cost of approximate coverage. Non-stationary shocks break exchangeability, motivating ACI (`44` transient `inf` steps).
*10x Scale:* Compiled single-bond inference eliminates dispatch overhead; at 10x batch (`>=30M` cash-flow cells), `present_value` `N x K` grid needs `~10k`-row chunking.

## 8. AI Assistance Audit Log
**Tools:** Claude (Anthropic) and Gemini (Google Antigravity) assisted coding, tests, and optimization.
**Flaws Diagnosed & Fixed:**
1. *Wrong target density ratio in `cli.py`:* `fit_shift(shift)` ran once and was wrongly reused on `in_distribution` (`0.896` cov, `1.80` width). Fixed per-scenario `fit_shift(tbl.drop(LABEL))`, restoring `0.909` coverage and `0.995` ESS ratio.
2. *Generator & harness bugs:* Initial generator redrew curves per split (breaking exchangeability) and used an adaptive envelope; fixed with shared `World` and analytic bound. Mutation harness failed discovery silently; fixed test packaging.
3. *Lock & latency flaws:* `requirements.lock.txt` omitted transitive deps, and per-call `threadpool_limits` + `ColumnTransformer` caused `~8 ms` single-bond latency. Pinned all transitive deps and built `_CompiledHGB`.
