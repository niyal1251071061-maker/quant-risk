# Quantitative Risk Mitigation Platform (`quant-risk`) — Technical Audit Report

**Audit Date:** 2026-11-25  
**Scope:** Full workspace audit, temporal leakage inspection, evaluation methodology review, and modular scientific pipeline refactor.

---

## 1. Workspace Inventory

### Root (`c:\PROJECT\EDI\`)
- `palettes.html` — Color palette reference HTML.
- `.github/copilot-instructions.md` — Auto-generated baseline doc.
- `.venv-1/`, `.venv-2/`, `.venv-3/` — Python virtual environments.
- `quant-risk/` — Primary git repository containing the project.

### `quant-risk/` Directory Structure
| Path | Status | Notes |
|---|---|---|
| `src/__init__.py`, `data_loader.py`, `features.py`, `loss.py`, `metrics.py`, `walkforward.py` | **Broken / Empty** | All 6 files are **0 bytes**. No modular package exists. |
| `notebooks/01_data.ipynb`, `02_baseline.ipynb`, `03_custom_loss.ipynb`, `REVIEW_1_DEMO.ipynb` | **Legacy / Flawed** | `01_data.ipynb` contains direct `Target`-to-`Volatility` look-ahead leakage; notebooks reference `../data/nifty_features.parquet` (missing file). |
| `05_lambda_sweep.py`, `07_lambda_corrected.py` | **Broken** | Root-level scripts referencing non-existent `data/nifty_features.parquet`. |
| `scripts/04_evaluation.py` – `scripts/45_paper_trader.py`, `init_db.py` | **Fragmented** | 33 ad-hoc numbered scripts with duplicated metric/objective code, inconsistent compounding/Sortino formulas, and hardcoded test-set-tuned hyperparameters. |
| `data/NIFTY50_features.parquet` (2379 rows), `SP500_features.parquet` (2442 rows), `FTSE100_features.parquet` (2450 rows) | **Stale / Incomplete** | End at `2023-12-28`; no `data/raw/` vs `data/processed/` separation; no India VIX or CBOE VIX implied volatility features. |
| `reports/` | **Legacy Outputs** | Precomputed CSVs and PNGs from ad-hoc scripts (`FINAL_REVIEW1_SUMMARY.csv`, `baseline_*.csv`, `custom_*.csv`, etc.). |
| `api.py`, `app.py`, `app1.py`, `quant_risk.db` | **Out of Scope (Phase 1-3)** | FastAPI/Streamlit/SQLite serving layer; untouched during scientific refactor. |
| `requirements.txt` | **Incomplete** | Missing `xgboost`, `lightgbm`, `scikit-learn`, `scipy`, `statsmodels`, `pytest`, `pyarrow`. |
| `tests/` | **Missing** | Zero automated unit or leakage tests exist. |

---

## 2. Temporal & Look-Ahead Data Leakage Audit

1. **Direct `Target`-to-`Volatility` Leakage in `notebooks/01_data.ipynb` (Cell 0):**
   ```python
   df['Target'] = np.log(df['Close'] / df['Close'].shift(1)).shift(-1)
   df['Volatility'] = df['Target'].rolling(14).std() * np.sqrt(252)
   ```
   `Target` at time $t$ is $\log(\text{Close}_{t+1} / \text{Close}_t)$. Computing `Volatility` from `Target.rolling(14)` leaks future day $t+1$ price information into both the `Volatility` feature and the AVP-Loss penalty weight $\sigma_t$.  
   *(Note: `scripts/13_cross_market.py` later switched to `Log_Return_1d.rolling(14).std() * np.sqrt(252)`, which matches the current `data/*.parquet` files—max diff `0.0000000000` vs `Log_Return_1d.rolling(14)`—but `01_data.ipynb` still ships the leaked code.)*

2. **Missing 1-Day Purge Gap in Walk-Forward Validation:**
   `scripts/13_cross_market.py`, `scripts/15_optimize.py`, and `scripts/18_final_results.py` slice `tr = df.iloc[:i]; te = df.iloc[i:i+test_window]`. Because `Target[i-1]` is $\log(\text{Close}_i / \text{Close}_{i-1})$, there is no purge gap separating the last training label from the first test observation.

3. **Test-Set Hyperparameter Selection Bias (`scripts/15_optimize.py`):**
   `15_optimize.py` grid-searches 540 configurations (`6 depths × 10 lambdas × 3 lr × 3 reg_lambda`) directly on the out-of-sample walk-forward test predictions, ranks them by test MDD and Sortino, and hardcodes the winners (`NIFTY50: depth=6, lr=0.05`, `SP500: depth=8, lr=0.10`) into `scripts/18_final_results.py`.

4. **AVP-Loss Gradient/Hessian Scaling Inconsistency:**
   `05_lambda_sweep.py` and `07_lambda_corrected.py` use `grad = -2.0 * mult * (y - preds)` and `hess = 2.0 * mult`, whereas `13_cross_market.py`, `15_optimize.py`, and `18_final_results.py` drop the factor of `2.0` (`mult * (preds - y), mult`), which silently doubles the effective `reg_lambda` L2 penalty inside XGBoost.

---

## 3. Evaluation Flaws Audit

1. **Uncalibrated `Pred > 0` Threshold & Cash-Sitting Bias:**
   Inspection of the existing `reports/` CSVs reveals severe downward prediction bias in AVP-Loss:
   - **NIFTY 50:** Baseline `mean_pred = 0.000650` (exposure **66.8%**) vs. Custom AVP `mean_pred = 0.000351` (exposure **65.0%**).
   - **S&P 500:** Baseline `mean_pred = 0.000914` (exposure **77.7%**) vs. Custom AVP `mean_pred = 0.000065` (exposure **42.9%**).
   Because AVP-Loss penalizes over-prediction (`preds > y`) more heavily during high volatility, it shifts predicted returns downward. Using a naive `Pred > 0` cutoff causes the S&P 500 AVP model to sit in cash **57.1%** of the time, artificially suppressing MDD without proving superior timing skill.

2. **Missing Baselines:**
   The main evaluation (`18_final_results.py`) only compares AVP-Loss against a single XGBoost MSE model (`max_depth=4, n_estimators=100`). It omits **Buy & Hold**, **SMA-200 Trend Filter**, **XGBoost Huber Loss**, and **LightGBM MSE**.

3. **Missing Transaction Costs in Headline Results:**
   `18_final_results.py` and `FINAL_REVIEW1_SUMMARY.csv` report **0% transaction costs**. `27_transaction_costs.py` is a separate post-hoc script.

4. **Inconsistent Compounding & Inflated Sortino Calculation:**
   - `18_final_results.py` computes equity curves on log returns using `(1 + r).cumprod()` instead of `np.exp(r.cumsum())`.
   - `18_final_results.py` computes Sortino using `r[r < 0].std()`, which excludes zero-return (cash) days from the downside deviation denominator, inflating Sortino when a model sits in cash.

5. **Missing Metrics & Stationarity Checks:**
   - No ADF stationarity test on raw `Close` vs. `Log_Return_1d`.
   - No CAGR, Annualized Volatility, Sharpe Ratio, Calmar Ratio, % Market Exposure, or Downside Hit Rate in the main summary.

---

## 4. Concrete Fixes Being Applied (Phase 2 & 3)

1. **Modular Package (`quant-risk/src/`):** Implement type-hinted `config.py`, `data_loader.py`, `features.py`, `loss.py`, `walkforward.py`, `metrics.py`, and `experiments.py`.
2. **Fresh Real Data + VIX (`data_loader.py`):** Download `2014-01-01` to latest via `yfinance` for `^NSEI` + `^INDIAVIX` and `^GSPC` + `^VIX`. Forward-fill VIX only (never backward-fill). Save to `data/raw/` and `data/processed/` as Parquet.
3. **Leakage-Free Features (`features.py`):** Compute `Log_Return_1d` first, isolate `Target = Log_Return_1d.shift(-1)`, compute all 15 strictly past-only features (`Log_Return_1d`, `Log_Return_5d`, `Log_Return_10d`, `Volatility_14d`, `RSI_14`, `ATR_Ratio_14`, `MACD`, `MACD_Signal`, `BB_Width_20`, `Drawdown_20d`, `Drawdown_200d`, `Realized_Skew_20d`, `Volume_ZScore_20d`, `VIX_Close`, `VIX_Change_5d`), and log ADF stationarity tests.
4. **Numerically Stable AVP-Loss (`loss.py`):** Implement `avp_objective(preds, dtrain, lam)` with `grad = -2.0 * mult * (y - preds)`, `hess = 2.0 * mult`, and NaN/zero-Hessian guards.
5. **Strict Walk-Forward & Fair Benchmarking (`walkforward.py`, `metrics.py`, `experiments.py`):**
   - Expanding window (`min_train=1260`, `test=252`, `purge_gap=1`).
   - All 6 strategies: Buy & Hold, SMA-200, XGBoost (MSE), XGBoost (Huber), LightGBM (MSE), XGBoost (AVP-Loss).
   - Both **fold-calibrated threshold** (calibrated on inner validation split within each training fold) and **raw `Pred > 0`** reported transparently.
   - **0.10% (10 bps)** round-trip transaction cost per position turnover.
   - Full metrics + 2020 COVID & 2022 rate-hike crisis regimes + Diebold-Mariano p-values + $\lambda \in \{0.0, 0.5, 1.0, 2.5, 5.0\}$ ablation + Pareto & equity/drawdown plots in `reports/figures/`.
6. **Automated `pytest` Suite (`tests/`):** Finite-difference gradient/Hessian check (`test_loss.py`), bit-for-bit future perturbation leakage test, and walk-forward ordering test (`test_leakage.py`).

---

## 5. Verified Empirical Results (Real Data, 10 bps Transaction Costs)

All results below were generated by `python -m src.experiments` on real `yfinance` daily data (`2014-01-01` to `2026-11-24`), with strict expanding-window walk-forward validation (`min_train=1260`, `test=252`, `purge_gap=1`), fold-calibrated thresholds, and `0.10%` (10 bps) transaction cost per unit turnover.

- **NIFTY 50 (`^NSEI` + `^INDIAVIX`):** 3,167 raw rows (`2014-01-02` to `2026-11-23`), 2,967 processed rows (`2014-10-31` to `2026-11-20`), **1,706 OOS test days** (`2019-12-30` to `2026-11-20`).
- **S&P 500 (`^GSPC` + `^VIX`):** 3,244 raw rows (`2014-01-02` to `2026-11-24`), 3,044 processed rows (`2014-10-16` to `2026-11-23`), **1,764 OOS test days** (`2019-10-21` to `2026-10-27`).

### 5.1 ADF Stationarity Tests
| Market | Series | ADF Stat | p-value | Stationary (5%) |
|---|---|---:|---:|:---:|
| NIFTY50 | `Close` | +0.0259 | 9.6062e-01 | False |
| NIFTY50 | `Log_Return_1d` | -14.9661 | 1.2192e-27 | **True** |
| SP500 | `Close` | +0.6946 | 9.8973e-01 | False |
| SP500 | `Log_Return_1d` | -12.0102 | 3.1947e-22 | **True** |

### 5.2 Full Out-of-Sample Benchmark (10 bps Transaction Cost, $\lambda=1.0$ for AVP)
| Market | Strategy | CAGR | Ann Vol | Sharpe | Sortino | Calmar | MDD | Exposure | Downside Hit | RMSE | DM p vs MSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NIFTY50 | Buy & Hold | 11.32% | 17.87% | 0.600 | 0.804 | 0.294 | -38.44% | 100.0% | 0.0% | — | 0.0694 |
| NIFTY50 | SMA-200 Filter | 7.17% | 11.55% | 0.599 | 0.825 | 0.334 | **-21.49%** | 73.3% | 28.5% | — | 0.8524 |
| NIFTY50 | XGBoost (MSE) [Cal] | 6.10% | 16.52% | 0.359 | 0.477 | 0.172 | -35.58% | 76.8% | 24.5% | 0.011520 | 1.0000 |
| NIFTY50 | XGBoost (Huber) [Cal] | 1.07% | 15.85% | 0.067 | 0.088 | 0.031 | -34.77% | 61.4% | 39.7% | 0.011547 | 0.0341 |
| NIFTY50 | LightGBM (MSE) [Cal] | -1.46% | 14.98% | -0.099 | -0.128 | -0.043 | -33.87% | 64.4% | 34.0% | 0.011874 | 0.0413 |
| NIFTY50 | XGBoost (AVP, $\lambda=1.0$) [Cal] | 0.09% | 13.87% | 0.007 | 0.009 | 0.003 | -33.03% | 43.8% | 57.8% | **0.011337** | 0.0987 |
| NIFTY50 | XGBoost (MSE) [Raw>0] | 3.84% | 16.45% | 0.229 | 0.304 | 0.108 | -35.58% | 72.2% | 28.8% | 0.011520 | 0.2363 |
| NIFTY50 | XGBoost (AVP, $\lambda=1.0$) [Raw>0] | 0.35% | 13.80% | 0.026 | 0.033 | 0.011 | -33.02% | 42.6% | 59.0% | 0.011337 | 0.1187 |
| SP500 | Buy & Hold | **14.45%** | 19.92% | 0.678 | 0.939 | 0.426 | -33.93% | 100.0% | 0.0% | — | 0.0876 |
| SP500 | SMA-200 Filter | 9.91% | 12.31% | **0.767** | **1.037** | **0.466** | **-21.26%** | 79.9% | 22.2% | — | 0.7512 |
| SP500 | XGBoost (MSE) [Cal] | 8.01% | 17.81% | 0.432 | 0.577 | 0.223 | -35.87% | 82.4% | 19.2% | 0.012825 | 1.0000 |
| SP500 | XGBoost (Huber) [Cal] | 6.41% | 15.59% | 0.399 | 0.536 | 0.158 | -40.64% | 61.8% | 39.0% | 0.012749 | 0.7305 |
| SP500 | LightGBM (MSE) [Cal] | 4.47% | 15.72% | 0.278 | 0.384 | 0.137 | -32.60% | 50.6% | 50.2% | 0.013466 | 0.4324 |
| SP500 | XGBoost (AVP, $\lambda=1.0$) [Cal] | -1.57% | 15.40% | -0.102 | -0.139 | -0.049 | -32.00% | 24.6% | 74.3% | **0.012726** | 0.0601 |
| SP500 | XGBoost (MSE) [Raw>0] | 8.35% | 18.55% | 0.432 | 0.579 | 0.233 | -35.87% | 95.6% | 4.4% | 0.012825 | 0.8773 |
| SP500 | XGBoost (AVP, $\lambda=1.0$) [Raw>0] | -2.36% | 14.85% | -0.161 | -0.221 | -0.083 | -28.55% | 17.4% | 80.2% | 0.012726 | 0.0509 |

> **Honest Assessment:** With un-leaked features, 10 bps transaction costs, and fixed default hyperparameters (`max_depth=4`, $\lambda=1.0$), **Buy & Hold** and **SMA-200** outperform all ML models on full-sample Sharpe/Sortino/CAGR. At $\lambda=1.0$, AVP-Loss reduces MDD vs. XGBoost (MSE) (`-33.03%` vs `-35.58%` on NIFTY50; `-32.00%` vs `-35.87%` on SP500), but **underperforms XGBoost (MSE) on CAGR, Sharpe, and Sortino** because the asymmetric penalty still suppresses exposure (`43.8%` on NIFTY50, `24.6%` on SP500) and increases turnover on NIFTY50 (`558` vs `341` trades).

### 5.3 Crisis Regime Breakdown (10 bps Transaction Cost)
| Market | Regime | Strategy | CAGR | Sortino | MDD | Exposure |
|---|---|---|---:|---:|---:|---:|
| NIFTY50 | COVID_2020 | Buy & Hold | -43.83% | -1.369 | -37.63% | 100.0% |
| NIFTY50 | COVID_2020 | SMA-200 Filter | -1.47% | -0.311 | **-4.38%** | 20.8% |
| NIFTY50 | COVID_2020 | XGBoost (MSE) [Cal] | -35.02% | -1.044 | -32.66% | 79.2% |
| NIFTY50 | COVID_2020 | XGBoost (AVP, $\lambda=1.0$) [Cal] | -28.15% | -0.801 | -32.49% | 80.5% |
| NIFTY50 | RATE_HIKES_2022 | Buy & Hold | +3.51% | +0.258 | -16.47% | 100.0% |
| NIFTY50 | RATE_HIKES_2022 | SMA-200 Filter | -14.29% | -1.466 | -20.29% | 57.1% |
| NIFTY50 | RATE_HIKES_2022 | XGBoost (MSE) [Cal] | +5.87% | +0.453 | -18.98% | 93.2% |
| NIFTY50 | RATE_HIKES_2022 | XGBoost (AVP, $\lambda=1.0$) [Cal] | **+16.58%** | **+2.102** | **-8.66%** | 57.1% |
| SP500 | COVID_2020 | Buy & Hold | -17.43% | -0.466 | -33.93% | 100.0% |
| SP500 | COVID_2020 | SMA-200 Filter | -37.01% | -3.277 | **-18.07%** | 26.8% |
| SP500 | COVID_2020 | XGBoost (MSE) [Cal] | -64.40% | -2.695 | -35.87% | 65.9% |
| SP500 | COVID_2020 | XGBoost (AVP, $\lambda=1.0$) [Cal] | **-10.29%** | **-0.268** | -32.00% | 86.6% |
| SP500 | RATE_HIKES_2022 | Buy & Hold | -23.23% | -1.439 | -25.38% | 100.0% |
| SP500 | RATE_HIKES_2022 | SMA-200 Filter | -18.01% | -2.837 | **-15.04%** | 16.7% |
| SP500 | RATE_HIKES_2022 | XGBoost (MSE) [Cal] | -26.33% | -1.721 | -27.02% | 91.4% |
| SP500 | RATE_HIKES_2022 | XGBoost (AVP, $\lambda=1.0$) [Cal] | -30.59% | -2.057 | -27.72% | 87.6% |

### 5.4 Lambda Ablation Study (Calibrated, 10 bps Cost)
| Market | $\lambda$ | CAGR | Sharpe | Sortino | MDD | Exposure | RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| NIFTY50 | 0.0 | **9.60%** | **0.562** | **0.758** | -35.35% | 80.0% | **0.011320** |
| NIFTY50 | 0.5 | 0.30% | 0.021 | 0.028 | -35.03% | 49.1% | 0.011330 |
| NIFTY50 | 1.0 | 0.09% | 0.007 | 0.009 | -33.03% | 43.8% | 0.011337 |
| NIFTY50 | 2.5 | 1.54% | 0.113 | 0.147 | **-30.92%** | 41.4% | 0.011395 |
| NIFTY50 | 5.0 | 2.07% | 0.149 | 0.195 | -32.49% | 44.7% | 0.011808 |
| SP500 | 0.0 | **11.22%** | **0.613** | 0.877 | -29.36% | 90.2% | 0.012741 |
| SP500 | 0.5 | 8.86% | 0.609 | **0.900** | -23.73% | 64.2% | 0.012766 |
| SP500 | 1.0 | -1.57% | -0.102 | -0.139 | -32.00% | 24.6% | 0.012726 |
| SP500 | 2.5 | 5.78% | 0.446 | 0.647 | **-23.22%** | 23.5% | **0.012544** |
| SP500 | 5.0 | 4.68% | 0.333 | 0.455 | -31.74% | 24.4% | 0.012573 |

### 5.5 Automated Verification (`pytest -v`)
- `tests/test_leakage.py::test_strict_future_perturbation_zero_leakage` — **PASSED**
- `tests/test_leakage.py::test_walkforward_chronological_ordering_and_purge_gap` — **PASSED**
- `tests/test_loss.py::test_avp_finite_difference_gradient_and_hessian[0.0..5.0]` (5 cases) — **PASSED** (within `1e-5` tolerance)
- `tests/test_loss.py::test_avp_asymmetry_and_stability` — **PASSED**
- **Result:** `8 passed in 7.88s`

### 5.6 Generated Artifacts
- `quant-risk/data/raw/NIFTY50_raw.parquet`, `SP500_raw.parquet`
- `quant-risk/data/processed/NIFTY50_features.parquet`, `SP500_features.parquet`
- `quant-risk/reports/benchmark_summary.csv`, `adf_stationarity.csv`, `lambda_ablation.csv`
- `quant-risk/reports/figures/pareto_return_vs_mdd.png`, `equity_drawdown_NIFTY50.png`, `equity_drawdown_SP500.png`

