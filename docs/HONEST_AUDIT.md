# QuantRisk Honest Forensic Audit (`HONEST_AUDIT.md`)

Reproducible anytime via:
```bash
python scripts/verify_truth.py
```

---

## 1. Verbatim Machine-Verified Output (`python scripts/verify_truth.py`)

```text
=== 1. RAW FILE & FEATURE INTEGRITY ===
Counts: raw=5, processed=5, models=25, reports_items=34
  NIFTY50   (^NSEI   ): raw=3167 [2014-01-02..2026-11-23] | proc=2967 [2014-10-31..2026-11-20] | feature_nans=0
  BANKNIFTY (^NSEBANK): raw=3174 [2014-01-01..2026-11-23] | proc=2974 [2014-10-29..2026-11-20] | feature_nans=0
  SP500     (^GSPC   ): raw=3244 [2014-01-02..2026-11-24] | proc=3044 [2014-10-16..2026-11-23] | feature_nans=0
  QQQ       (QQQ     ): raw=3244 [2014-01-02..2026-11-24] | proc=3044 [2014-10-16..2026-11-23] | feature_nans=0
  GLD       (GLD     ): raw=3244 [2014-01-02..2026-11-24] | proc=3044 [2014-10-16..2026-11-23] | feature_nans=0

=== 2. CSV VS. LIVE API EXACT MATCH CHECK (TOL=1e-4) ===
  PASS NIFTY50   (^NSEI   ): 13 strategies match CSV<=1e-4 | predict=Invested (danger=40) | sim_pts=286 | scenarios=3
  PASS BANKNIFTY (^NSEBANK): 13 strategies match CSV<=1e-4 | predict=Invested (danger=35) | sim_pts=287 | scenarios=3
  PASS SP500     (^GSPC   ): 13 strategies match CSV<=1e-4 | predict=Hold / Cash (danger=77) | sim_pts=295 | scenarios=3
  PASS QQQ       (QQQ     ): 13 strategies match CSV<=1e-4 | predict=Hold / Cash (danger=68) | sim_pts=295 | scenarios=3
  PASS GLD       (GLD     ): 13 strategies match CSV<=1e-4 | predict=Hold / Cash (danger=93) | sim_pts=295 | scenarios=3

=== 3. UNBIASED WIN/LOSS SCOREBOARD (lam=0.50, 10 bps) ===
  VN-LinEx [Overlay] vs Buy & Hold [Vol-Target]: CAGR=0/5, Sharpe=3/5, Sortino=3/5, MDD=5/5 | NIFTY50=[MDD] BANKNIFTY=[MDD] SP500=[Sharpe,Sortino,MDD] QQQ=[Sharpe,Sortino,MDD] GLD=[Sharpe,Sortino,MDD]
  VN-LinEx [Overlay] vs XGBoost (MSE) [Vol-Overlay]: CAGR=2/5, Sharpe=3/5, Sortino=3/5, MDD=3/5 | NIFTY50=[MDD] BANKNIFTY=[CAGR,Sharpe,Sortino] SP500=[Sharpe,Sortino,MDD] QQQ=[CAGR,Sharpe,Sortino] GLD=[MDD]

  Pairwise Diebold-Mariano Test: VN-LinEx [Overlay] vs MSE [Vol-Overlay] (10 bps net daily returns):
    NIFTY50  : DM_stat=-1.4543, p_value=0.1460 (not significant (p>=0.05))
    BANKNIFTY: DM_stat=+0.0140, p_value=0.9889 (not significant (p>=0.05))
    SP500    : DM_stat=-0.0533, p_value=0.9575 (not significant (p>=0.05))
    QQQ      : DM_stat=+0.0793, p_value=0.9368 (not significant (p>=0.05))
    GLD      : DM_stat=-1.7044, p_value=0.0885 (not significant (p>=0.05))

=== 4. STALE DOC & REPO HYGIENE AUDIT ===
  OK    README.md: consistent with benchmark_summary.csv & 30-test suite
  OK    FULL_SYSTEM_AUDIT.md: consistent with benchmark_summary.csv & 30-test suite
  OK    SECURITY_TEST_REPORT.md: consistent with benchmark_summary.csv & 30-test suite
  OK    Repo root hygiene: zero leftover temp audit scripts

AUDIT SUMMARY: failures=0
```

---

## 2. What Works

1. **Leakage-Free Quantitative Pipeline:**
   - All 5 market datasets (`NIFTY50`, `BANKNIFTY`, `SP500`, `QQQ`, `GLD`) contain 2,967–3,044 clean processed feature rows with `0` NaNs and strictly causal feature engineering (`test_strict_future_perturbation_zero_leakage`, `test_continuous_vol_overlay_zero_future_leakage`).
   - Expanding-window walk-forward validation preserves `purge_gap = 1` day and strictly in-fold calibration (`test_walkforward_chronological_ordering_and_purge_gap`).
   - Both custom XGBoost objectives (`avp_objective` and `vn_linex_objective`) match central finite-difference gradients and Hessians (`12/12` loss unit tests pass, strictly positive curvature `hess > 0`).
2. **Drawdown Compression & Tail-Risk Protection (`5/5` Markets vs. `Buy & Hold [Vol-Target]`):**
   - `VN-LinEx [Overlay]` cuts Max Drawdown compared to `Buy & Hold [Vol-Target]` on **5/5** markets (`-15.09%` vs. `-23.79%` NIFTY 50; `-28.34%` vs. `-34.62%` Bank Nifty; `-15.19%` vs. `-19.52%` S&P 500; `-16.90%` vs. `-20.41%` NASDAQ-100; `-17.64%` vs. `-23.26%` Gold ETF).
   - Beats `Buy & Hold [Vol-Target]` on **Sharpe & Sortino in 3/5** markets (**S&P 500** `0.877`/`1.213`, **NASDAQ-100** `1.056`/`1.479`, **Gold ETF** `0.831`/`1.146`).
3. **End-to-End API, Security & Frontend Parity:**
   - All `13` strategy rows per market returned by `GET /metrics/benchmarks` match `reports/benchmark_summary.csv` within `1e-4` (`0` mismatches).
   - `/predict`, `/simulate`, `/scenarios`, and `/metrics/benchmarks` serve all 5 markets cleanly (`30/30` pytest tests, `0` ruff errors, `0` TS/ESLint errors, `33,800 B` compiled Tailwind v4 CSS).

---

## 3. What Underperforms (Stated Plainly)

1. **Raw CAGR vs. `Buy & Hold [Vol-Target]` (`0/5`):**
   - `VN-LinEx [Overlay]` deploys `52.3%–65.6%` average capital (`mean(weights)`), compared to `85.1%–89.3%` for `Buy & Hold [Vol-Target]` and `100%` for `Buy & Hold`. Consequently, `VN-LinEx [Overlay]` trails `Buy & Hold [Vol-Target]` in CAGR on all 5 markets (`0/5`).
2. **Comparison Against Equally Overlaid `XGBoost (MSE) [Vol-Overlay]`:**
   - Once the **exact same** continuous volatility-targeted overlay is applied to standard MSE (`XGBoost (MSE) [Vol-Overlay]`), MSE actually achieves **higher Sharpe & Sortino on NIFTY 50** (`0.630`/`0.869` vs. `0.525`/`0.731`) and **Gold ETF** (`0.905`/`1.266` vs. `0.831`/`1.146`), and slightly lower MDD on **Bank Nifty** (`-26.38%` vs. `-28.34%`) and **NASDAQ-100** (`-15.44%` vs. `-16.90%`).
   - `VN-LinEx [Overlay]` leads `MSE [Vol-Overlay]` on **3/5** markets in Sharpe/Sortino (`BANKNIFTY`, `SP500`, `QQQ`) and **3/5** in MDD (`NIFTY50`, `SP500`, `GLD`).
   - **Most of the risk-adjusted improvement over raw `Buy & Hold` comes from volatility targeting**, not asymmetric loss alone.
3. **Lack of Statistical Significance on Daily Net Returns (`0/5` Markets):**
   - Pairwise Diebold-Mariano tests comparing `VN-LinEx [Overlay]` vs. `XGBoost (MSE) [Vol-Overlay]` on 10 bps daily net returns yield `p = 0.0885` (`GLD`), `0.1460` (`NIFTY50`), `0.9368` (`QQQ`), `0.9575` (`SP500`), and `0.9889` (`BANKNIFTY`) — **none** reach `p < 0.05`.
4. **Bank Nifty Struggle Across All ML Models:**
   - On Bank Nifty (`^NSEBANK`), both `MSE [Vol-Overlay]` (`Sharpe 0.223`, `CAGR 2.79%`) and `VN-LinEx [Overlay]` (`Sharpe 0.231`, `CAGR 2.82%`) trail `Buy & Hold [Vol-Target]` (`0.383`, `6.72%`) and `SMA-200 Filter` (`0.416`, `6.61%`, `MDD -20.37%`).

---

## 4. What Is Still Unverified Locally

1. **Docker Image Builds & Multi-Container Networking:** Docker Desktop / `docker` CLI is not installed on this Windows host, so `Dockerfile`, `frontend/Dockerfile`, and `docker-compose.yml` were verified statically only—never built or booted via `docker compose up --build`.
2. **Live Redis & Live PostgreSQL Backends:** Locally, the API fails over in `0.5s` to the thread-safe in-memory TTL cache and SQLite (`data/quant_risk.db`). Live Redis caching and PostgreSQL persistence remain unverified against running server instances on this host.
3. **Interactive Headless Browser Rendering:** `next build` and live HTTP CSS/HTML checks were verified programmatically (`200 OK`, `33,800 B` Tailwind v4 stylesheet), but visual DOM rendering across all 5 tabs in a live Chromium browser against a freshly restarted `next dev` + `uvicorn` pair should be spot-checked by the user after restarting PID `29944`.
4. **Commercial Data Licensing:** Ingestion uses `yfinance`, which is restricted to personal/educational/research use only and requires an institutional feed before production or commercial deployment.
