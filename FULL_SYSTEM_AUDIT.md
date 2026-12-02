# QuantRisk Full System Audit (`quant-risk/`)

**Audit Date:** 2026-11-25  
**Scope:** End-to-end verification of the ML walk-forward engine (`src/`), FastAPI backend (`src/api/`), Next.js 16 + Tailwind v4 frontend (`frontend/`), test/security suites (`tests/`), and container configuration.

---

## 1. Executive Health Summary

| Subsystem | Status | Verified Evidence |
|---|---|---|
| **Quantitative ML Engine (`src/`)** | **PASS** | 25 pre-trained `.joblib` models (`5` markets × `5` λ), strict causal features (`Vol_ZScore_252d`), purge gap = 1d, continuous vol-targeted overlay, 10 bps cost |
| **Backend FastAPI (`src/api/`)** | **PASS** | All endpoints (`/health`, `/markets`, `/predict`, `/simulate`, `/scenarios`, `/metrics/benchmarks`) return HTTP `200`, `NaN`-safe JSON, Redis→in-memory failover |
| **Security & Linting (`tests/`, `ruff`)** | **PASS** | `ruff check src tests app.py` → `All checks passed!`; `pytest -v` → `30 passed` (leakage, finite-diff AVP & VN-LinEx, SQLi/422, 413, 401, headers, rate limit) |
| **Frontend Styling (Tailwind v4)** | **PASS** | Fixed missing `@tailwindcss/postcss` + v3 `@tailwind` directives; compiled CSS grew from `8,163 B` (broken) to `33,800 B` with all utility classes |
| **All 5 Tabs & Header UI** | **PASS** | Fixed blank Equity Curve, Simulator 422/undefined fields, Comparison CSV casing mismatch, Drift status mapping, and React 19 ESLint hooks |
| **Frontend Build & Typecheck** | **PASS** | `npx tsc --noEmit` (`0` errors), `npm run lint` (`0` errors, `0` warnings), `npm run build` (`exit code 0`), live HTTP `200` on HTML + CSS |
| **Containerization (`Dockerfile`, `docker-compose.yml`)** | **PARTIAL** | Config files valid & updated (`libgomp1`, `frontend:3000`); Docker CLI not installed on Windows host so live container build was not executed |

---

## 2. Root Causes Found & Fixed

| Bug / Symptom | Root Cause (Exact File & Line) | Concrete Fix Applied |
|---|---|---|
| **Raw unstyled HTML buttons & black text on `localhost:3000`** | `frontend/package.json` installed Tailwind CSS `4.3.3` without `@tailwindcss/postcss` or `postcss.config.mjs`, and `frontend/app/globals.css` used deprecated Tailwind v3 `@tailwind base/components/utilities` directives (`2n2w1st2oliee.css` was `8,163 B` with zero color/spacing utilities). | Installed `@tailwindcss/postcss`, added `frontend/postcss.config.mjs`, rewrote `frontend/app/globals.css` with `@import "tailwindcss";`, explicit `@source` globs, and `@layer base`, removed conflicting `turbopack.rules["*.css"]` in `frontend/next.config.ts`, and cleared `.next/`. Compiled CSS is now `33,800 B` served at HTTP `200`. |
| **Offline Next.js build failure on Google Fonts** | `frontend/app/layout.tsx` imported `Inter` from `next/font/google`, failing in offline/sandboxed builds when `fonts.googleapis.com` is unreachable. | Replaced `next/font/google` with system `font-sans` stack on `<body className="font-sans bg-[#0B0F19] text-slate-100 antialiased min-h-screen">`. |
| **Runtime `TypeError: predict.vix_level.toFixed` on Tab 1** | `src/api/schemas.py` returned `vix_close` and `volatility_14d`, while `OverviewTab.tsx` read `predict.vix_level` and `predict.realized_vol_1m`. | Aligned `frontend/lib/types.ts` to `vix_close` & `volatility_14d`; added `Number.isFinite` null-safe guards in `OverviewTab.tsx`; guarded `src/api/main.py` (`schemas.py` `float \| None`) so `NaN`/`Inf` can never serialize. |
| **Blank Walk-Forward Equity Curve & Drawdown chart (Tab 1)** | `GET /metrics/benchmarks` returns `equity_series.equity` and `drawdown_pct` as strategy-keyed dicts (`dict[str, list[float]]`), whereas `OverviewTab.tsx` indexed `equity[i]` directly (`undefined`). | Updated `OverviewTab.tsx` to map all 4 strategy curves (`Buy & Hold`, `SMA-200 Filter`, `XGBoost (MSE) [Cal]`, `XGBoost (AVP) [Overlay]`), convert wealth ratios to cumulative `%`, downsample cleanly (~260 pts), and render explicit `height={320}` / `height={160}` Recharts containers. |
| **Drift badge always red & K-S/Wasserstein showing `N/A`** | `DriftInfo` in `schemas.py` uses `status: "normal" \| "watch" \| "retrain_recommended"`, `ks_p_value`, and `wasserstein_distance` (`as_of_date` is on `PredictResponse`), whereas frontend checked `"OK"`, `ks_pvalue`, `wasserstein`, and `drift.as_of_date`. | Added `driftLabel()` / `driftBadgeClasses()` in `frontend/lib/utils.ts` and updated `Header.tsx`, `OverviewTab.tsx`, and `ExplainabilityTab.tsx` to read exact `DriftInfo` keys. |
| **Simulator HTTP `422` & blank/NaN cards (Tab 2)** | `SimulatorTab.tsx` sent `preset="full_history"` (API expects `"full"`) and `PortfolioCard.tsx` expected `profit_loss` / `worst_drawdown_amount` / `worst_drawdown_pct` instead of `total_profit` / `worst_crash_loss` / `mdd_pct` and `"AVP-Loss Shield (Overlay)"`. | Fixed `SimPreset` to `"full" \| "covid_2020" \| "rate_hikes_2022"`, aligned all `StrategySimResult` and `series` keys, added Indian (`₹1,00,000`) / US (`$10,000`) quick-amount buttons, and reset component state cleanly via `key={selectedTicker}`. |
| **Empty Model Comparison table & Pareto scatter (Tab 3)** | `benchmark_summary.csv` and `lambda_ablation.csv` return PascalCase keys (`Strategy`, `CAGR`, `Sharpe`, `MDD`, `Lambda`, `Mode`) while `ComparisonTab.tsx` read lowercase keys (`strategy`, `cagr`, `lam`). | Updated `ComparisonTab.tsx` and `types.ts` to match exact CSV columns, filtered `lambda_ablation` by `Mode === "Overlay"` (5 `λ` points), added `Total_Return` to `crisis_regimes` in `src/api/main.py`, and highlighted best Sharpe/Sortino/MDD per market. |
| **KPI formatting & UI polish bugs** | `14-Day Realized Vol` showed `+14.40%` (leading `+`), calm volatility wasn't emerald, DangerGauge `0`/`100` labels were dim (`#475569`), Plain-English Brief rendered 1 unsplit paragraph, `GuideTab.tsx` had duplicate `CAGR` React key, and `ComparisonTab`/`OverviewTab` triggered React 19 `set-state-in-effect` ESLint errors. | Removed `+` from realized vol (`14.40%`), fixed `volColor()`, brightened `0`/`100` gauge labels (`#94a3b8`), structured 3 scannable brief bullets, used circular `i` tooltip buttons, unified sticky Header + Tabs (no `top-[105px]` overlap), deduplicated Guide keys, and refactored `useEffect` loading states cleanly. |

---

## 3. API-to-Frontend Contract Verification Table

Verified programmatically across all 5 markets (`^NSEI`, `^NSEBANK`, `^GSPC`, `QQQ`, `GLD`) and all 3 simulator presets:

| Endpoint | HTTP | Payload Size | Verified Array Lengths / Latency |
|---|---:|---:|---|
| `GET /health` | `200` | `524 B` | `loaded_models=25`, `db=sqlite`, `cache=in-memory-fallback` |
| `GET /markets` | `200` | `795 B` | `5` markets (`^NSEI`, `^NSEBANK`, `^GSPC`, `QQQ`, `GLD`) |
| `GET /predict?ticker=^NSEI&lam=0.5` | `200` | `1,890 B` | Cold `40.88 ms` (`MISS`) / Warm `0.07 ms` (`HIT`), `danger=40` (`Caution`), `signal=Invested`, `vol=0.1440`, `vix=17.32` |
| `GET /predict?ticker=^NSEBANK&lam=0.5` | `200` | `1,879 B` | Cold `37.48 ms` (`MISS`) / Warm `0.09 ms` (`HIT`), `danger=35` (`Caution`), `signal=Invested`, `vol=0.1691`, `vix=17.32` |
| `GET /predict?ticker=^GSPC&lam=0.5` | `200` | `1,980 B` | Cold `40.70 ms` (`MISS`) / Warm `0.08 ms` (`HIT`), `danger=77` (`High Danger`), `signal=Hold / Cash`, `vol=0.3763`, `vix=26.62` |
| `GET /predict?ticker=QQQ&lam=0.5` | `200` | `1,968 B` | Cold `199.70 ms` (`MISS`) / Warm `0.08 ms` (`HIT`), `danger=68` (`High Danger`), `signal=Hold / Cash`, `vol=0.5537`, `vix=26.62` |
| `GET /predict?ticker=GLD&lam=0.5` | `200` | `1,983 B` | Cold `27.46 ms` (`MISS`) / Warm `0.07 ms` (`HIT`), `danger=93` (`High Danger`), `signal=Hold / Cash`, `vol=0.3642`, `vix=31.25` |
| `GET /metrics/benchmarks?ticker=^NSEI&lam=0.5` | `200` | — | `dates=1706`, `eq_keys=5`, `full_oos=13`, `crisis=26`, `pareto_overlay=5` |
| `GET /metrics/benchmarks?ticker=^NSEBANK&lam=0.5` | `200` | — | `dates=1713`, `eq_keys=5`, `full_oos=13`, `crisis=26`, `pareto_overlay=5` |
| `GET /metrics/benchmarks?ticker=^GSPC&lam=0.5` | `200` | — | `dates=1764`, `eq_keys=5`, `full_oos=13`, `crisis=26`, `pareto_overlay=5` |
| `GET /metrics/benchmarks?ticker=QQQ&lam=0.5` | `200` | — | `dates=1764`, `eq_keys=5`, `full_oos=13`, `crisis=26`, `pareto_overlay=5` |
| `GET /metrics/benchmarks?ticker=GLD&lam=0.5` | `200` | — | `dates=1764`, `eq_keys=5`, `full_oos=13`, `crisis=26`, `pareto_overlay=5` |
| `GET /simulate` (`full` / `covid_2020` / `rate_hikes_2022`) | `200` | `4.7–15.8 KB` | `15/15` market×preset runs returned finite values, `4` strategies, `77–295` chart points |
| `GET /scenarios` (`lam=0.5`) | `200` | — | `5/5` markets returned `3` tail metrics (`95% CVaR`, best/worst `1Y`) & `3` named regimes |

---

## 4. 5-Market Quantitative Benchmark Audit (10 bps Cost, Full OOS, λ = 0.50)

Measured directly from `reports/benchmark_summary.csv` with true `Exposure = mean(weights)` (strictly out-of-sample expanding walk-forward, `purge_gap=1d`, 10 bps transaction cost per unit turnover):

| Market | Strategy | CAGR | Sharpe | Sortino | MDD | Exposure | Ann. Turnover | Trades |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **NIFTY 50** | Buy & Hold | **11.32%** | 0.600 | 0.804 | -38.44% | 100.0% | 0.15x | 1 |
| **NIFTY 50** | Buy & Hold [Vol-Target] | 8.35% | 0.622 | 0.852 | -23.79% | 87.7% | 2.37x | 72 |
| **NIFTY 50** | SMA-200 Filter | 7.17% | 0.599 | 0.825 | -21.49% | 73.3% | 5.76x | 39 |
| **NIFTY 50** | XGBoost (MSE) [Cal] | 5.82% | 0.343 | 0.456 | -35.58% | 76.7% | 50.67x | 343 |
| **NIFTY 50** | **XGBoost (MSE) [Vol-Overlay]** | 6.59% | **0.630** | **0.869** | -18.03% | 67.3% | 4.66x | 122 |
| **NIFTY 50** | Legacy AVP (λ=0.5) [Overlay] | 1.78% | 0.117 | 0.153 | -32.67% | 55.2% | 12.41x | 84 |
| **NIFTY 50** | XGBoost (VN-LinEx) [Overlay] | 4.53% | 0.525 | 0.731 | **-15.09%** | 56.2% | 4.62x | 117 |
| **Bank Nifty** | Buy & Hold | **10.28%** | 0.414 | 0.556 | -47.86% | 100.0% | 0.15x | 1 |
| **Bank Nifty** | Buy & Hold [Vol-Target] | 6.72% | 0.383 | 0.525 | -34.62% | 85.1% | 2.33x | 78 |
| **Bank Nifty** | SMA-200 Filter | 6.61% | **0.416** | **0.593** | **-20.37%** | 73.3% | 6.62x | 45 |
| **Bank Nifty** | XGBoost (MSE) [Cal] | -2.92% | -0.153 | -0.200 | -39.64% | 60.5% | 78.56x | 534 |
| **Bank Nifty** | XGBoost (MSE) [Vol-Overlay] | 2.79% | 0.223 | 0.305 | -26.38% | 60.8% | 5.24x | 134 |
| **Bank Nifty** | Legacy AVP (λ=0.5) [Overlay] | 3.95% | 0.176 | 0.232 | -47.86% | 77.7% | 7.94x | 54 |
| **Bank Nifty** | XGBoost (VN-LinEx) [Overlay] | 2.82% | 0.231 | 0.311 | -28.34% | 62.4% | 4.81x | 116 |
| **S&P 500** | Buy & Hold | **14.45%** | 0.678 | 0.939 | -33.92% | 100.0% | 0.14x | 1 |
| **S&P 500** | Buy & Hold [Vol-Target] | 12.72% | 0.845 | 1.171 | -19.52% | 89.3% | 1.73x | 56 |
| **S&P 500** | SMA-200 Filter | 9.91% | 0.767 | 1.037 | -21.26% | 79.9% | 5.86x | 41 |
| **S&P 500** | XGBoost (MSE) [Cal] | 8.01% | 0.432 | 0.577 | -35.87% | 82.4% | 11.86x | 83 |
| **S&P 500** | XGBoost (MSE) [Vol-Overlay] | 9.10% | 0.763 | 1.037 | -21.72% | 73.0% | 2.62x | 66 |
| **S&P 500** | Legacy AVP (λ=0.5) [Overlay] | 13.06% | 0.776 | 1.110 | -25.96% | 72.7% | 4.71x | 33 |
| **S&P 500** | **XGBoost (VN-LinEx) [Overlay]** | 9.01% | **0.877** | **1.213** | **-15.19%** | 65.6% | 4.44x | 121 |
| **NASDAQ-100** | Buy & Hold | **20.77%** | 0.770 | 1.081 | -35.62% | 100.0% | 0.14x | 1 |
| **NASDAQ-100** | Buy & Hold [Vol-Target] | 20.14% | 1.017 | 1.442 | -20.41% | 85.1% | 1.73x | 57 |
| **NASDAQ-100** | SMA-200 Filter | 19.19% | 0.987 | 1.372 | -22.33% | 81.2% | 3.29x | 23 |
| **NASDAQ-100** | XGBoost (MSE) [Cal] | 15.03% | 0.646 | 0.914 | -42.52% | 74.7% | 23.00x | 161 |
| **NASDAQ-100** | XGBoost (MSE) [Vol-Overlay] | 15.17% | 1.014 | 1.428 | **-15.44%** | 66.7% | 3.42x | 118 |
| **NASDAQ-100** | Legacy AVP (λ=0.5) [Overlay] | 4.69% | 0.238 | 0.329 | -35.39% | 48.2% | 7.57x | 53 |
| **NASDAQ-100** | **XGBoost (VN-LinEx) [Overlay]** | 15.33% | **1.056** | **1.479** | -16.90% | 64.2% | 4.50x | 131 |
| **Gold ETF** | Buy & Hold | **15.06%** | 0.762 | 1.054 | -26.40% | 100.0% | 0.14x | 1 |
| **Gold ETF** | Buy & Hold [Vol-Target] | 12.44% | 0.802 | 1.100 | -23.26% | 86.7% | 2.22x | 75 |
| **Gold ETF** | SMA-200 Filter | 10.32% | 0.605 | 0.825 | -32.55% | 74.2% | 9.14x | 64 |
| **Gold ETF** | XGBoost (MSE) [Cal] | 9.81% | 0.608 | 0.870 | -27.80% | 74.4% | 50.43x | 353 |
| **Gold ETF** | **XGBoost (MSE) [Vol-Overlay]** | 9.80% | **0.905** | **1.266** | -21.19% | 62.3% | 5.47x | 140 |
| **Gold ETF** | Legacy AVP (λ=0.5) [Overlay] | 14.60% | 0.859 | 1.225 | -18.16% | 84.5% | 8.14x | 57 |
| **Gold ETF** | XGBoost (VN-LinEx) [Overlay] | 7.74% | 0.831 | 1.146 | **-17.64%** | 52.3% | 6.13x | 146 |

- **Fair Attribution Win/Loss (`λ = 0.50`, 10 bps):**
  - `VN-LinEx [Overlay]` vs. `Buy & Hold [Vol-Target]`: `CAGR=0/5`, `Sharpe=3/5` (`SP500`, `QQQ`, `GLD`), `Sortino=3/5`, `MDD=5/5`.
  - `VN-LinEx [Overlay]` vs. `XGBoost (MSE) [Vol-Overlay]`: `CAGR=2/5` (`BANKNIFTY`, `QQQ`), `Sharpe=3/5` (`BANKNIFTY`, `SP500`, `QQQ`), `Sortino=3/5`, `MDD=3/5` (`NIFTY50`, `SP500`, `GLD`).
  - Pairwise Diebold-Mariano p-values (`VN-LinEx [Overlay]` vs. `MSE [Vol-Overlay]`): `0.1460` (`NIFTY50`), `0.9889` (`BANKNIFTY`), `0.9575` (`SP500`), `0.9368` (`QQQ`), `0.0885` (`GLD`) — not statistically significant at `p < 0.05`.
- **Tail-Risk Scenario Highlights (`GET /scenarios`, λ = 0.50):**
  - **NIFTY 50 (`₹1,00,000`):** 95% Daily CVaR reduced from `-2.651%` (`-₹2,651/day`) to `-1.291%` (`-₹1,291/day`); Worst Month cut from `-37.24%` to `-12.38%`; COVID-2020 MDD `-12.73%` vs. `-37.63%` (Buy & Hold). Best 1Y rally: `+37.52%` vs. `+90.63%`.
  - **S&P 500 (`$10,000`):** 95% Daily CVaR reduced from `-2.963%` (`-$296/day`) to `-1.513%` (`-$151/day`); Worst 1Y crash `-13.45%` (`-$1,345`) vs. `-20.96%` (`-$2,096`); 2022 Rate-Hike return `-11.41%` (`MDD -14.15%`) vs. `-19.69%` (`MDD -25.38%`). Best 1Y rally: `+29.10%` vs. `+74.78%`.

---

## 5. Test & Security Suite Results

| Check | Command | Exact Observed Result |
|---|---|---|
| **Python Lint** | `ruff check src tests app.py` | `All checks passed!` (exit code `0`) |
| **Python Test + Security + Contract Suite** | `pytest -v` | **`30 passed`, 1 warning in `17.74s`** (`test_api.py` 7, `test_leakage.py` 4, `test_loss.py` 12, `test_security.py` 7) |
| **TypeScript Check** | `npx tsc --noEmit` | `0` errors (exit code `0`) |
| **ESLint (Next 16 / React 19)** | `npm run lint` | `0` errors, `0` warnings (exit code `0`) |
| **Production Build** | `npm run build` | `Compiled successfully in 4.1s`, `Finished TypeScript in 5.6s`, static routes `/` & `/_not-found` generated (exit code `0`) |
| **Compiled CSS Verification** | Static file + live HTTP check | `frontend/.next/static/chunks/2tp4i05ogmoxd.css` = **`33,800 B`**, HTTP `200`, contains `.flex`, `.rounded-xl`, `.bg-emerald-600`, `.text-slate-100`, `.px-4`, `.py-3` |

---

## 6. Tab-by-Tab Feature Refinement Checklist

- **Header & Shell (`Header.tsx`, `DisclaimerBar.tsx`, `page.tsx`):** Unified sticky shell prevents header/tab overlap; active market, Risk Shield, and Simple/Quant Mode pills use crisp dark-theme borders/focus rings; accurate `Drift: Normal/Watch/Retrain` badge and live API ms pill.
- **Tab 1 — Overview & Risk Shield (`OverviewTab.tsx`, `DangerGauge.tsx`, `MetricCard.tsx`):** Crisp `0`/`100` gauge ticks, non-truncated `Invested`/`Hold / Cash` badge, `14-Day Realized Vol` without `+`, elevated-vol Amber/Rose color logic, circular `i` tooltip popovers, 3 structured Plain-English Brief bullets, and working multi-strategy Equity (`height=320`) + Drawdown (`height=160`) Recharts visualizations.
- **Tab 2 — Portfolio Crash Simulator (`SimulatorTab.tsx`, `PortfolioCard.tsx`):** Fixed preset enum (`full`, `covid_2020`, `rate_hikes_2022`), Indian (`₹1,00,000`) & US (`$10,000`) locale formatting + quick-select amount pills, honest `crash_money_saved` banner, 4 aligned strategy cards, and multi-line Recharts currency chart.
- **Tab 3 — Model Comparison (`ComparisonTab.tsx`):** Exact CSV column bindings, horizontal scroll table with circular `i` header tooltips, highlighted best Sharpe/Sortino/MDD, 5-point `λ` Pareto scatter (`Mode === "Overlay"`), and Crisis Stress Tests with non-annualized `Total_Return`.
- **Tab 4 — Why This Signal? (`ExplainabilityTab.tsx`):** Horizontal SHAP bar chart switching between `human_label` (Simple) and `feature` (Quant), `ReferenceLine x={0}`, 5 System Health cards including API Uptime & `25` loaded models, accurate K-S/Wasserstein drift readout, and collapsed `"Show Developer JSON"` toggle.
- **Tab 5 — User Guide & Full Forms (`GuideTab.tsx`):** "What Is QuantRisk For?" + "30-Second Quick Start", instant-filterable 18-term glossary, and duplicate-key-free 18-item Full Forms table.

---

## 7. Known Limitations & Next Steps

1. **Docker CLI Absent on Host:** `Dockerfile`, `frontend/Dockerfile`, and `docker-compose.yml` were updated and validated statically, but live `docker compose up --build` could not run on this host because Docker Desktop is not installed.
2. **In-Memory Cache & SQLite Fallback Locally:** Local runs automatically fail over in `0.5s` from Redis (`127.0.0.1:6379`) to the thread-safe in-memory TTL cache and from PostgreSQL to local SQLite (`quantrisk.db`); live Redis + PostgreSQL run automatically under `docker-compose.yml`.
3. **Dynamic `λ` Replay Across Endpoints:** `/metrics/benchmarks`, `/simulate`, and `/scenarios` now load per-`λ` OOS series (`oos_predictions_{MARKET}_lam{λ}.parquet`) dynamically rather than hardcoding `λ=0.50`.
4. **Data Source Licensing:** Market ingestion uses `yfinance` (non-commercial research/educational use only; switch to an authorized market data vendor feed before any commercial deployment).
5. **Restart Active Dev Servers:** An earlier `next dev` instance (PID `29944`) was already running on port `3000`; restart both `uvicorn` and `npm run dev` so the browser loads the rebuilt Tailwind v4 CSS and updated schema contracts.
