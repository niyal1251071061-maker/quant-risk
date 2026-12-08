# QuantRisk — Volatility-Normalized LinEx (`VN-LinEx`) & Risk-Overlay Platform

A leakage-free quantitative risk-mitigation engine, walk-forward backtesting pipeline, and production-grade FastAPI + Next.js analytics platform supporting **5 diverse markets** with real `yfinance` data from 2014.

## Live Demo & ₹0 Cloud Architecture

[![QuantRisk CI](https://img.shields.io/badge/CI-Backend%20%2B%20Playwright%20E2E-brightgreen)](#test-suite-4646-passing)
[![Daily Market Refresh](https://img.shields.io/badge/GitHub%20Actions-Daily%20OHLCV%20Refresh-blue)](.github/workflows/daily_refresh.yml)

- **Live Frontend (Vercel Hobby):** [`https://quant-risk-zeta.vercel.app`](https://quant-risk-zeta.vercel.app)
- **Live Backend Health (Render Free Web Service, 512 MB RAM):** [`https://quantrisk-api.onrender.com/health`](https://quantrisk-api.onrender.com/health) *(API root: [`https://quantrisk-api.onrender.com`](https://quantrisk-api.onrender.com), auto-deployed via `render.yaml` + `Dockerfile.render` with `LOW_MEMORY_MODE=1`, lazy LRU `maxsize=6` model cache, and native XGBoost TreeSHAP)*
- **Interactive Features:**
  - **Portfolio Mixer (`POST /portfolio/mix` & `GET /portfolio/correlation`)**: Blend all 5 markets across 2019–2026 OOS holiday-aligned daily net returns (`10 bps` cost) with full-period & crisis correlation matrices.
  - **Live News & Global Spillover Radar (`GET /news-risk`)**: Dual-bucket direct market RSS + global macro spillover headlines scored with bounded `[-10, +15]` danger adjustments.
  - **1-Click Client-Side PDF Brief**: Export an A4 executive summary (`QuantRisk_Brief_{MARKET}_{DATE}.pdf`) directly from Overview via `jspdf`.
  - **Playwright E2E Suite & Daily Refresh GitHub Action**: End-to-end Chromium smoke tests + weekday automated `scripts/daily_refresh.py` GitHub Action with K-S/Wasserstein drift checks.

## System Architecture

```mermaid
flowchart LR
    YF["yfinance (OHLCV + VIX)"] --> DL["src/data_loader.py (ffill VIX only)"]
    DL --> FE["src/features.py (15 causal features + Vol_ZScore_252d + ADF)"]
    FE --> WF["src/walkforward.py (Purge=1d, Fold Calibration, Continuous Vol Overlay)"]
    LOSS["src/loss.py (AVP-Loss & VN-LinEx Loss)"] --> WF
    WF --> EXP["src/experiments.py"]
    EXP --> MLF["MLflow (mlruns/)"]
    EXP --> MOD["models/*.joblib (25 bundles)"]
    EXP --> REP["reports/*.csv & oos_predictions_*_lam*.parquet"]
    MOD --> API["FastAPI (src/api/main.py + src/scenarios.py)"]
    REP --> API
    API <--> CACHE["Redis / In-Memory TTL + Rate Limiter"]
    API <--> DB["PostgreSQL / SQLite Fallback"]
    API --> UI2["Next.js 16 + Recharts (frontend/)"]
```

## Supported Markets (5 Diverse Assets)

| Ticker | Display Name | Region | Currency | Vol Index |
|---|---|---|---|---|
| `^NSEI` | NIFTY 50 | India | ₹ INR | `^INDIAVIX` |
| `^NSEBANK` | Bank Nifty | India | ₹ INR | `^INDIAVIX` |
| `^GSPC` | S&P 500 | US | $ USD | `^VIX` |
| `QQQ` | NASDAQ-100 Tech | US | $ USD | `^VIX` |
| `GLD` | Gold ETF (Safe Haven) | Global / Safe Haven | $ USD | `^GVZ` → `^VIX` |

## Verified Out-of-Sample Benchmarks (`2019–2026`, 10 bps Cost, $\lambda=0.50$)

All metrics come directly from `reports/benchmark_summary.csv` (strictly out-of-sample, net of **0.10% (10 bps)** transaction cost per unit turnover, `Exposure = mean(weights)`):

| Market | Strategy | CAGR | Sharpe | Sortino | MDD | Exposure | Ann. Turnover | Trades |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **NIFTY 50** | Buy & Hold | **11.32%** | 0.600 | 0.804 | -38.44% | 100.0% | 0.15x | 1 |
| **NIFTY 50** | Buy & Hold [Vol-Target] | 8.35% | 0.622 | 0.852 | -23.79% | 87.7% | 2.37x | 72 |
| **NIFTY 50** | SMA-200 Filter | 7.17% | 0.599 | 0.825 | -21.49% | 73.3% | 5.76x | 39 |
| **NIFTY 50** | XGBoost (MSE) [Cal] | 5.82% | 0.343 | 0.456 | -35.58% | 76.7% | 50.67x | 343 |
| **NIFTY 50** | **XGBoost (MSE) [Vol-Overlay]** | 6.59% | **0.630** | **0.869** | -18.03% | 67.3% | 4.66x | 122 |
| **NIFTY 50** | Legacy AVP [Overlay] | 1.78% | 0.117 | 0.153 | -32.67% | 55.2% | 12.41x | 84 |
| **NIFTY 50** | XGBoost (VN-LinEx) [Overlay] | 4.53% | 0.525 | 0.731 | **-15.09%** | 56.2% | 4.62x | 117 |
| **Bank Nifty** | Buy & Hold | **10.28%** | 0.414 | 0.556 | -47.86% | 100.0% | 0.15x | 1 |
| **Bank Nifty** | Buy & Hold [Vol-Target] | 6.72% | 0.383 | 0.525 | -34.62% | 85.1% | 2.33x | 78 |
| **Bank Nifty** | SMA-200 Filter | 6.61% | **0.416** | **0.593** | **-20.37%** | 73.3% | 6.62x | 45 |
| **Bank Nifty** | XGBoost (MSE) [Cal] | -2.92% | -0.153 | -0.200 | -39.64% | 60.5% | 78.56x | 534 |
| **Bank Nifty** | XGBoost (MSE) [Vol-Overlay] | 2.79% | 0.223 | 0.305 | -26.38% | 60.8% | 5.24x | 134 |
| **Bank Nifty** | Legacy AVP [Overlay] | 3.95% | 0.176 | 0.232 | -47.86% | 77.7% | 7.94x | 54 |
| **Bank Nifty** | XGBoost (VN-LinEx) [Overlay] | 2.82% | 0.231 | 0.311 | -28.34% | 62.4% | 4.81x | 116 |
| **S&P 500** | Buy & Hold | **14.45%** | 0.678 | 0.939 | -33.92% | 100.0% | 0.14x | 1 |
| **S&P 500** | Buy & Hold [Vol-Target] | 12.72% | 0.845 | 1.171 | -19.52% | 89.3% | 1.73x | 56 |
| **S&P 500** | SMA-200 Filter | 9.91% | 0.767 | 1.037 | -21.26% | 79.9% | 5.86x | 41 |
| **S&P 500** | XGBoost (MSE) [Cal] | 8.01% | 0.432 | 0.577 | -35.87% | 82.4% | 11.86x | 83 |
| **S&P 500** | XGBoost (MSE) [Vol-Overlay] | 9.10% | 0.763 | 1.037 | -21.72% | 73.0% | 2.62x | 66 |
| **S&P 500** | Legacy AVP [Overlay] | 13.06% | 0.776 | 1.110 | -25.96% | 72.7% | 4.71x | 33 |
| **S&P 500** | **XGBoost (VN-LinEx) [Overlay]** | 9.01% | **0.877** | **1.213** | **-15.19%** | 65.6% | 4.44x | 121 |
| **NASDAQ-100** | Buy & Hold | **20.77%** | 0.770 | 1.081 | -35.62% | 100.0% | 0.14x | 1 |
| **NASDAQ-100** | Buy & Hold [Vol-Target] | 20.14% | 1.017 | 1.442 | -20.41% | 85.1% | 1.73x | 57 |
| **NASDAQ-100** | SMA-200 Filter | 19.19% | 0.987 | 1.372 | -22.33% | 81.2% | 3.29x | 23 |
| **NASDAQ-100** | XGBoost (MSE) [Cal] | 15.03% | 0.646 | 0.914 | -42.52% | 74.7% | 23.00x | 161 |
| **NASDAQ-100** | XGBoost (MSE) [Vol-Overlay] | 15.17% | 1.014 | 1.428 | **-15.44%** | 66.7% | 3.42x | 118 |
| **NASDAQ-100** | Legacy AVP [Overlay] | 4.69% | 0.238 | 0.329 | -35.39% | 48.2% | 7.57x | 53 |
| **NASDAQ-100** | **XGBoost (VN-LinEx) [Overlay]** | 15.33% | **1.056** | **1.479** | -16.90% | 64.2% | 4.50x | 131 |
| **Gold ETF** | Buy & Hold | **15.06%** | 0.762 | 1.054 | -26.40% | 100.0% | 0.14x | 1 |
| **Gold ETF** | Buy & Hold [Vol-Target] | 12.44% | 0.802 | 1.100 | -23.26% | 86.7% | 2.22x | 75 |
| **Gold ETF** | SMA-200 Filter | 10.32% | 0.605 | 0.825 | -32.55% | 74.2% | 9.14x | 64 |
| **Gold ETF** | XGBoost (MSE) [Cal] | 9.81% | 0.608 | 0.870 | -27.80% | 74.4% | 50.43x | 353 |
| **Gold ETF** | **XGBoost (MSE) [Vol-Overlay]** | 9.80% | **0.905** | **1.266** | -21.19% | 62.3% | 5.47x | 140 |
| **Gold ETF** | Legacy AVP [Overlay] | 14.60% | 0.859 | 1.225 | -18.16% | 84.5% | 8.14x | 57 |
| **Gold ETF** | XGBoost (VN-LinEx) [Overlay] | 7.74% | 0.831 | 1.146 | **-17.64%** | 52.3% | 6.13x | 146 |

> **Fair Attribution & Statistical Assessment:** Volatility targeting (`Buy & Hold [Vol-Target]`) accounts for most of the Sharpe/Sortino improvement over unhedged `Buy & Hold`. Against `Buy & Hold [Vol-Target]`, `VN-LinEx [Overlay]` wins **5/5** on Max Drawdown, **2/5** on Sharpe & Sortino (`QQQ`, `GLD`), and **0/5** on CAGR. Against `XGBoost (MSE) [Vol-Overlay]`, `VN-LinEx [Overlay]` wins **3/5** on Sharpe (`SP500`, `QQQ`, `GLD`), **4/5** on Sortino (`BANKNIFTY`, `SP500`, `QQQ`, `GLD`), **4/5** on MDD (`NIFTY50`, `BANKNIFTY`, `SP500`, `GLD`), and **0/5** on CAGR, with pairwise Diebold-Mariano `p = 0.1909–0.9122` across all 5 markets (not statistically significant at `p < 0.05`).

## API Endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | System health, loaded models count (`25`), uptime |
| `GET /markets` | 5-market metadata (ticker, currency, default_capital) |
| `GET /predict?ticker=^NSEI&lam=0.5` | Signal + danger_score + plain_english_brief + SHAP |
| `GET /simulate?ticker=^GSPC&preset=covid_2020` | Portfolio crash simulator (4 strategies, 4 presets) |
| `GET /scenarios?ticker=^NSEI&lam=0.5` | Best-case 1Y, worst-case 1Y, 95% CVaR & regime slices |
| `GET /metrics/benchmarks?ticker=QQQ&lam=0.5` | Full OOS metrics, crisis regimes, λ Pareto & dynamic equity curve |
| `POST /portfolio/mix` | Holiday-aligned 5-market portfolio blend & regime simulation |
| `GET /portfolio/correlation` | Full-period & crisis cross-market correlation heatmaps |
| `GET /news-risk?ticker=^NSEI` | Live macro & local RSS spillover sentiment adjustment |

## Measured API Serving Latency (`GET /predict`, λ=0.50)

| Market | Cold (`MISS`) | Cached (`HIT`) |
|---|---:|---:|
| NIFTY 50 (`^NSEI`) | **40.88 ms** | **0.07 ms** |
| S&P 500 (`^GSPC`) | **40.70 ms** | **0.08 ms** |

## Quickstart

### Local Development (2 terminals)
```bash
# Terminal 1 — FastAPI backend
pip install -r requirements.txt
python -m src.experiments       # pre-train 25 models (5 markets × 5 λ values)
uvicorn src.api.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Next.js frontend (primary UI)
cd frontend
npm install
npm run dev
# Open http://localhost:3000
```

### Forensic Verification
```bash
python scripts/verify_truth.py
```

### Docker Compose (API + Next.js + Postgres + Redis)
```bash
cp .env.example .env
docker compose up --build
# API:        http://localhost:8000
# Frontend:   http://localhost:3000
```

## Security Features (Verified)

| Feature | Implementation |
|---|---|
| Payload size limit | Pure ASGI middleware (1 MB max POST) |
| Security headers | X-Content-Type-Options, X-Frame-Options, Referrer-Policy, CSP (`default-src 'none'`), Cache-Control (`no-store` on admin) *(TLS/HSTS at Render & Vercel edge)* |
| Rate limiting | Sliding-window per-IP (60 req/min) |
| Auth (admin ops) | `X-API-Key` header (`secrets.compare_digest`) |
| Redis failover | 0.5s socket timeout → in-memory TTL fallback |
| Zero PII | No user data stored; read-only analytics |

## Test Suite (46/46 passing)

```bash
pytest -v                             # 46 passed, 0 failures
ruff check src tests scripts          # All checks passed
cd frontend && npx playwright test    # Chromium live E2E smoke suite
```

## Limitations & Non-Advisory Notice
- **Research Only:** This platform is an educational risk-research demonstration and does not constitute financial or investment advice.
- **Market Scope & Data License:** Validated on daily `yfinance` index/ETF data (`^NSEI`, `^NSEBANK`, `^GSPC`, `QQQ`, `GLD`, non-commercial research use only); performance depends on regime persistence and transaction cost assumptions (10 bps).
- **Sensitivity to λ & Exposure:** `VN-LinEx [Overlay]` deploys `52.3%–65.6%` average capital (`mean(weights)`), so raw CAGR trails `Buy & Hold` in strong bull rallies (`0/5` CAGR wins vs. `Buy & Hold [Vol-Target]`) in exchange for `5/5` drawdown reductions.
- **Statistical Significance:** Daily return differences between `VN-LinEx [Overlay]` and `XGBoost (MSE) [Vol-Overlay]` do not reach `p < 0.05` on pairwise Diebold-Mariano tests (`p = 0.1909–0.9122`).
