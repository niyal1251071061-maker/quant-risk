"""Hardened FastAPI application serving pre-trained AVP-Loss models, benchmarks, and simulator."""
from __future__ import annotations

import logging
import math
import os
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from src.api.cache import CacheAndRateLimiter
from src.api.schemas import (
    AllowedTicker,
    BenchmarksResponse,
    CleanupResponse,
    DriftInfo,
    HealthResponse,
    MarketMeta,
    MarketsResponse,
    ModelFeedbackResponse,
    NewsRiskResponse,
    PortfolioCorrelationResponse,
    PortfolioMixRequest,
    PortfolioMixResponse,
    PredictResponse,
    RefreshResponse,
    RetrainMarketResult,
    RetrainResponse,
    RiskBaselinesResponse,
    ScenariosResponse,
    ShapDriver,
    SimPreset,
    SimulateResponse,
    StrategySimResult,
)
from src.api.security import (
    PayloadSizeLimitMiddleware,
    SecurityHeadersMiddleware,
    compute_semaphore,
    require_admin_key,
)
from src.config import (
    ALLOWED_ORIGIN_REGEX,
    ALLOWED_ORIGINS,
    CACHE_TTL_SECONDS,
    DEFAULT_AVP_LAMBDA,
    EXPORTS_DIR,
    FEATURE_COLUMNS,
    HIGH_VOL_THRESHOLD,
    LAMBDA_GRID,
    MARKETS,
    MODEL_CACHE_MAXSIZE,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    SCENARIO_WINDOWS,
    TICKER_TO_MARKET,
)
from src.data_loader import download_market_data
from src.db.models import DriftEvent, PredictionLog
from src.db.session import get_db, get_db_backend_name, init_db
from src.drift import detect_return_drift
from src.explain import compute_shap_attributions
from src.features import compute_features, save_processed_dataset
from src.feedback import summarize_latest_feedback
from src.metrics import apply_transaction_costs
from src.news import NEWS_CACHE_TTL_SECONDS, get_market_news_risk
from src.portfolio import (
    PORTFOLIO_TICKERS,
    compute_cross_asset_correlations,
    normalize_portfolio_weights,
    simulate_blended_portfolio,
)
from src.scenarios import compute_market_scenarios
from src.tracking import log_experiment_run
from src.walkforward import apply_continuous_vol_overlay, train_and_save_production_model

DISCLAIMER = (
    "Analytical risk research tool only — NOT financial or investment advice. "
    "Past walk-forward performance does not guarantee future returns."
)
logger = logging.getLogger(__name__)


def _is_low_memory_mode() -> bool:
    """Return True when lazy bounded LRU model loading is active."""
    return os.getenv("LOW_MEMORY_MODE", "0").strip().lower() in {"1", "true", "yes"}


class AppState:
    def __init__(self) -> None:
        self.start_time = time.monotonic()
        self.models: OrderedDict[tuple[str, float], dict[str, Any]] = OrderedDict()
        self.available_model_paths: dict[tuple[str, float], Path] = {}
        self.datasets: dict[str, pd.DataFrame] = {}
        self.cache = CacheAndRateLimiter()


state = AppState()


def _cache_model_bundle(key: tuple[str, float], bundle: dict[str, Any]) -> None:
    """Store a model bundle in the bounded LRU cache when LOW_MEMORY_MODE is active."""
    state.models[key] = bundle
    state.models.move_to_end(key)
    if _is_low_memory_mode():
        maxsize = max(1, MODEL_CACHE_MAXSIZE)
        while len(state.models) > maxsize:
            state.models.popitem(last=False)


def _load_artifacts() -> None:
    state.models.clear()
    state.available_model_paths.clear()
    state.datasets.clear()
    low_mem = _is_low_memory_mode()
    for market_name in MARKETS:
        proc_path = PROCESSED_DATA_DIR / f"{market_name}_features.parquet"
        if proc_path.exists():
            state.datasets[market_name] = pd.read_parquet(proc_path)
        for lam in LAMBDA_GRID:
            mpath = MODELS_DIR / f"{market_name}_avp_lam{lam:.2f}.joblib"
            if mpath.exists():
                key = (market_name, float(lam))
                state.available_model_paths[key] = mpath
                if not low_mem:
                    state.models[key] = joblib.load(mpath)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    _load_artifacts()
    state.cache.invalidate_prefix("predict:")
    state.cache.invalidate_prefix("benchmarks:")
    state.cache.invalidate_prefix("simulate:")
    state.cache.invalidate_prefix("scenarios:")
    state.cache.invalidate_prefix("risk_baselines:")
    state.cache.invalidate_prefix("feedback:")
    state.cache.invalidate_prefix("news:")
    state.cache.invalidate_prefix("portfolio_mix:")
    state.cache.invalidate_prefix("portfolio_corr:")
    yield


app = FastAPI(
    title="QuantRisk AVP-Loss API",
    version="2.1.0",
    description="Hardened quantitative risk & regime analytics API.",
    lifespan=lifespan,
)

app.add_middleware(PayloadSizeLimitMiddleware)
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=ALLOWED_ORIGIN_REGEX,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


def _enforce_rate_limit(request: Request) -> None:
    ip = request.client.host if request.client else "unknown"
    if not state.cache.check_rate_limit(ip):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Try again shortly.",
        )


def _nearest_model(market: str, lam: float) -> dict[str, Any]:
    available = sorted(
        {k for k in state.available_model_paths if k[0] == market}
        | {k for k in state.models if k[0] == market}
    )
    if not available:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"No pre-trained model loaded for {market}. Run src.experiments first.",
        )
    best_key = min(available, key=lambda k: abs(k[1] - lam))
    if best_key in state.models:
        state.models.move_to_end(best_key)
        return state.models[best_key]

    mpath = state.available_model_paths.get(best_key)
    if mpath is None or not mpath.exists():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model artifact missing for {market} at lam={best_key[1]:.2f}.",
        )
    bundle = joblib.load(mpath)
    _cache_model_bundle(best_key, bundle)
    return bundle


def _snap_lambda(lam: float) -> float:
    return float(min(LAMBDA_GRID, key=lambda x: abs(x - lam)))


def _load_oos_df(market: str, lam: float) -> tuple[pd.DataFrame, float]:
    snap = _snap_lambda(lam)
    lam_path = REPORTS_DIR / f"oos_predictions_{market}_lam{snap:.2f}.parquet"
    if lam_path.exists():
        return pd.read_parquet(lam_path), snap
    fallback_path = REPORTS_DIR / f"oos_predictions_{market}.parquet"
    if fallback_path.exists():
        return pd.read_parquet(fallback_path), float(DEFAULT_AVP_LAMBDA)
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Out-of-sample walk-forward series missing for {market}.",
    )


def _compute_danger_score(
    df: pd.DataFrame,
    vol_14d: float,
    vix_close: float,
    drift_status: str,
) -> tuple[int, str]:
    vol_series = df["Volatility_14d"].to_numpy(dtype=np.float64)
    vol_pct = float(np.mean(vol_series <= vol_14d)) if len(vol_series) > 0 else 0.5
    vix_norm = float(np.clip((vix_close - 12.0) / 28.0, 0.0, 1.0))
    drift_bonus = 20.0 if drift_status == "retrain_recommended" else (10.0 if drift_status == "watch" else 0.0)
    score = int(np.clip(round(50.0 * vol_pct + 35.0 * vix_norm + drift_bonus), 0, 100))
    if score >= 65:
        return score, "High Danger"
    if score >= 35:
        return score, "Caution"
    return score, "Calm"


def _get_cached_news_risk(market: str) -> tuple[dict[str, Any], str]:
    """Fetch macro news spillover radar with a 30-minute TTL cache."""
    cache_key = f"news:{market}"
    cached, cache_status = state.cache.get_json(cache_key)
    if cached is not None:
        return cached, "HIT"
    data = get_market_news_risk(market)
    state.cache.set_json(cache_key, data, ttl_seconds=NEWS_CACHE_TTL_SECONDS)
    return data, cache_status


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    available_keys = sorted(set(state.available_model_paths) | set(state.models))
    return HealthResponse(
        status="ok",
        db_backend=get_db_backend_name(),
        cache_backend=state.cache.backend_name,
        loaded_models=[f"{m}_lam{l:.2f}" for m, l in available_keys],
        uptime_seconds=round(time.monotonic() - state.start_time, 2),
    )


@app.get("/markets", response_model=MarketsResponse)
def list_markets() -> MarketsResponse:
    items = [
        MarketMeta(
            ticker=cfg.ticker,  # type: ignore[arg-type]
            market=cfg.name,
            display_name=cfg.display_name,
            region=cfg.region,
            currency=cfg.currency,
            currency_symbol=cfg.currency_symbol,
            default_capital=cfg.default_capital,
        )
        for cfg in MARKETS.values()
    ]
    return MarketsResponse(markets=items)


@app.get("/predict", response_model=PredictResponse)
def predict(
    request: Request,
    ticker: AllowedTicker = Query(..., description="Allowlisted market ticker"),
    lam: float = Query(default=DEFAULT_AVP_LAMBDA, ge=0.0, le=5.0),
    db: Session = Depends(get_db),
) -> PredictResponse:
    _enforce_rate_limit(request)
    t0 = time.perf_counter()
    market = TICKER_TO_MARKET[ticker]
    cfg = MARKETS[market]

    cache_key = f"predict:{market}:{lam:.2f}"
    cached, cache_status = state.cache.get_json(cache_key)
    if cached is not None:
        cached.setdefault("lam", lam)
        cached.setdefault("quant_danger_score", cached.get("danger_score", 0))
        cached.setdefault("news_risk_adjustment", 0)
        cached.setdefault("combined_danger_score", cached.get("danger_score", 0))
        cached["cache_status"] = "HIT"
        cached["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return PredictResponse(**cached)

    if market not in state.datasets or state.datasets[market].empty:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Processed dataset unavailable for {market}.",
        )

    df = state.datasets[market]
    bundle = _nearest_model(market, lam)
    booster: xgb.Booster = bundle["booster"]
    best_it: int = int(bundle["best_iteration"])
    tau: float = float(bundle["threshold"])
    val_std: float = float(bundle.get("val_pred_std", 0.002))
    feat_cols: list[str] = bundle.get("feature_cols", FEATURE_COLUMNS)

    df_tail = df.iloc[-min(250, len(df)) :]
    X_latest = df_tail[feat_cols].iloc[[-1]]
    X_sample = df_tail[feat_cols]
    preds_tail = booster.predict(xgb.DMatrix(df_tail[feat_cols]), iteration_range=(0, best_it))
    pred_ret = float(preds_tail[-1])

    raw_vol = float(df_tail["Volatility_14d"].iloc[-1])
    raw_vix = float(df_tail["VIX_Close"].iloc[-1])
    vol_14d: float | None = raw_vol if math.isfinite(raw_vol) else None
    vix_close: float | None = raw_vix if math.isfinite(raw_vix) else None
    eff_vol = vol_14d if vol_14d is not None else 0.15
    eff_vix = vix_close if vix_close is not None else 18.0
    vol_regime = "High Volatility" if eff_vol >= HIGH_VOL_THRESHOLD else "Normal Volatility"

    weights_tail = apply_continuous_vol_overlay(
        preds_tail,
        df_tail["Volatility_14d"].to_numpy(dtype=np.float64),
        df_tail["Close"].to_numpy(dtype=np.float64),
        df_tail["SMA_200"].to_numpy(dtype=np.float64),
        threshold=tau,
        pred_std=max(val_std, 1e-6),
        target_vol=float(bundle.get("target_vol", 0.16)),
        base_floor=float(bundle.get("base_floor", 0.55)),
        deadband=float(bundle.get("deadband", 0.15)),
    )
    alloc_w = float(weights_tail[-1])
    alloc_pct = round(alloc_w * 100.0, 1)
    cash_pct = round(max(0.0, 100.0 - alloc_pct), 1)

    in_uncertainty_band = abs(pred_ret - tau) < 0.25 * val_std
    guardrail: str | None = None
    if eff_vol >= HIGH_VOL_THRESHOLD or in_uncertainty_band:
        guardrail = "Elevated Volatility / Narrow Conviction Band — Manual Due Diligence Advised"

    if alloc_w >= 0.85:
        signal_short = "Full Allocation"
        signal = f"Risk-On ({alloc_pct:.1f}% Equity / {cash_pct:.1f}% Cash)"
    elif alloc_w >= 0.45:
        signal_short = "Scaled Exposure"
        signal = f"Vol-Targeted ({alloc_pct:.1f}% Equity / {cash_pct:.1f}% Cash)"
    elif alloc_w >= 0.05:
        signal_short = "Defensive"
        signal = f"Defensive Tilt ({alloc_pct:.1f}% Equity / {cash_pct:.1f}% Cash)"
    else:
        signal_short = "Cash"
        signal = "Risk-Off (0.0% Equity / 100.0% Cash)"

    drift_raw = detect_return_drift(
        bundle["reference_returns"],
        df["Log_Return_1d"].to_numpy(dtype=np.float64),
    )
    quant_danger_score, _ = _compute_danger_score(
        df, eff_vol, eff_vix, drift_raw["status"]
    )
    news_data, _ = _get_cached_news_risk(market)
    news_adj = int(news_data.get("news_risk_adjustment", 0))
    combined_danger_score = int(np.clip(quant_danger_score + news_adj, 0, 100))
    danger_label = (
        "High Danger"
        if combined_danger_score >= 65
        else ("Caution" if combined_danger_score >= 35 else "Calm")
    )

    shap_raw = compute_shap_attributions(booster, X_sample, X_latest, top_k=5)
    drivers = [ShapDriver(**d) for d in shap_raw["local_drivers"]]
    drift_info = DriftInfo(**drift_raw)

    top_driver = drivers[0].human_label if drivers else "Recent Market Trend"
    drift_phrase = (
        "market patterns look normal compared to history"
        if drift_info.status == "normal"
        else "recent market behavior is shifting, so extra caution is warranted"
    )
    vol_text = f"{vol_14d * 100:.1f}% annualized" if vol_14d is not None else "unavailable"
    vix_text = f"{vix_close:.1f}" if vix_close is not None else "N/A"
    plain_brief = (
        f"As of {df.index.max().date()}, our risk shield recommends '{signal_short}' "
        f"({alloc_pct:.1f}% equity / {cash_pct:.1f}% cash) for {cfg.display_name} with a "
        f"Danger Score of {combined_danger_score}/100 ({danger_label}). "
        f"Recent market turbulence is {vol_text} and the fear index sits at "
        f"{vix_text}. The biggest factor in today's reading is {top_driver}, and {drift_phrase}."
    )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    payload = {
        "ticker": ticker,
        "market": market,
        "display_name": cfg.display_name,
        "currency_symbol": cfg.currency_symbol,
        "as_of_date": str(df.index.max().date()),
        "lam": float(bundle["lambda"]),
        "predicted_return": pred_ret,
        "calibrated_threshold": tau,
        "recommended_allocation_pct": alloc_pct,
        "signal": signal,
        "signal_short": signal_short,
        "danger_score": combined_danger_score,
        "quant_danger_score": quant_danger_score,
        "news_risk_adjustment": news_adj,
        "combined_danger_score": combined_danger_score,
        "danger_label": danger_label,
        "volatility_regime": vol_regime,
        "volatility_14d": vol_14d,
        "vix_close": vix_close,
        "uncertainty_guardrail": guardrail,
        "drift": drift_info.model_dump(),
        "top_shap_drivers": [d.model_dump() for d in drivers],
        "plain_english_brief": plain_brief,
        "cache_status": cache_status,
        "latency_ms": latency_ms,
        "disclaimer": DISCLAIMER,
    }
    state.cache.set_json(cache_key, payload)

    try:
        db.add(
            PredictionLog(
                ticker=ticker,
                market=market,
                lam=float(bundle["lambda"]),
                predicted_return=pred_ret,
                signal=signal,
                volatility_14d=eff_vol,
                drift_status=drift_info.status,
                cache_status=cache_status,
                latency_ms=latency_ms,
            )
        )
        db.add(DriftEvent(market=market, **drift_raw))
        db.commit()
    except Exception:
        logger.exception("Failed to persist prediction/drift audit record")
        db.rollback()

    return PredictResponse(**payload)


@app.get("/simulate", response_model=SimulateResponse)
def simulate_portfolio(
    request: Request,
    ticker: AllowedTicker = Query(..., description="Allowlisted market ticker"),
    lam: float = Query(default=DEFAULT_AVP_LAMBDA, ge=0.0, le=5.0),
    capital: float | None = Query(default=None, ge=100.0, le=100_000_000.0),
    preset: SimPreset = Query(default="full"),
) -> SimulateResponse:
    _enforce_rate_limit(request)
    t0 = time.perf_counter()
    market = TICKER_TO_MARKET[ticker]
    cfg = MARKETS[market]
    cap = float(capital) if capital is not None else cfg.default_capital
    snap_lam = _snap_lambda(lam)

    cache_key = f"simulate:{market}:{snap_lam:.2f}:{cap:.2f}:{preset}"
    cached, cache_status = state.cache.get_json(cache_key)
    if cached is not None:
        cached.setdefault("lam", snap_lam)
        cached["cache_status"] = "HIT"
        cached["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return SimulateResponse(**cached)

    oos_df, snap_lam = _load_oos_df(market, snap_lam)
    if preset in SCENARIO_WINDOWS:
        _, start_d, end_d = SCENARIO_WINDOWS[preset]
        oos_df = oos_df.loc[(oos_df.index >= start_d) & (oos_df.index <= end_d)]

    if oos_df.empty:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No OOS data in preset '{preset}' for {market}.",
        )

    actual = oos_df["Actual"].to_numpy(dtype=np.float64)
    vnl_col = "pos_XGB_VNL_overlay" if "pos_XGB_VNL_overlay" in oos_df.columns else "pos_XGB_AVP_overlay"
    mse_col = "pos_XGB_MSE_overlay" if "pos_XGB_MSE_overlay" in oos_df.columns else "pos_XGB_MSE_cal"
    strategy_cols = [
        ("Buy & Hold", "pos_BuyHold"),
        ("Buy & Hold [Vol-Target]", "pos_BH_voltarget"),
        ("SMA-200 Filter", "pos_SMA200"),
        ("XGBoost (MSE) [Vol-Overlay]", mse_col),
        ("VN-LinEx Shield (Overlay)", vnl_col),
    ]

    sim_results: list[dict[str, Any]] = []
    full_series: dict[str, np.ndarray] = {}
    for label, col in strategy_cols:
        net = apply_transaction_costs(actual, oos_df[col].to_numpy(dtype=np.float64))
        vals = cap * np.exp(np.cumsum(net))
        peaks = np.maximum.accumulate(vals)
        dd_money = vals - peaks
        dd_pct = (vals - peaks) / peaks
        full_series[label] = vals
        sim_results.append(
            StrategySimResult(
                strategy=label,
                final_value=round(float(vals[-1]), 2),
                total_profit=round(float(vals[-1] - cap), 2),
                total_return_pct=round(float((vals[-1] / cap - 1.0) * 100.0), 2),
                worst_crash_loss=round(float(np.min(dd_money)), 2),
                mdd_pct=round(float(np.min(dd_pct) * 100.0), 2),
            ).model_dump()
        )

    bh_row = next(r for r in sim_results if r["strategy"] == "Buy & Hold")
    vnl_row = next(r for r in sim_results if "VN-LinEx" in r["strategy"])
    bh_crash = abs(bh_row["worst_crash_loss"])
    avp_crash = abs(vnl_row["worst_crash_loss"])
    crash_saved = round(float(bh_crash - avp_crash), 2)

    # Downsample to <= 260 points for fast frontend chart rendering
    n = len(oos_df)
    step = max(1, n // 260)
    idx = np.arange(0, n, step)
    if idx[-1] != n - 1:
        idx = np.append(idx, n - 1)
    dates_ds = [str(oos_df.index[i].date()) for i in idx]
    series_ds = {
        label: [round(float(vals[i]), 2) for i in idx]
        for label, vals in full_series.items()
    }

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    payload = {
        "ticker": ticker,
        "market": market,
        "display_name": cfg.display_name,
        "currency_symbol": cfg.currency_symbol,
        "capital": cap,
        "preset": preset,
        "lam": float(lam),
        "days": int(n),
        "start_date": str(oos_df.index.min().date()),
        "end_date": str(oos_df.index.max().date()),
        "crash_money_saved": crash_saved,
        "strategies": sim_results,
        "dates": dates_ds,
        "series": series_ds,
        "cache_status": cache_status,
        "latency_ms": latency_ms,
    }
    state.cache.set_json(cache_key, payload)
    return SimulateResponse(**payload)


@app.get("/scenarios", response_model=ScenariosResponse)
def get_scenarios(
    request: Request,
    ticker: AllowedTicker = Query(..., description="Allowlisted market ticker"),
    lam: float = Query(default=DEFAULT_AVP_LAMBDA, ge=0.0, le=5.0),
    capital: float | None = Query(default=None, ge=100.0, le=100_000_000.0),
) -> ScenariosResponse:
    _enforce_rate_limit(request)
    t0 = time.perf_counter()
    market = TICKER_TO_MARKET[ticker]
    cfg = MARKETS[market]
    cap = float(capital) if capital is not None else cfg.default_capital
    snap_lam = _snap_lambda(lam)

    cache_key = f"scenarios:{market}:{snap_lam:.2f}:{cap:.2f}"
    cached, cache_status = state.cache.get_json(cache_key)
    if cached is not None:
        cached.setdefault("lam", snap_lam)
        cached["cache_status"] = "HIT"
        cached["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return ScenariosResponse(**cached)

    oos_df, snap_lam = _load_oos_df(market, snap_lam)
    computed = compute_market_scenarios(oos_df, cap)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    payload = {
        "ticker": ticker,
        "market": market,
        "display_name": cfg.display_name,
        "currency_symbol": cfg.currency_symbol,
        "capital": cap,
        "lam": snap_lam,
        "tail_metrics": computed["tail_metrics"],
        "named_regimes": computed["named_regimes"],
        "cache_status": cache_status,
        "latency_ms": latency_ms,
    }
    state.cache.set_json(cache_key, payload)
    return ScenariosResponse(**payload)


@app.get("/metrics/benchmarks", response_model=BenchmarksResponse)
def get_benchmarks(
    request: Request,
    ticker: AllowedTicker = Query(..., description="Allowlisted market ticker"),
    lam: float = Query(default=DEFAULT_AVP_LAMBDA, ge=0.0, le=5.0),
) -> BenchmarksResponse:
    _enforce_rate_limit(request)
    t0 = time.perf_counter()
    market = TICKER_TO_MARKET[ticker]
    snap_lam = _snap_lambda(lam)

    cache_key = f"benchmarks:{market}:{snap_lam:.2f}"
    cached, cache_status = state.cache.get_json(cache_key)
    if cached is not None:
        cached.setdefault("lam", snap_lam)
        cached["cache_status"] = "HIT"
        cached["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return BenchmarksResponse(**cached)

    bench_path = REPORTS_DIR / "benchmark_summary.csv"
    abl_path = REPORTS_DIR / "lambda_ablation.csv"
    if not (bench_path.exists() and abl_path.exists()):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Benchmark artifacts missing. Run python -m src.experiments.",
        )

    oos_df, snap_lam = _load_oos_df(market, snap_lam)
    bench_df = pd.read_csv(bench_path).replace({np.nan: None})
    abl_df = pd.read_csv(abl_path).replace({np.nan: None})

    m_bench = bench_df[bench_df["Market"] == market]
    full_oos = m_bench[m_bench["Regime"] == "FULL_OOS"].to_dict(orient="records")
    m_abl = abl_df[abl_df["Market"] == market]
    if abs(snap_lam - float(DEFAULT_AVP_LAMBDA)) > 1e-6 and not m_abl.empty:
        lam_rows = m_abl[np.isclose(m_abl["Lambda"].astype(float), float(snap_lam), atol=1e-6)]
        mode_to_strategy = {
            "Overlay": "XGBoost (VN-LinEx) [Overlay]",
            "VNL_Calibrated": "XGBoost (VN-LinEx) [Cal]",
            "AVP_Overlay": "XGBoost (AVP) [Overlay]",
        }
        metric_keys = (
            "CAGR",
            "Ann_Vol",
            "Sharpe",
            "Sortino",
            "Calmar",
            "MDD",
            "Exposure",
            "Downside_Hit",
            "Annual_Turnover",
            "RMSE",
            "Trades",
        )
        for mode_name, strat_name in mode_to_strategy.items():
            matched = lam_rows[lam_rows["Mode"] == mode_name]
            if matched.empty:
                continue
            src_row = matched.iloc[0]
            for row in full_oos:
                if row.get("Strategy") == strat_name:
                    for key in metric_keys:
                        if key in src_row and key in row:
                            row[key] = src_row[key]
    crisis = m_bench[m_bench["Regime"] != "FULL_OOS"].to_dict(orient="records")
    for row in crisis:
        cagr_val = row.get("CAGR")
        days_val = row.get("Days")
        if isinstance(cagr_val, (int, float)) and isinstance(days_val, (int, float)) and days_val > 0 and (1.0 + float(cagr_val)) > 0:
            row["Total_Return"] = round(float((1.0 + float(cagr_val)) ** (float(days_val) / 252.0) - 1.0), 6)
        else:
            row["Total_Return"] = None
    abl = abl_df[abl_df["Market"] == market].to_dict(orient="records")
    var_path = REPORTS_DIR / "var_backtest_summary.csv"
    if var_path.exists():
        var_df = pd.read_csv(var_path).replace({np.nan: None})
        var_bt = var_df[var_df["Market"] == market].to_dict(orient="records")
    else:
        var_bt = []

    actual = oos_df["Actual"].to_numpy(dtype=np.float64)
    dates = [str(d.date()) for d in oos_df.index]
    series_map = {
        "Buy & Hold": "pos_BuyHold",
        "Buy & Hold [Vol-Target]": "pos_BH_voltarget",
        "SMA-200 Filter": "pos_SMA200",
        "XGBoost (MSE) [Vol-Overlay]": "pos_XGB_MSE_overlay",
        "XGBoost (MSE) [Cal]": "pos_XGB_MSE_cal",
        "XGBoost (AVP) [Overlay]": "pos_XGB_AVP_overlay",
        "XGBoost (VN-LinEx) [Overlay]": "pos_XGB_VNL_overlay",
    }
    equity_curves: dict[str, list[float]] = {}
    drawdown_curves: dict[str, list[float]] = {}
    for label, col in series_map.items():
        if col in oos_df.columns:
            net = apply_transaction_costs(actual, oos_df[col].to_numpy(dtype=np.float64))
            eq = np.exp(np.cumsum(net))
            peak = np.maximum.accumulate(eq)
            dd = (eq - peak) / peak
            equity_curves[label] = [round(float(x), 5) for x in eq]
            drawdown_curves[label] = [round(float(x * 100.0), 3) for x in dd]

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    payload = {
        "ticker": ticker,
        "market": market,
        "lam": snap_lam,
        "full_oos": full_oos,
        "crisis_regimes": crisis,
        "lambda_ablation": abl,
        "var_backtest": var_bt,
        "equity_series": {
            "dates": dates,
            "equity": equity_curves,
            "drawdown_pct": drawdown_curves,
        },
        "cache_status": cache_status,
        "latency_ms": latency_ms,
    }
    state.cache.set_json(cache_key, payload)
    return BenchmarksResponse(**payload)


@app.get("/metrics/risk-baselines", response_model=RiskBaselinesResponse)
def get_risk_baselines(
    request: Request,
    ticker: AllowedTicker = Query(..., description="Allowlisted market ticker"),
) -> RiskBaselinesResponse:
    _enforce_rate_limit(request)
    t0 = time.perf_counter()
    market = TICKER_TO_MARKET[ticker]

    cache_key = f"risk_baselines:{market}"
    cached, cache_status = state.cache.get_json(cache_key)
    if cached is not None:
        cached["cache_status"] = "HIT"
        cached["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return RiskBaselinesResponse(**cached)

    var_path = REPORTS_DIR / "var_backtest_summary.csv"
    if not var_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="VaR backtest summary missing. Run python -m src.experiments.",
        )

    var_df = pd.read_csv(var_path).replace({np.nan: None})
    rows = var_df[var_df["Market"] == market].to_dict(orient="records")
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    payload = {
        "ticker": ticker,
        "market": market,
        "rows": rows,
        "cache_status": cache_status,
        "latency_ms": latency_ms,
    }
    state.cache.set_json(cache_key, payload)
    return RiskBaselinesResponse(**payload)


@app.get("/model-feedback", response_model=ModelFeedbackResponse)
def get_model_feedback(
    request: Request,
    ticker: AllowedTicker = Query(..., description="Allowlisted market ticker"),
    lam: float = Query(default=DEFAULT_AVP_LAMBDA, ge=0.0, le=5.0),
) -> ModelFeedbackResponse:
    _enforce_rate_limit(request)
    t0 = time.perf_counter()
    market = TICKER_TO_MARKET[ticker]
    cfg = MARKETS[market]
    snap_lam = _snap_lambda(lam)

    cache_key = f"feedback:{market}:{snap_lam:.2f}"
    cached, cache_status = state.cache.get_json(cache_key)
    if cached is not None:
        cached["cache_status"] = "HIT"
        cached["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return ModelFeedbackResponse(**cached)

    if market not in state.datasets or state.datasets[market].empty:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Processed dataset unavailable for {market}.",
        )
    oos_df, snap_lam = _load_oos_df(market, snap_lam)
    bundle = _nearest_model(market, snap_lam)
    fb = summarize_latest_feedback(oos_df, bundle, state.datasets[market])
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    payload = {
        "ticker": ticker,
        "market": market,
        "display_name": cfg.display_name,
        "lam": snap_lam,
        **fb,
        "cache_status": cache_status,
        "latency_ms": latency_ms,
    }
    state.cache.set_json(cache_key, payload)
    return ModelFeedbackResponse(**payload)


@app.get("/news-risk", response_model=NewsRiskResponse)
def get_news_risk(
    request: Request,
    ticker: AllowedTicker = Query(..., description="Allowlisted market ticker"),
) -> NewsRiskResponse:
    _enforce_rate_limit(request)
    t0 = time.perf_counter()
    market = TICKER_TO_MARKET[ticker]
    cfg = MARKETS[market]
    news_data, cache_status = _get_cached_news_risk(market)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    payload = {
        "ticker": ticker,
        "market": market,
        "display_name": cfg.display_name,
        **news_data,
        "cache_status": cache_status,
        "latency_ms": latency_ms,
    }
    return NewsRiskResponse(**payload)


@app.post("/portfolio/mix", response_model=PortfolioMixResponse)
def post_portfolio_mix(
    request: Request,
    body: PortfolioMixRequest,
) -> PortfolioMixResponse:
    _enforce_rate_limit(request)
    t0 = time.perf_counter()
    snap_lam = _snap_lambda(body.lam)
    norm_w = normalize_portfolio_weights({str(k): float(v) for k, v in body.weights.items()})
    weight_sig = ",".join(f"{t}:{norm_w[t]:.6f}" for t in PORTFOLIO_TICKERS)
    cache_key = f"portfolio_mix:{weight_sig}:{body.capital:.2f}:{snap_lam:.2f}:{body.preset}"

    cached, cache_status = state.cache.get_json(cache_key)
    if cached is not None:
        cached["cache_status"] = "HIT"
        cached["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return PortfolioMixResponse(**cached)

    try:
        computed = simulate_blended_portfolio(
            weights=norm_w,
            capital=float(body.capital),
            lam=snap_lam,
            preset=body.preset,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    payload = {
        **computed,
        "cache_status": cache_status,
        "latency_ms": latency_ms,
    }
    state.cache.set_json(cache_key, payload)
    return PortfolioMixResponse(**payload)


@app.get("/portfolio/correlation", response_model=PortfolioCorrelationResponse)
def get_portfolio_correlation(
    request: Request,
) -> PortfolioCorrelationResponse:
    _enforce_rate_limit(request)
    t0 = time.perf_counter()
    cache_key = "portfolio_corr:all"

    cached, cache_status = state.cache.get_json(cache_key)
    if cached is not None:
        cached["cache_status"] = "HIT"
        cached["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return PortfolioCorrelationResponse(**cached)

    try:
        computed = compute_cross_asset_correlations(datasets=state.datasets)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    payload = {
        **computed,
        "cache_status": cache_status,
        "latency_ms": latency_ms,
    }
    state.cache.set_json(cache_key, payload)
    return PortfolioCorrelationResponse(**payload)


@app.post("/pipeline/retrain", response_model=RetrainResponse)
async def retrain_pipeline(
    ticker: AllowedTicker | None = Query(default=None, description="Optional single market ticker"),
    lam: float = Query(default=DEFAULT_AVP_LAMBDA, ge=0.0, le=5.0),
    _: str = Depends(require_admin_key),
    db: Session = Depends(get_db),
) -> RetrainResponse:
    if compute_semaphore.locked():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Pipeline retrain concurrency limit reached. Retry shortly.",
        )
    t0 = time.perf_counter()
    snap_lam = _snap_lambda(lam)
    target_markets = [TICKER_TO_MARKET[ticker]] if ticker is not None else list(MARKETS)

    results: list[RetrainMarketResult] = []
    async with compute_semaphore:
        for market_name in target_markets:
            cfg = MARKETS[market_name]
            raw_df = download_market_data(cfg, allow_cache_fallback=True, retries=1)
            proc_df = compute_features(raw_df)
            save_processed_dataset(proc_df, market_name)
            state.datasets[market_name] = proc_df

            model_path = train_and_save_production_model(proc_df, market_name, lam=snap_lam)
            bundle = joblib.load(model_path)
            model_key = (market_name, float(snap_lam))
            state.available_model_paths[model_key] = model_path
            _cache_model_bundle(model_key, bundle)

            oos_df, _ = _load_oos_df(market_name, snap_lam)
            fb = summarize_latest_feedback(oos_df, bundle, proc_df)

            mlflow_run_id: str | None = None
            try:
                mlflow_run_id = log_experiment_run(
                    run_name=f"{market_name}_retrain_lam{snap_lam:.2f}",
                    params={
                        "market": market_name,
                        "lambda": snap_lam,
                        "train_end_date": fb["last_trained_date"],
                        "train_rows": fb["train_rows"],
                    },
                    metrics={
                        "trailing_30d_hit_rate": float(fb["trailing_30d_hit_rate"]),
                        "rolling_mae_30d": float(fb["rolling_mae_30d"]),
                        "adaptive_confidence_multiplier": float(
                            fb["adaptive_confidence_multiplier"]
                        ),
                    },
                    artifact_paths=[model_path],
                )
            except Exception:
                logger.warning("MLflow logging skipped during retrain for %s", market_name)

            try:
                raw_vol = float(proc_df["Volatility_14d"].iloc[-1])
                eff_vol = raw_vol if math.isfinite(raw_vol) else 0.15
                db.add(
                    PredictionLog(
                        ticker=cfg.ticker,
                        market=market_name,
                        lam=float(snap_lam),
                        predicted_return=float(fb["rolling_mae_30d"]),
                        signal=(
                            f"RETRAIN_FEEDBACK(hit30={fb['trailing_30d_hit_rate']:.3f},"
                            f"mae30={fb['rolling_mae_30d']:.5f},"
                            f"conf={fb['adaptive_confidence_multiplier']:.2f})"
                        ),
                        volatility_14d=eff_vol,
                        drift_status=fb["drift_status"],
                        cache_status="MISS",
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )
                )
                db.commit()
            except Exception:
                logger.exception("Failed to persist retrain feedback record for %s", market_name)
                db.rollback()

            results.append(
                RetrainMarketResult(
                    market=market_name,
                    ticker=cfg.ticker,  # type: ignore[arg-type]
                    lam=float(snap_lam),
                    train_rows=int(bundle.get("train_rows", 0)),
                    train_end_date=str(bundle.get("train_end_date", "unknown")),
                    best_iteration=int(bundle.get("best_iteration", 0)),
                    trailing_30d_hit_rate=float(fb["trailing_30d_hit_rate"]),
                    rolling_mae_30d=float(fb["rolling_mae_30d"]),
                    adaptive_confidence_multiplier=float(fb["adaptive_confidence_multiplier"]),
                    mlflow_run_id=mlflow_run_id,
                )
            )

        inv = sum(
            state.cache.invalidate_prefix(p)
            for p in (
                "predict:",
                "benchmarks:",
                "simulate:",
                "scenarios:",
                "feedback:",
                "risk_baselines:",
                "portfolio_mix:",
                "portfolio_corr:",
            )
        )
        return RetrainResponse(
            status="retrained",
            retrained_markets=results,
            cache_keys_invalidated=inv,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )


@app.post("/pipeline/refresh", response_model=RefreshResponse)
async def refresh_pipeline(
    _: str = Depends(require_admin_key),
) -> RefreshResponse:
    if compute_semaphore.locked():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Pipeline refresh concurrency limit reached. Retry shortly.",
        )
    async with compute_semaphore:
        refreshed: list[str] = []
        drift_summary: dict[str, DriftInfo] = {}
        try:
            for market_name, cfg in MARKETS.items():
                raw_df = download_market_data(cfg, allow_cache_fallback=False, retries=1)
                proc_df = compute_features(raw_df)
                save_processed_dataset(proc_df, market_name)
                state.datasets[market_name] = proc_df
                refreshed.append(market_name)

                bundle = _nearest_model(market_name, DEFAULT_AVP_LAMBDA)
                drift_raw = detect_return_drift(
                    bundle["reference_returns"],
                    proc_df["Log_Return_1d"].to_numpy(dtype=np.float64),
                )
                drift_summary[market_name] = DriftInfo(**drift_raw)
        except (ConnectionError, RuntimeError, OSError) as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Upstream market data unavailable (offline): {exc}. Cached local artifacts remain active.",
            ) from exc

        inv_p = state.cache.invalidate_prefix("predict:")
        inv_b = state.cache.invalidate_prefix("benchmarks:")
        inv_s = state.cache.invalidate_prefix("simulate:")
        inv_sc = state.cache.invalidate_prefix("scenarios:")
        inv_rb = state.cache.invalidate_prefix("risk_baselines:")
        inv_pm = state.cache.invalidate_prefix("portfolio_mix:")
        inv_pc = state.cache.invalidate_prefix("portfolio_corr:")
        return RefreshResponse(
            status="refreshed",
            refreshed_markets=refreshed,
            drift_summary=drift_summary,
            cache_keys_invalidated=inv_p + inv_b + inv_s + inv_sc + inv_rb + inv_pm + inv_pc,
        )


@app.post("/api/v1/jobs/cleanup-expired", response_model=CleanupResponse)
def cleanup_expired_jobs(
    _: str = Depends(require_admin_key),
) -> CleanupResponse:
    cache_removed = state.cache.purge_expired()
    files_removed = 0
    if EXPORTS_DIR.exists():
        cutoff = time.time() - CACHE_TTL_SECONDS
        for f in EXPORTS_DIR.iterdir():
            if f.is_file() and f.stat().st_mtime < cutoff:
                f.unlink()
                files_removed += 1
    return CleanupResponse(
        status="cleaned",
        expired_cache_entries_removed=cache_removed,
        expired_export_files_removed=files_removed,
    )
