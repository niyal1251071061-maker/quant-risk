"""Pydantic v2 request/response schemas with strict ticker and parameter validation."""
from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from src.config import DEFAULT_AVP_LAMBDA

AllowedTicker = Literal["^NSEI", "^NSEBANK", "^GSPC", "QQQ", "GLD"]
SimPreset = Literal["full", "covid_2020", "rate_hikes_2022", "bull_2023_2024"]


class MarketMeta(BaseModel):
    ticker: AllowedTicker
    market: str
    display_name: str
    region: str
    currency: str
    currency_symbol: str
    default_capital: float


class MarketsResponse(BaseModel):
    markets: list[MarketMeta]


class ShapDriver(BaseModel):
    feature: str
    human_label: str
    shap_value: float
    feature_value: float


class DriftInfo(BaseModel):
    status: Literal["normal", "watch", "retrain_recommended"]
    ks_stat: float
    ks_p_value: float
    wasserstein_distance: float
    normalized_drift_score: float
    window_days: int


class PredictResponse(BaseModel):
    ticker: AllowedTicker
    market: str
    display_name: str
    currency_symbol: str
    as_of_date: str
    lam: float = Field(..., ge=0.0, le=5.0)
    predicted_return: float
    calibrated_threshold: float
    recommended_allocation_pct: float = Field(..., ge=0.0, le=100.0)
    signal: str
    signal_short: str
    danger_score: int = Field(..., ge=0, le=100)
    quant_danger_score: int = Field(..., ge=0, le=100)
    news_risk_adjustment: int = Field(default=0, ge=-10, le=15)
    combined_danger_score: int = Field(..., ge=0, le=100)
    danger_label: Literal["Calm", "Caution", "High Danger"]
    volatility_regime: str
    volatility_14d: float | None = None
    vix_close: float | None = None
    uncertainty_guardrail: str | None = None
    drift: DriftInfo
    top_shap_drivers: list[ShapDriver]
    plain_english_brief: str
    cache_status: Literal["HIT", "MISS"]
    latency_ms: float
    disclaimer: str


class StrategySimResult(BaseModel):
    strategy: str
    final_value: float
    total_profit: float
    total_return_pct: float
    worst_crash_loss: float
    mdd_pct: float


class SimulateResponse(BaseModel):
    ticker: AllowedTicker
    market: str
    display_name: str
    currency_symbol: str
    capital: float
    preset: SimPreset
    lam: float
    days: int
    start_date: str
    end_date: str
    crash_money_saved: float
    strategies: list[StrategySimResult]
    dates: list[str]
    series: dict[str, list[float]]
    cache_status: Literal["HIT", "MISS"]
    latency_ms: float


class BenchmarksResponse(BaseModel):
    ticker: AllowedTicker
    market: str
    lam: float
    full_oos: list[dict[str, Any]]
    crisis_regimes: list[dict[str, Any]]
    lambda_ablation: list[dict[str, Any]]
    var_backtest: list[dict[str, Any]] = Field(default_factory=list)
    equity_series: dict[str, Any]
    cache_status: Literal["HIT", "MISS"]
    latency_ms: float


class RiskBaselinesResponse(BaseModel):
    ticker: AllowedTicker
    market: str
    rows: list[dict[str, Any]]
    cache_status: Literal["HIT", "MISS"]
    latency_ms: float


class StrategyTailScenario(BaseModel):
    strategy: str
    best_1y_pct: float
    best_1y_profit: float
    best_1y_start: str
    best_1y_end: str
    worst_1y_pct: float
    worst_1y_loss: float
    worst_1y_start: str
    worst_1y_end: str
    worst_month_pct: float
    worst_day_pct: float
    cvar_95_pct: float
    cvar_95_amount: float
    max_underwater_days: int


class RegimeStrategyOutcome(BaseModel):
    strategy: str
    total_return_pct: float
    profit_loss: float
    mdd_pct: float
    worst_crash_loss: float


class NamedRegimeScenario(BaseModel):
    key: str
    label: str
    start_date: str
    end_date: str
    days: int
    strategies: list[RegimeStrategyOutcome]


class ScenariosResponse(BaseModel):
    ticker: AllowedTicker
    market: str
    display_name: str
    currency_symbol: str
    capital: float
    lam: float
    tail_metrics: list[StrategyTailScenario]
    named_regimes: list[NamedRegimeScenario]
    cache_status: Literal["HIT", "MISS"]
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    db_backend: str
    cache_backend: str
    loaded_models: list[str]
    uptime_seconds: float


class RefreshResponse(BaseModel):
    status: str
    refreshed_markets: list[str]
    drift_summary: dict[str, DriftInfo]
    cache_keys_invalidated: int


class CleanupResponse(BaseModel):
    status: str
    expired_cache_entries_removed: int
    expired_export_files_removed: int


class ModelFeedbackResponse(BaseModel):
    ticker: AllowedTicker
    market: str
    display_name: str
    lam: float = Field(..., ge=0.0, le=5.0)
    trailing_30d_hit_rate: float = Field(..., ge=0.0, le=1.0)
    rolling_mae_30d: float = Field(..., ge=0.0)
    baseline_mae_252d: float = Field(..., ge=0.0)
    adaptive_confidence_multiplier: float = Field(..., ge=0.5, le=1.0)
    error_ratio: float = Field(..., ge=0.0)
    last_trained_date: str
    train_rows: int
    drift_status: Literal["normal", "watch", "retrain_recommended"]
    drift: DriftInfo
    window_days: int
    cache_status: Literal["HIT", "MISS"]
    latency_ms: float


class RetrainMarketResult(BaseModel):
    market: str
    ticker: AllowedTicker
    lam: float
    train_rows: int
    train_end_date: str
    best_iteration: int
    trailing_30d_hit_rate: float
    rolling_mae_30d: float
    adaptive_confidence_multiplier: float
    mlflow_run_id: str | None = None


class RetrainResponse(BaseModel):
    status: str
    retrained_markets: list[RetrainMarketResult]
    cache_keys_invalidated: int
    latency_ms: float


class NewsHeadlineItem(BaseModel):
    title: str
    source: str
    published_at: str
    url: str
    bucket: Literal["direct", "indirect"]
    sentiment: Literal["Positive", "Neutral", "Risk Alert"]
    polarity_score: float
    spillover_note: str


class NewsRiskResponse(BaseModel):
    ticker: AllowedTicker
    market: str
    display_name: str
    news_risk_adjustment: int = Field(..., ge=-10, le=15)
    risk_alert_count: int
    positive_count: int
    neutral_count: int
    source_status: Literal["live", "partial", "offline_fallback"]
    fetched_at_utc: str
    direct_headlines: list[NewsHeadlineItem]
    indirect_headlines: list[NewsHeadlineItem]
    cache_status: Literal["HIT", "MISS"]
    latency_ms: float


class PortfolioMixRequest(BaseModel):
    weights: dict[AllowedTicker, float]
    capital: float = Field(default=100_000.0, ge=100.0, le=100_000_000.0)
    lam: float = Field(default=DEFAULT_AVP_LAMBDA, ge=0.0, le=5.0)
    preset: SimPreset = "full"

    @field_validator("weights")
    @classmethod
    def validate_weights(cls, value: dict[AllowedTicker, float]) -> dict[AllowedTicker, float]:
        if not value:
            raise ValueError("weights must contain at least one asset allocation.")
        total = 0.0
        for ticker, weight in value.items():
            w = float(weight)
            if not math.isfinite(w) or w < 0.0:
                raise ValueError(f"Weight for {ticker} must be finite and non-negative.")
            total += w
        if total <= 0.0:
            raise ValueError("Sum of portfolio weights must be greater than zero.")
        return value


class BlendedStrategyMetrics(BaseModel):
    strategy: str
    final_value: float
    net_profit: float
    total_return_pct: float
    cagr_pct: float
    ann_vol_pct: float
    sharpe: float
    sortino: float
    mdd_pct: float
    cvar_95_pct: float
    worst_crash_loss: float
    weighted_avg_mdd_pct: float
    diversification_benefit_mdd: float


class PortfolioMixResponse(BaseModel):
    normalized_weights: dict[str, float]
    capital: float
    lam: float
    preset: SimPreset
    days: int
    start_date: str
    end_date: str
    crash_loss_saved: float
    buy_hold: BlendedStrategyMetrics
    vn_linex: BlendedStrategyMetrics
    dates: list[str]
    series: dict[str, list[float]]
    drawdown_series: dict[str, list[float]]
    cache_status: Literal["HIT", "MISS"]
    latency_ms: float


class CorrelationMatrixBlock(BaseModel):
    days: int
    tickers: list[str]
    labels: list[str]
    matrix: list[list[float]]


class PortfolioCorrelationResponse(BaseModel):
    start_date: str
    end_date: str
    full_period: CorrelationMatrixBlock
    crisis_regime: CorrelationMatrixBlock
    takeaway: str
    cache_status: Literal["HIT", "MISS"]
    latency_ms: float
