// API Type Definitions — mirrors quant-risk/src/api/schemas.py and CSV schemas

export interface MarketMeta {
  ticker: string;
  market: string;
  display_name: string;
  region: string;
  currency: string;
  currency_symbol: string;
  default_capital: number;
}

export interface MarketsResponse {
  markets: MarketMeta[];
}

export interface ShapDriver {
  feature: string;
  human_label: string;
  shap_value: number;
  feature_value: number;
}

export interface DriftInfo {
  status: "normal" | "watch" | "retrain_recommended" | string;
  ks_stat: number;
  ks_p_value: number;
  wasserstein_distance: number;
  normalized_drift_score: number;
  window_days: number;
}

export interface PredictResponse {
  ticker: string;
  market: string;
  display_name: string;
  currency_symbol: string;
  as_of_date: string;
  lam: number;
  predicted_return: number;
  calibrated_threshold: number;
  recommended_allocation_pct: number;
  signal: string;
  signal_short: string; // "Full Allocation" | "Scaled Exposure" | "Defensive" | "Cash"
  danger_score: number; // 0-100
  quant_danger_score?: number;
  news_risk_adjustment?: number;
  combined_danger_score?: number;
  danger_label: "Calm" | "Caution" | "High Danger" | string;
  volatility_regime: string;
  volatility_14d: number | null;
  vix_close: number | null;
  uncertainty_guardrail: string | null;
  drift: DriftInfo;
  top_shap_drivers: ShapDriver[];
  plain_english_brief: string;
  cache_status: "HIT" | "MISS" | string;
  latency_ms: number;
  disclaimer: string;
}

export interface StrategySimResult {
  strategy: string;
  final_value: number;
  total_profit: number;
  total_return_pct: number;
  worst_crash_loss: number;
  mdd_pct: number;
}

export interface SimulateResponse {
  ticker: string;
  market: string;
  display_name: string;
  currency_symbol: string;
  capital: number;
  preset: SimPreset;
  lam: number;
  days: number;
  start_date: string;
  end_date: string;
  crash_money_saved: number;
  strategies: StrategySimResult[];
  dates: string[];
  series: Record<string, number[]>;
  cache_status: "HIT" | "MISS" | string;
  latency_ms: number;
}

export interface BenchmarkRow {
  Market: string;
  Regime: string;
  Strategy: string;
  Days: number;
  CAGR: number;
  Ann_Vol: number;
  Sharpe: number;
  Sortino: number;
  Calmar: number;
  MDD: number;
  Exposure: number;
  Downside_Hit: number;
  Annual_Turnover: number;
  RMSE: number | null;
  Trades: number;
  DM_Stat_vs_BH: number | null;
  DM_PVal_vs_BH: number | null;
  DM_Stat_vs_MSE: number | null;
  DM_PVal_vs_MSE: number | null;
  Total_Return?: number | null;
}

export interface LambdaAblationRow {
  Market: string;
  Lambda: number;
  Mode: string;
  CAGR: number;
  Ann_Vol: number;
  Sharpe: number;
  Sortino: number;
  Calmar: number;
  MDD: number;
  Exposure: number;
  Downside_Hit: number;
  Annual_Turnover: number;
  RMSE: number | null;
  Trades: number;
}

export interface VarBacktestRow {
  Market: string;
  Model: string;
  N_Obs: number;
  Breaches: number;
  Expected_Rate_Pct: number;
  Observed_Rate_Pct: number;
  Avg_VaR_95_Pct: number;
  Realized_CVaR_95_Pct: number;
  Kupiec_LR: number;
  Kupiec_PVal: number;
  Kupiec_Pass: boolean;
  Christoffersen_LR_Ind: number;
  Christoffersen_LR_CC: number;
  Christoffersen_PVal: number;
  Christoffersen_Pass: boolean;
}

export interface BenchmarksResponse {
  ticker: string;
  market: string;
  lam: number;
  full_oos: BenchmarkRow[];
  crisis_regimes: BenchmarkRow[];
  lambda_ablation: LambdaAblationRow[];
  var_backtest?: VarBacktestRow[];
  equity_series: {
    dates: string[];
    equity: Record<string, number[]>;
    drawdown_pct: Record<string, number[]>;
  };
  cache_status: "HIT" | "MISS" | string;
  latency_ms: number;
}

export interface RiskBaselinesResponse {
  ticker: string;
  market: string;
  rows: VarBacktestRow[];
  cache_status: "HIT" | "MISS" | string;
  latency_ms: number;
}

export interface StrategyTailScenario {
  strategy: string;
  best_1y_pct: number;
  best_1y_profit: number;
  best_1y_start: string;
  best_1y_end: string;
  worst_1y_pct: number;
  worst_1y_loss: number;
  worst_1y_start: string;
  worst_1y_end: string;
  worst_month_pct: number;
  worst_day_pct: number;
  cvar_95_pct: number;
  cvar_95_amount: number;
  max_underwater_days: number;
}

export interface RegimeStrategyOutcome {
  strategy: string;
  total_return_pct: number;
  profit_loss: number;
  mdd_pct: number;
  worst_crash_loss: number;
}

export interface NamedRegimeScenario {
  key: string;
  label: string;
  start_date: string;
  end_date: string;
  days: number;
  strategies: RegimeStrategyOutcome[];
}

export interface ScenariosResponse {
  ticker: string;
  market: string;
  display_name: string;
  currency_symbol: string;
  capital: number;
  lam: number;
  tail_metrics: StrategyTailScenario[];
  named_regimes: NamedRegimeScenario[];
  cache_status: "HIT" | "MISS" | string;
  latency_ms: number;
}

export interface HealthResponse {
  status: string;
  db_backend: string;
  cache_backend: string;
  loaded_models: string[];
  uptime_seconds: number;
}

export interface ModelFeedbackResponse {
  ticker: string;
  market: string;
  display_name: string;
  lam: number;
  trailing_30d_hit_rate: number;
  rolling_mae_30d: number;
  baseline_mae_252d: number;
  adaptive_confidence_multiplier: number;
  error_ratio: number;
  last_trained_date: string;
  train_rows: number;
  drift_status: "normal" | "watch" | "retrain_recommended" | string;
  drift: DriftInfo;
  window_days: number;
  cache_status: "HIT" | "MISS" | string;
  latency_ms: number;
}

export interface NewsHeadlineItem {
  title: string;
  source: string;
  published_at: string;
  url: string;
  bucket: "direct" | "indirect";
  sentiment: "Positive" | "Neutral" | "Risk Alert" | string;
  polarity_score: number;
  spillover_note: string;
}

export interface NewsRiskResponse {
  ticker: string;
  market: string;
  display_name: string;
  news_risk_adjustment: number;
  risk_alert_count: number;
  positive_count: number;
  neutral_count: number;
  source_status: "live" | "partial" | "offline_fallback" | string;
  fetched_at_utc: string;
  direct_headlines: NewsHeadlineItem[];
  indirect_headlines: NewsHeadlineItem[];
  cache_status: "HIT" | "MISS" | string;
  latency_ms: number;
}

export interface BlendedStrategyMetrics {
  strategy: string;
  final_value: number;
  net_profit: number;
  total_return_pct: number;
  cagr_pct: number;
  ann_vol_pct: number;
  sharpe: number;
  sortino: number;
  mdd_pct: number;
  cvar_95_pct: number;
  worst_crash_loss: number;
  weighted_avg_mdd_pct: number;
  diversification_benefit_mdd: number;
}

export interface PortfolioMixRequest {
  weights: Record<string, number>;
  capital: number;
  lam: LamValue;
  preset: SimPreset;
}

export interface PortfolioMixResponse {
  normalized_weights: Record<string, number>;
  capital: number;
  lam: number;
  preset: SimPreset;
  days: number;
  start_date: string;
  end_date: string;
  crash_loss_saved: number;
  buy_hold: BlendedStrategyMetrics;
  vn_linex: BlendedStrategyMetrics;
  dates: string[];
  series: Record<string, number[]>;
  drawdown_series: Record<string, number[]>;
  cache_status: "HIT" | "MISS" | string;
  latency_ms: number;
}

export interface CorrelationMatrixBlock {
  days: number;
  tickers: string[];
  labels: string[];
  matrix: number[][];
}

export interface PortfolioCorrelationResponse {
  start_date: string;
  end_date: string;
  full_period: CorrelationMatrixBlock;
  crisis_regime: CorrelationMatrixBlock;
  takeaway: string;
  cache_status: "HIT" | "MISS" | string;
  latency_ms: number;
}

// UI State
export type TabId =
  | "overview"
  | "simulator"
  | "portfolio"
  | "comparison"
  | "explainability"
  | "guide";

export type LamValue = 0.0 | 0.25 | 0.5 | 1.0 | 2.5;

export type SimPreset = "full" | "covid_2020" | "rate_hikes_2022" | "bull_2023_2024";
