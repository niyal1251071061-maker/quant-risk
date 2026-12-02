"""Configuration constants and environment settings for QuantRisk."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class MarketConfig:
    """Configuration for a market index/ETF and its aligned implied volatility index."""

    name: str
    ticker: str
    display_name: str
    region: str
    currency: str
    currency_symbol: str
    default_capital: float
    vix_ticker: str
    fallback_vix_ticker: str | None = None
    start_date: str = "2014-01-01"


PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
EXPORTS_DIR: Path = REPORTS_DIR / "exports"

MARKETS: dict[str, MarketConfig] = {
    "NIFTY50": MarketConfig(
        name="NIFTY50",
        ticker="^NSEI",
        display_name="NIFTY 50 (India)",
        region="India",
        currency="INR",
        currency_symbol="₹",
        default_capital=100_000.0,
        vix_ticker="^INDIAVIX",
        start_date="2014-01-01",
    ),
    "BANKNIFTY": MarketConfig(
        name="BANKNIFTY",
        ticker="^NSEBANK",
        display_name="Bank Nifty (India)",
        region="India",
        currency="INR",
        currency_symbol="₹",
        default_capital=100_000.0,
        vix_ticker="^INDIAVIX",
        start_date="2014-01-01",
    ),
    "SP500": MarketConfig(
        name="SP500",
        ticker="^GSPC",
        display_name="S&P 500 (US)",
        region="US",
        currency="USD",
        currency_symbol="$",
        default_capital=10_000.0,
        vix_ticker="^VIX",
        start_date="2014-01-01",
    ),
    "QQQ": MarketConfig(
        name="QQQ",
        ticker="QQQ",
        display_name="NASDAQ-100 Tech (US)",
        region="US",
        currency="USD",
        currency_symbol="$",
        default_capital=10_000.0,
        vix_ticker="^VIX",
        start_date="2014-01-01",
    ),
    "GLD": MarketConfig(
        name="GLD",
        ticker="GLD",
        display_name="Gold ETF (Safe Haven)",
        region="Global / Safe Haven",
        currency="USD",
        currency_symbol="$",
        default_capital=10_000.0,
        vix_ticker="^GVZ",
        fallback_vix_ticker="^VIX",
        start_date="2014-01-01",
    ),
}

TICKER_TO_MARKET: dict[str, str] = {cfg.ticker: cfg.name for cfg in MARKETS.values()}

FEATURE_COLUMNS: list[str] = [
    "Log_Return_1d",
    "Log_Return_5d",
    "Log_Return_10d",
    "Volatility_14d",
    "RSI_14",
    "ATR_Ratio_14",
    "MACD",
    "MACD_Signal",
    "BB_Width_20",
    "Drawdown_20d",
    "Drawdown_200d",
    "Realized_Skew_20d",
    "Volume_ZScore_20d",
    "VIX_Close",
    "VIX_Change_5d",
]

FEATURE_HUMAN_LABELS: dict[str, str] = {
    "Log_Return_1d": "Yesterday's Price Move",
    "Log_Return_5d": "5-Day Price Trend",
    "Log_Return_10d": "10-Day Price Trend",
    "Volatility_14d": "14-Day Market Turbulence",
    "RSI_14": "14-Day Momentum (RSI)",
    "ATR_Ratio_14": "Daily Price Range Ratio",
    "MACD": "Trend Momentum (MACD)",
    "MACD_Signal": "MACD Signal Line",
    "BB_Width_20": "Price Swing Width",
    "Drawdown_20d": "Drop From Monthly High",
    "Drawdown_200d": "Drop From Yearly High",
    "Realized_Skew_20d": "20-Day Crash Skewness",
    "Volume_ZScore_20d": "Trading Volume Surge",
    "VIX_Close": "Market Fear Index (VIX)",
    "VIX_Change_5d": "5-Day Fear Index Spike",
}

MIN_TRAIN_DAYS: int = 1260
TEST_WINDOW_DAYS: int = 252
PURGE_GAP_DAYS: int = 1
INNER_VAL_DAYS: int = 126
TRADING_DAYS_PER_YEAR: int = 252

TRANSACTION_COST_RATE: float = 0.001  # 10 bps (0.10%) per unit turnover
DEFAULT_AVP_LAMBDA: float = 0.5
LAMBDA_GRID: list[float] = [0.0, 0.25, 0.5, 1.0, 2.5]
RANDOM_SEED: int = 42
HIGH_VOL_THRESHOLD: float = 0.25  # 25% annualized volatility triggers high-uncertainty guardrail

CRISIS_REGIMES: dict[str, tuple[str, str]] = {
    "COVID_2020": ("2020-02-01", "2020-05-31"),
    "RATE_HIKES_2022": ("2022-01-01", "2022-10-31"),
}

SCENARIO_WINDOWS: dict[str, tuple[str, str, str]] = {
    "covid_2020": ("2020 COVID Flash Crash", "2020-02-01", "2020-05-31"),
    "rate_hikes_2022": ("2022 Rate-Hike Drawdown", "2022-01-01", "2022-10-31"),
    "bull_2023_2024": ("2023–2024 Momentum Rally", "2023-01-01", "2024-12-31"),
}

# Environment / Runtime settings
DATABASE_URL: str = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{(DATA_DIR / 'quant_risk.db').as_posix()}",
)
REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
ADMIN_API_KEY: str = (
    os.getenv("ADMIN_API_KEY") or os.getenv("API_KEY") or "dev-admin-key-change-me"
)
ALLOWED_ORIGINS: list[str] = [
    o.strip().rstrip("/")
    for o in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:8501,http://127.0.0.1:8501,http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if o.strip() and o.strip() != "*"
]
ALLOWED_ORIGIN_REGEX: str | None = os.getenv("ALLOWED_ORIGIN_REGEX", "").strip() or None
LOW_MEMORY_MODE: bool = os.getenv("LOW_MEMORY_MODE", "0").strip().lower() in {
    "1",
    "true",
    "yes",
}
MODEL_CACHE_MAXSIZE: int = int(os.getenv("MODEL_CACHE_MAXSIZE", "6"))
MLFLOW_TRACKING_URI: str = os.getenv(
    "MLFLOW_TRACKING_URI",
    (PROJECT_ROOT / "mlruns").as_uri(),
)
CACHE_TTL_SECONDS: int = int(os.getenv("CACHE_TTL_SECONDS", "900"))
RATE_LIMIT_PER_MIN: int = int(os.getenv("RATE_LIMIT_PER_MIN", "60"))
API_BASE_URL: str = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
