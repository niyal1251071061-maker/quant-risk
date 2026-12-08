"""Real market data ingestion via yfinance with forward-fill-only VIX alignment."""
from __future__ import annotations

import logging
import time

import pandas as pd

from src.config import RAW_DATA_DIR, MarketConfig

logger = logging.getLogger(__name__)


def _flatten_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance output to single-level OHLCV columns."""
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    if "Close" not in out.columns and "Adj Close" in out.columns:
        out["Close"] = out["Adj Close"]
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"Downloaded data missing required columns: {missing}")
    out = out[required].copy()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out


def _download_with_retry(ticker: str, start: str, end: str | None, retries: int = 3) -> pd.DataFrame:
    import yfinance as yf

    for attempt in range(max(1, retries)):
        try:
            df = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
            if not df.empty:
                return df
        except Exception as exc:
            logger.warning("yfinance attempt %d/%d failed for %s: %s", attempt + 1, retries, ticker, exc)
            if attempt == retries - 1:
                return pd.DataFrame()
        if attempt < retries - 1:
            time.sleep(1.5)
    return pd.DataFrame()


def download_market_data(
    cfg: MarketConfig,
    end_date: str | None = None,
    save: bool = True,
    allow_cache_fallback: bool = True,
    retries: int | None = None,
) -> pd.DataFrame:
    """Download daily OHLCV for a market index/ETF and align VIX using forward-fill only.

    Falls back to `cfg.fallback_vix_ticker` if `cfg.vix_ticker` fails (e.g. ^GVZ -> ^VIX).
    When `allow_cache_fallback=True`, uses cached real Parquet in data/raw/ immediately if
    Yahoo Finance is unavailable. When `allow_cache_fallback=False`, fails fast with
    ConnectionError so offline refresh endpoints never hang.
    """
    raw_path = RAW_DATA_DIR / f"{cfg.name}_raw.parquet"
    n_retries = retries if retries is not None else (1 if (allow_cache_fallback and raw_path.exists()) else 3)
    market_raw = _download_with_retry(cfg.ticker, cfg.start_date, end_date, retries=n_retries)
    vix_raw = (
        _download_with_retry(cfg.vix_ticker, cfg.start_date, end_date, retries=n_retries)
        if not market_raw.empty
        else pd.DataFrame()
    )

    if not market_raw.empty and vix_raw.empty and cfg.fallback_vix_ticker:
        print(f"  [WARN] {cfg.vix_ticker} unavailable; falling back to {cfg.fallback_vix_ticker}")
        vix_raw = _download_with_retry(cfg.fallback_vix_ticker, cfg.start_date, end_date, retries=n_retries)

    if market_raw.empty or vix_raw.empty:
        if allow_cache_fallback and raw_path.exists():
            print(
                f"  [WARN] yfinance unavailable for {cfg.ticker}; "
                f"using cached real Parquet {raw_path.name}"
            )
            return pd.read_parquet(raw_path)
        raise ConnectionError(
            f"Upstream yfinance unavailable for {cfg.ticker} or {cfg.vix_ticker}."
        )

    market_df = _flatten_ohlcv(market_raw)
    market_df = market_df.dropna(subset=["Open", "High", "Low", "Close"])
    vix_df = _flatten_ohlcv(vix_raw)

    # Strictly forward-fill VIX onto market trading calendar (never backward-fill).
    market_df["VIX_Close"] = vix_df["Close"].reindex(market_df.index).ffill()

    if save:
        RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        market_df.to_parquet(raw_path)

    return market_df
