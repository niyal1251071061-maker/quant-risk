"""Strictly causal (leakage-free) feature engineering and stationarity diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, PROCESSED_DATA_DIR, TRADING_DAYS_PER_YEAR


def slice_supervised(df: pd.DataFrame) -> pd.DataFrame:
    """Return only rows with valid non-NaN supervised next-day Target labels."""
    if df.empty or "Target" not in df.columns:
        return df.copy()
    return df[df["Target"].notna()].copy()


def compute_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly past-only features and isolated next-day log-return Target.

    All features at row t depend solely on data at or before time t.
    Target at row t is Log_Return_1d at t+1 (i.e. log(Close_{t+1} / Close_t)).
    The latest trading bar (whose Target is NaN) is preserved for live inference.
    """
    df = raw_df.copy()
    if df.empty:
        out_cols = list(df.columns) + [
            c
            for c in ["Close", "SMA_200", "Vol_ZScore_252d", *FEATURE_COLUMNS, "Target"]
            if c not in df.columns
        ]
        return pd.DataFrame(columns=out_cols, index=df.index)

    # Validate strictly positive prices and VIX before logs/divisions
    df.loc[df["Close"] <= 0.0, "Close"] = np.nan
    if "VIX_Close" in df.columns:
        df.loc[df["VIX_Close"] <= 0.0, "VIX_Close"] = np.nan

    # 1. Compute 1-day log return FIRST, then isolate Target = shift(-1).
    df["Log_Return_1d"] = np.log(df["Close"] / df["Close"].shift(1))
    df["Target"] = df["Log_Return_1d"].shift(-1)

    # 2. Multi-horizon past log returns
    df["Log_Return_5d"] = np.log(df["Close"] / df["Close"].shift(5))
    df["Log_Return_10d"] = np.log(df["Close"] / df["Close"].shift(10))

    # 3. Past-only annualized realized volatility (NEVER from Target)
    df["Volatility_14d"] = (
        df["Log_Return_1d"].rolling(window=14, min_periods=14).std()
        * np.sqrt(TRADING_DAYS_PER_YEAR)
    )
    # Trailing 252-day positive volatility z-score (strictly causal)
    vol_roll_mean = df["Volatility_14d"].rolling(window=252, min_periods=60).mean()
    vol_roll_std = df["Volatility_14d"].rolling(window=252, min_periods=60).std()
    vol_z = np.where(
        vol_roll_std > 1e-12,
        (df["Volatility_14d"] - vol_roll_mean) / vol_roll_std,
        0.0,
    )
    df["Vol_ZScore_252d"] = np.clip(vol_z, 0.0, 3.0)

    # 4. RSI (14-day, Wilder-style or SMA gain/loss strictly causal)
    delta = df["Close"].diff()
    gain = delta.clip(lower=0.0).rolling(window=14, min_periods=14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window=14, min_periods=14).mean()
    rs = gain / loss.replace(0.0, np.nan)
    df["RSI_14"] = 100.0 - (100.0 / (1.0 + rs))
    # Handle edge cases where loss == 0 (all gains -> RSI=100) or both 0 -> 50
    df["RSI_14"] = np.where(loss == 0.0, np.where(gain > 0.0, 100.0, 50.0), df["RSI_14"])

    # 5. ATR Ratio (14-day ATR / Close)
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.rolling(window=14, min_periods=14).mean()
    df["ATR_Ratio_14"] = atr_14 / df["Close"]

    # 6. MACD & Signal (normalized by Close for scale invariance across 10+ years)
    ema_12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema_26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = (ema_12 - ema_26) / df["Close"]
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # 7. Bollinger Band Width (20-day)
    sma_20 = df["Close"].rolling(window=20, min_periods=20).mean()
    std_20 = df["Close"].rolling(window=20, min_periods=20).std()
    df["BB_Width_20"] = (4.0 * std_20) / sma_20

    # 8. Rolling Drawdowns (20-day & 200-day)
    df["Drawdown_20d"] = df["Close"] / df["Close"].rolling(window=20, min_periods=20).max() - 1.0
    df["Drawdown_200d"] = df["Close"] / df["Close"].rolling(window=200, min_periods=200).max() - 1.0

    # 9. Realized Skewness (20-day)
    df["Realized_Skew_20d"] = df["Log_Return_1d"].rolling(window=20, min_periods=20).skew()

    # 10. Volume Z-Score (20-day) — guard zero-std days cleanly
    vol_mean = df["Volume"].rolling(window=20, min_periods=20).mean()
    vol_std = df["Volume"].rolling(window=20, min_periods=20).std()
    df["Volume_ZScore_20d"] = np.where(
        vol_std > 1e-12,
        (df["Volume"] - vol_mean) / vol_std,
        0.0,
    )

    # 11. Aligned VIX features (VIX_Close already ffilled in data_loader)
    df["VIX_Change_5d"] = df["VIX_Close"] / df["VIX_Close"].shift(5) - 1.0

    # 12. SMA-200 for trend-filter baseline (strictly causal)
    df["SMA_200"] = df["Close"].rolling(window=200, min_periods=200).mean()

    # Replace any +/-inf from zero-divisions before dropping NaNs
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Clean live feature columns while preserving the final live bar (Target is NaN at t=last)
    feat_keep = ["Close", "SMA_200", "Vol_ZScore_252d"] + FEATURE_COLUMNS
    clean_df = df.dropna(subset=feat_keep).copy()
    if len(clean_df) > 1:
        valid_target_or_last = clean_df["Target"].notna() | (
            np.arange(len(clean_df)) == len(clean_df) - 1
        )
        clean_df = clean_df.loc[valid_target_or_last].copy()
    elif len(clean_df) == 1 and pd.isna(clean_df["Target"].iloc[0]):
        pass
    return clean_df


def run_adf_stationarity_tests(df: pd.DataFrame) -> dict[str, dict[str, float | bool]]:
    """Run Augmented Dickey-Fuller stationarity test on raw Close vs Log_Return_1d."""
    from statsmodels.tsa.stattools import adfuller

    results: dict[str, dict[str, float | bool]] = {}
    for col in ("Close", "Log_Return_1d"):
        series = df[col].dropna().to_numpy(dtype=np.float64)
        stat, pvalue, usedlag, nobs, _, _ = adfuller(series, autolag="AIC")
        results[col] = {
            "adf_stat": float(stat),
            "p_value": float(pvalue),
            "used_lag": int(usedlag),
            "n_obs": int(nobs),
            "is_stationary_5pct": bool(pvalue < 0.05),
        }
    return results


def save_processed_dataset(df: pd.DataFrame, market_name: str) -> None:
    """Persist processed feature DataFrame to data/processed/{market_name}_features.parquet."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DATA_DIR / f"{market_name}_features.parquet"
    df.to_parquet(out_path)
