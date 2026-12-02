"""Isolated research ablation: strictly lagged GDELT macro sentiment vs price-only baseline."""
from __future__ import annotations

import io
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
import requests

from src.config import (
    DEFAULT_AVP_LAMBDA,
    FEATURE_COLUMNS,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    TRANSACTION_COST_RATE,
)
from src.metrics import evaluate_strategy
from src.walkforward import run_walkforward_benchmark

GDELT_TONE_QUERY = "(inflation OR recession OR tariff OR oil OR geopolitics)"


def fetch_gdelt_daily_tone(
    query: str = GDELT_TONE_QUERY,
    timespan: str = "3y",
    timeout: float = 5.0,
) -> pd.Series:
    """Fetch GDELT 2.0 TimelineTone daily series; returns empty Series on failure/throttle."""
    url = (
        "https://api.gdeltproject.org/api/v2/doc/doc"
        f"?query={quote_plus(query)}&mode=timelinetone&format=csv&timespan={quote_plus(timespan)}"
    )
    resp = requests.get(
        url,
        timeout=timeout,
        headers={"User-Agent": "QuantRisk-EDI-Research/1.0"},
    )
    resp.raise_for_status()
    raw = pd.read_csv(io.StringIO(resp.text))
    if raw.empty or raw.shape[1] < 2:
        return pd.Series(dtype=np.float64)
    date_col = raw.columns[0]
    val_col = raw.columns[-1]
    raw[date_col] = pd.to_datetime(raw[date_col], errors="coerce").dt.tz_localize(None).dt.normalize()
    raw[val_col] = pd.to_numeric(raw[val_col], errors="coerce")
    raw = raw.dropna(subset=[date_col, val_col])
    if raw.empty:
        return pd.Series(dtype=np.float64)
    return raw.groupby(date_col)[val_col].mean().sort_index()


def run_gdelt_sentiment_ablation(
    markets: tuple[str, ...] = ("SP500", "NIFTY50"),
    timeout: float = 4.0,
) -> pd.DataFrame:
    """Run isolated purged walk-forward comparison with strictly lagged GDELT_Tone_Lag1."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "gdelt_ablation.csv"

    tone_series = pd.Series(dtype=np.float64)
    status = "completed"
    note = "Strictly lagged (shift(1)) GDELT 2.0 TimelineTone aligned to OOS walk-forward."
    try:
        tone_series = fetch_gdelt_daily_tone(timeout=timeout)
        if len(tone_series) < 60:
            status = "skipped_gdelt_offline_or_throttled"
            note = (
                "GDELT historical TimelineTone returned <60 observations; "
                "reported price-only baseline rows without modifying verified 5-market CSVs."
            )
    except Exception as exc:
        status = "skipped_gdelt_offline_or_throttled"
        note = (
            f"GDELT historical API unavailable/throttled ({type(exc).__name__}); "
            "reported price-only baseline rows without modifying verified 5-market CSVs."
        )

    rows: list[dict[str, object]] = []
    for market in markets:
        proc_path = PROCESSED_DATA_DIR / f"{market}_features.parquet"
        if not proc_path.exists():
            continue
        df = pd.read_parquet(proc_path)
        oos_base = run_walkforward_benchmark(
            df,
            avp_lambda=DEFAULT_AVP_LAMBDA,
            feature_cols=FEATURE_COLUMNS,
            include_baselines=False,
        )
        m_base = evaluate_strategy(
            oos_base["Actual"].to_numpy(dtype=np.float64),
            oos_base["pos_XGB_VNL_overlay"].to_numpy(dtype=np.float64),
            preds=oos_base["pred_XGB_VNL"].to_numpy(dtype=np.float64),
            cost_rate=TRANSACTION_COST_RATE,
        )
        rows.append(
            {
                "Market": market,
                "Variant": "Price_VIX_Only_Baseline",
                "Days": len(oos_base),
                "CAGR": round(float(m_base["CAGR"]), 6),
                "Sharpe": round(float(m_base["Sharpe"]), 6),
                "Sortino": round(float(m_base["Sortino"]), 6),
                "MDD": round(float(m_base["MDD"]), 6),
                "Exposure": round(float(m_base["Exposure"]), 6),
                "Status": "baseline_ok",
                "Note": "Pure causal price/VIX feature set (verified 5-market baseline unchanged).",
            }
        )

        if status == "completed":
            df_aug = df.copy()
            aligned_tone = tone_series.reindex(pd.to_datetime(df_aug.index).normalize()).ffill().fillna(0.0)
            # Strictly shift(1): day t only sees tone up to t-1
            df_aug["GDELT_Tone_Lag1"] = aligned_tone.shift(1).fillna(0.0).to_numpy(dtype=np.float64)
            oos_aug = run_walkforward_benchmark(
                df_aug,
                avp_lambda=DEFAULT_AVP_LAMBDA,
                feature_cols=[*FEATURE_COLUMNS, "GDELT_Tone_Lag1"],
                include_baselines=False,
            )
            m_aug = evaluate_strategy(
                oos_aug["Actual"].to_numpy(dtype=np.float64),
                oos_aug["pos_XGB_VNL_overlay"].to_numpy(dtype=np.float64),
                preds=oos_aug["pred_XGB_VNL"].to_numpy(dtype=np.float64),
                cost_rate=TRANSACTION_COST_RATE,
            )
            rows.append(
                {
                    "Market": market,
                    "Variant": "Price_VIX_Plus_GDELT_Tone_Lag1",
                    "Days": len(oos_aug),
                    "CAGR": round(float(m_aug["CAGR"]), 6),
                    "Sharpe": round(float(m_aug["Sharpe"]), 6),
                    "Sortino": round(float(m_aug["Sortino"]), 6),
                    "MDD": round(float(m_aug["MDD"]), 6),
                    "Exposure": round(float(m_aug["Exposure"]), 6),
                    "Status": status,
                    "Note": note,
                }
            )
        else:
            rows.append(
                {
                    "Market": market,
                    "Variant": "Price_VIX_Plus_GDELT_Tone_Lag1",
                    "Days": 0,
                    "CAGR": np.nan,
                    "Sharpe": np.nan,
                    "Sortino": np.nan,
                    "MDD": np.nan,
                    "Exposure": np.nan,
                    "Status": status,
                    "Note": note,
                }
            )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_path, index=False)
    return res_df


if __name__ == "__main__":
    df_out = run_gdelt_sentiment_ablation()
    print("=== ISOLATED GDELT MACRO SENTIMENT ABLATION (reports/gdelt_ablation.csv) ===")
    print(df_out.to_string(index=False))
