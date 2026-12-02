"""Strictly causal lagged error feedback and adaptive confidence scaling."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.drift import detect_return_drift

FEEDBACK_COLUMNS: list[str] = [
    "rolling_hit_rate",
    "rolling_mae",
    "baseline_mae",
    "confidence_multiplier",
]


def compute_lagged_error_feedback(
    preds: np.ndarray,
    actuals: np.ndarray,
    window: int = 30,
    baseline_window: int = 252,
) -> pd.DataFrame:
    """Compute strictly lagged (t-1 and earlier) realized accuracy and confidence multiplier.

    At index t, actuals[t] (the next-day return r_{t+1}) is not yet realized, so all
    errors and directional hits are shifted by 1 before rolling aggregation.
    """
    p = np.asarray(preds, dtype=np.float64)
    a = np.asarray(actuals, dtype=np.float64)
    if p.ndim != 1 or a.ndim != 1 or len(p) == 0 or len(p) != len(a):
        return pd.DataFrame(columns=FEEDBACK_COLUMNS)

    abs_err = np.abs(a - p)
    dir_hit = ((p >= 0.0) == (a >= 0.0)).astype(np.float64)

    lag_err = pd.Series(abs_err).shift(1)
    lag_hit = pd.Series(dir_hit).shift(1)

    rolling_hit_rate = lag_hit.rolling(window=window, min_periods=5).mean()
    rolling_mae = lag_err.rolling(window=window, min_periods=5).mean()
    baseline_mae = lag_err.rolling(window=baseline_window, min_periods=20).median()

    rm = rolling_mae.to_numpy(dtype=np.float64)
    bm = baseline_mae.to_numpy(dtype=np.float64)
    mult = np.ones(len(rm), dtype=np.float64)
    elevated = np.isfinite(rm) & np.isfinite(bm) & (bm > 1e-12) & (rm > bm)
    excess = np.zeros(len(rm), dtype=np.float64)
    excess[elevated] = (rm[elevated] / bm[elevated]) - 1.0
    mult[elevated] = np.clip(1.0 - 0.5 * excess[elevated], 0.5, 1.0)

    return pd.DataFrame(
        {
            "rolling_hit_rate": rolling_hit_rate.to_numpy(dtype=np.float64),
            "rolling_mae": rm,
            "baseline_mae": bm,
            "confidence_multiplier": mult,
        }
    )


def apply_confidence_scaling(
    weights: np.ndarray,
    confidence_multiplier: np.ndarray | float,
) -> np.ndarray:
    """Scale portfolio allocation weights strictly within [0.0, 1.0]."""
    w = np.asarray(weights, dtype=np.float64)
    c = np.asarray(confidence_multiplier, dtype=np.float64)
    return np.clip(w * c, 0.0, 1.0)


def _last_finite(series: pd.Series, default: float) -> float:
    vals = series.dropna().to_numpy(dtype=np.float64)
    if len(vals) == 0:
        return float(default)
    last = float(vals[-1])
    return last if np.isfinite(last) else float(default)


def summarize_latest_feedback(
    oos_df: pd.DataFrame,
    bundle: dict[str, Any],
    df_proc: pd.DataFrame,
    window: int = 30,
    baseline_window: int = 252,
) -> dict[str, Any]:
    """Summarize latest trailing error feedback, retrain metadata, and KS/Wasserstein drift."""
    pred_col = "pred_XGB_VNL" if "pred_XGB_VNL" in oos_df.columns else "pred_XGB_AVP"
    if not oos_df.empty and pred_col in oos_df.columns and "Actual" in oos_df.columns:
        fb_df = compute_lagged_error_feedback(
            oos_df[pred_col].to_numpy(dtype=np.float64),
            oos_df["Actual"].to_numpy(dtype=np.float64),
            window=window,
            baseline_window=baseline_window,
        )
    else:
        fb_df = pd.DataFrame(columns=FEEDBACK_COLUMNS)

    hit_rate = float(np.clip(_last_finite(fb_df["rolling_hit_rate"], 0.5), 0.0, 1.0)) if not fb_df.empty else 0.5
    mae_30 = float(max(0.0, _last_finite(fb_df["rolling_mae"], 0.0))) if not fb_df.empty else 0.0
    mae_252 = float(max(0.0, _last_finite(fb_df["baseline_mae"], mae_30))) if not fb_df.empty else mae_30
    conf_mult = (
        float(np.clip(_last_finite(fb_df["confidence_multiplier"], 1.0), 0.5, 1.0))
        if not fb_df.empty
        else 1.0
    )
    err_ratio = float(mae_30 / mae_252) if mae_252 > 1e-12 else 1.0

    drift = detect_return_drift(
        bundle["reference_returns"],
        df_proc["Log_Return_1d"].to_numpy(dtype=np.float64),
    )

    return {
        "trailing_30d_hit_rate": round(hit_rate, 4),
        "rolling_mae_30d": round(mae_30, 6),
        "baseline_mae_252d": round(mae_252, 6),
        "adaptive_confidence_multiplier": round(conf_mult, 4),
        "error_ratio": round(err_ratio, 4),
        "last_trained_date": str(bundle.get("train_end_date", "unknown")),
        "train_rows": int(bundle.get("train_rows", 0)),
        "drift_status": str(drift["status"]),
        "drift": drift,
        "window_days": int(window),
    }
