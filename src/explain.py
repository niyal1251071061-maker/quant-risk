"""SHAP global and local feature attribution for pre-trained XGBoost AVP models."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from src.config import FEATURE_HUMAN_LABELS


def compute_shap_attributions(
    booster: xgb.Booster,
    X_sample: pd.DataFrame,
    X_latest: pd.DataFrame,
    top_k: int = 8,
) -> dict[str, Any]:
    """Compute global mean(|SHAP|) importances and local SHAP values with human labels."""
    explainer = shap.TreeExplainer(booster, X_sample)
    shap_sample = explainer.shap_values(X_sample)
    shap_latest = explainer.shap_values(X_latest)

    mean_abs = np.mean(np.abs(shap_sample), axis=0)
    cols = list(X_sample.columns)

    global_imp = sorted(
        [
            {
                "feature": col,
                "human_label": FEATURE_HUMAN_LABELS.get(col, col),
                "mean_abs_shap": float(val),
            }
            for col, val in zip(cols, mean_abs)
        ],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )[:top_k]

    latest_vals = shap_latest[0] if np.ndim(shap_latest) == 2 else shap_latest
    local_drivers = sorted(
        [
            {
                "feature": col,
                "human_label": FEATURE_HUMAN_LABELS.get(col, col),
                "shap_value": float(sv),
                "feature_value": float(X_latest.iloc[0][col]),
            }
            for col, sv in zip(cols, latest_vals)
        ],
        key=lambda x: abs(x["shap_value"]),
        reverse=True,
    )[:top_k]

    return {
        "global_importance": global_imp,
        "local_drivers": local_drivers,
    }
