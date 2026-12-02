"""SHAP global and local feature attribution for pre-trained XGBoost AVP models."""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import FEATURE_HUMAN_LABELS


def _use_native_treeshap() -> bool:
    """Return True when native XGBoost TreeSHAP is requested via LOW_MEMORY_MODE."""
    return os.getenv("LOW_MEMORY_MODE", "0").strip().lower() in {"1", "true", "yes"}


_SHAP_MODULE: Any = None
if not _use_native_treeshap():
    try:
        import shap as _SHAP_MODULE
    except ImportError:
        _SHAP_MODULE = None


def _compute_native_treeshap(booster: xgb.Booster, X: pd.DataFrame) -> np.ndarray:
    """Compute exact TreeSHAP values via XGBoost pred_contribs without importing shap."""
    contribs = booster.predict(xgb.DMatrix(X), pred_contribs=True)
    return np.asarray(contribs[:, :-1], dtype=np.float64)


def compute_shap_attributions(
    booster: xgb.Booster,
    X_sample: pd.DataFrame,
    X_latest: pd.DataFrame,
    top_k: int = 8,
    force_native: bool = False,
) -> dict[str, Any]:
    """Compute global mean(|SHAP|) importances and local SHAP values with human labels."""
    global _SHAP_MODULE
    use_native = force_native or _use_native_treeshap()
    if not use_native and _SHAP_MODULE is None:
        try:
            import shap as _SHAP_MODULE
        except ImportError:
            use_native = True

    if use_native or _SHAP_MODULE is None:
        shap_sample = _compute_native_treeshap(booster, X_sample)
        shap_latest = _compute_native_treeshap(booster, X_latest)
    else:
        explainer = _SHAP_MODULE.TreeExplainer(booster)
        shap_sample = np.asarray(explainer.shap_values(X_sample), dtype=np.float64)
        shap_latest = np.asarray(explainer.shap_values(X_latest), dtype=np.float64)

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
