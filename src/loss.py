"""Custom Asymmetric Volatility-Penalized Loss (AVP-Loss) for XGBoost."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import xgboost as xgb


def avp_objective(
    preds: np.ndarray,
    dtrain: xgb.DMatrix,
    lam: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute first-order gradient and second-order Hessian for AVP-Loss.

    Loss per sample:
        L(y, y_hat) = multiplier * (y - y_hat)^2
        where multiplier = 1.0 + lam * sigma_t  if y_hat > y (overestimation)
                         = 1.0                  if y_hat <= y (underestimation)

    Derivatives w.r.t. y_hat (preds):
        grad = -2.0 * multiplier * (y - preds)
        hess =  2.0 * multiplier

    sigma_t is read from dtrain.get_weight() (strictly past Volatility_14d).
    """
    y = dtrain.get_label().astype(np.float64)
    preds_f = np.asarray(preds, dtype=np.float64)
    sigma = dtrain.get_weight().astype(np.float64)

    if sigma.size != y.size:
        raise ValueError(
            f"dtrain weight (Volatility_14d) length {sigma.size} != label length {y.size}. "
            "Pass weight=Volatility_14d when constructing xgb.DMatrix."
        )

    sigma_clean = np.nan_to_num(sigma, nan=0.0, posinf=0.0, neginf=0.0)
    sigma_clean = np.clip(sigma_clean, 0.0, None)

    overestimated = preds_f > y
    multiplier = np.where(overestimated, 1.0 + lam * sigma_clean, 1.0)

    grad = -2.0 * multiplier * (y - preds_f)
    hess = 2.0 * multiplier

    # Numerical stability guards
    grad = np.nan_to_num(grad, nan=0.0, posinf=1e6, neginf=-1e6)
    hess = np.nan_to_num(hess, nan=2.0, posinf=1e6, neginf=2.0)
    hess = np.clip(hess, 1e-6, None)
    return grad, hess


def make_avp_objective(
    lam: float,
) -> Callable[[np.ndarray, xgb.DMatrix], tuple[np.ndarray, np.ndarray]]:
    """Return an XGBoost custom objective closure bound to risk-aversion parameter lam."""

    def _objective(preds: np.ndarray, dtrain: xgb.DMatrix) -> tuple[np.ndarray, np.ndarray]:
        return avp_objective(preds, dtrain, lam=lam)

    return _objective


def avp_loss_value(
    y: np.ndarray,
    preds: np.ndarray,
    sigma: np.ndarray,
    lam: float = 1.0,
) -> np.ndarray:
    """Compute element-wise AVP-Loss value for verification and diagnostics."""
    y_f = np.asarray(y, dtype=np.float64)
    p_f = np.asarray(preds, dtype=np.float64)
    s_f = np.clip(np.nan_to_num(np.asarray(sigma, dtype=np.float64), nan=0.0), 0.0, None)
    mult = np.where(p_f > y_f, 1.0 + lam * s_f, 1.0)
    return mult * np.square(y_f - p_f)


def _prepare_vn_linex_terms(
    y: np.ndarray,
    preds: np.ndarray,
    sigma_ann: np.ndarray,
    lam: float,
    z_sigma: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute sanitized sigma_daily, c_t, and raw normalized error z = c_t * r."""
    y_f = np.asarray(y, dtype=np.float64)
    p_f = np.nan_to_num(np.asarray(preds, dtype=np.float64), nan=0.0, posinf=1.0, neginf=-1.0)
    s_ann = np.clip(np.nan_to_num(np.asarray(sigma_ann, dtype=np.float64), nan=0.15, posinf=1.0, neginf=0.0), 0.0, None)
    sigma_daily = np.maximum(s_ann / np.sqrt(252.0), 1e-4)

    if z_sigma is None:
        z_sig = np.zeros_like(y_f)
    else:
        z_sig = np.clip(
            np.nan_to_num(np.asarray(z_sigma, dtype=np.float64), nan=0.0, posinf=3.0, neginf=0.0),
            0.0,
            3.0,
        )
    c_t = np.maximum(float(lam) * (1.0 + z_sig), 1e-4)
    r = (p_f - y_f) / sigma_daily
    z_raw = c_t * r
    return sigma_daily, c_t, z_raw


def vn_linex_loss_value(
    y: np.ndarray,
    preds: np.ndarray,
    sigma_ann: np.ndarray,
    lam: float = 0.5,
    z_sigma: np.ndarray | None = None,
    clip_bound: float = 8.0,
) -> np.ndarray:
    """Volatility-Normalized LinEx loss with smooth linear continuation beyond [-8, 8]."""
    sigma_daily, c_t, z_raw = _prepare_vn_linex_terms(y, preds, sigma_ann, lam, z_sigma)
    scale = 2.0 * np.square(sigma_daily) / np.square(c_t)

    z_c = np.clip(z_raw, -clip_bound, clip_bound)
    # Use Taylor series for |z_c| < 1e-4 to avoid catastrophic cancellation in exp(z) - z - 1
    taylor = 0.5 * np.square(z_c) + (z_c ** 3) / 6.0 + (z_c ** 4) / 24.0
    core = np.where(np.abs(z_c) < 1e-4, taylor, np.expm1(z_c) - z_c)
    excess = np.where(
        z_raw > clip_bound,
        z_raw - clip_bound,
        np.where(z_raw < -clip_bound, z_raw + clip_bound, 0.0),
    )
    slope = np.expm1(z_c)
    return scale * (core + slope * excess)


def vn_linex_objective(
    preds: np.ndarray,
    dtrain: xgb.DMatrix,
    lam: float = 0.5,
    z_sigma: np.ndarray | None = None,
    clip_bound: float = 8.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical gradient and strictly positive Hessian for Volatility-Normalized LinEx Loss."""
    preds_arr = np.asarray(preds, dtype=np.float64)
    if not np.all(np.isfinite(preds_arr)):
        raise ValueError("Predictions contain NaN or non-finite values.")
    y = dtrain.get_label().astype(np.float64)
    if not np.all(np.isfinite(y)):
        raise ValueError("Labels contain NaN or non-finite values.")
    sigma_ann = dtrain.get_weight().astype(np.float64)
    if sigma_ann.size != y.size:
        raise ValueError(
            f"dtrain weight (Volatility_14d) length {sigma_ann.size} != label length {y.size}."
        )
    z_sig_use = z_sigma if (z_sigma is not None and len(z_sigma) == y.size) else None
    sigma_daily, c_t, z_raw = _prepare_vn_linex_terms(y, preds_arr, sigma_ann, lam, z_sig_use)
    z = np.clip(z_raw, -clip_bound, clip_bound)

    grad = (2.0 * sigma_daily / c_t) * np.expm1(z)
    hess = 2.0 * np.exp(z)

    grad = np.nan_to_num(grad, nan=0.0, posinf=1e6, neginf=-1e6)
    hess = np.clip(np.nan_to_num(hess, nan=2.0, posinf=1e6, neginf=1e-6), 1e-6, None)
    return grad, hess


def make_vn_linex_objective(
    lam: float,
    z_sigma: np.ndarray | None = None,
) -> Callable[[np.ndarray, xgb.DMatrix], tuple[np.ndarray, np.ndarray]]:
    """Return an XGBoost objective closure bound to lam and causal z_sigma."""

    def _objective(preds: np.ndarray, dtrain: xgb.DMatrix) -> tuple[np.ndarray, np.ndarray]:
        return vn_linex_objective(preds, dtrain, lam=lam, z_sigma=z_sigma)

    return _objective
