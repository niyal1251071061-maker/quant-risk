"""Strict expanding-window walk-forward validation, hysteresis overlay, and model export."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import (
    DEFAULT_AVP_LAMBDA,
    FEATURE_COLUMNS,
    INNER_VAL_DAYS,
    MIN_TRAIN_DAYS,
    MODELS_DIR,
    PURGE_GAP_DAYS,
    RANDOM_SEED,
    TEST_WINDOW_DAYS,
    TRANSACTION_COST_RATE,
)
from src.features import slice_supervised
from src.loss import make_avp_objective, make_vn_linex_objective
from src.metrics import apply_transaction_costs, compute_sharpe, compute_sortino


def generate_walkforward_splits(
    n_samples: int,
    min_train: int = MIN_TRAIN_DAYS,
    test_window: int = TEST_WINDOW_DAYS,
    purge_gap: int = PURGE_GAP_DAYS,
    min_test_len: int = 20,
) -> list[tuple[slice, slice]]:
    """Generate chronological expanding-window (train_slice, test_slice) pairs."""
    splits: list[tuple[slice, slice]] = []
    start_test = min_train + purge_gap
    for test_start in range(start_test, n_samples, test_window):
        test_end = min(test_start + test_window, n_samples)
        if test_end - test_start < min_test_len:
            break
        train_end = test_start - purge_gap
        splits.append((slice(0, train_end), slice(test_start, test_end)))
    return splits


def calibrate_threshold(
    val_preds: np.ndarray,
    val_actuals: np.ndarray,
    min_exposure: float = 0.30,
    max_exposure: float = 0.90,
    cost_rate: float = TRANSACTION_COST_RATE,
) -> float:
    """Select prediction threshold tau on inner validation fold maximizing net Sharpe."""
    best_tau = 0.0
    best_sharpe = -np.inf
    quantiles = np.linspace(1.0 - max_exposure, 1.0 - min_exposure, 14)
    candidates = np.unique(np.quantile(val_preds, quantiles))

    for tau in candidates:
        pos = (val_preds > tau).astype(np.float64)
        exp = float(np.mean(pos))
        if exp < min_exposure or exp > max_exposure:
            continue
        net_ret = apply_transaction_costs(val_actuals, pos, cost_rate=cost_rate)
        sr = compute_sharpe(net_ret)
        if sr > best_sharpe:
            best_sharpe = sr
            best_tau = float(tau)
    return best_tau


def apply_hysteresis_overlay(
    preds: np.ndarray,
    threshold: float,
    band: float,
    smooth_window: int = 5,
    initial_pos: float = 0.0,
) -> np.ndarray:
    """Strictly causal 5-day smoothed prediction with entry/exit hysteresis deadband.

    Uses only preds[:t+1] at step t. Enters 1.0 when smoothed > threshold + band,
    exits to 0.0 when smoothed < threshold - band, otherwise holds previous position.
    """
    smoothed = (
        pd.Series(np.asarray(preds, dtype=np.float64))
        .rolling(window=smooth_window, min_periods=1)
        .mean()
        .to_numpy()
    )
    pos = np.empty(len(smoothed), dtype=np.float64)
    curr = float(initial_pos)
    upper = threshold + max(0.0, band)
    lower = threshold - max(0.0, band)
    for i, val in enumerate(smoothed):
        if val > upper:
            curr = 1.0
        elif val < lower:
            curr = 0.0
        pos[i] = curr
    return pos


def calibrate_overlay_params(
    val_preds: np.ndarray,
    val_actuals: np.ndarray,
    base_tau: float,
    cost_rate: float = TRANSACTION_COST_RATE,
) -> float:
    """Calibrate hysteresis deadband strictly inside the training validation fold."""
    val_std = float(np.std(val_preds))
    if val_std < 1e-12:
        return 0.0
    best_band = 0.15 * val_std
    best_sharpe = -np.inf
    for mult in (0.05, 0.15, 0.25, 0.40):
        band = mult * val_std
        pos = apply_hysteresis_overlay(val_preds, threshold=base_tau, band=band, smooth_window=5)
        exp = float(np.mean(pos))
        if exp < 0.25 or exp > 0.95:
            continue
        net_ret = apply_transaction_costs(val_actuals, pos, cost_rate=cost_rate)
        sr = compute_sharpe(net_ret)
        if sr > best_sharpe:
            best_sharpe = sr
            best_band = band
    return best_band


def apply_continuous_vol_overlay(
    preds: np.ndarray,
    vol_14d: np.ndarray,
    close: np.ndarray,
    sma_200: np.ndarray,
    threshold: float,
    pred_std: float,
    target_vol: float,
    base_floor: float = 0.55,
    deadband: float = 0.15,
    smooth_window: int = 5,
    initial_pos: float = 0.0,
) -> np.ndarray:
    """Strictly causal continuous [0.0, 1.0] volatility-targeted allocation overlay.

    Uses only values up to index t at step t: smoothed model conviction, causal
    volatility targeting (target_vol / vol_14d[t]), and causal SMA-200 regime prior,
    with a turnover-suppressing rebalancing deadband.
    """
    p_arr = np.asarray(preds, dtype=np.float64)
    v_arr = np.asarray(vol_14d, dtype=np.float64)
    c_arr = np.asarray(close, dtype=np.float64)
    s200_arr = np.asarray(sma_200, dtype=np.float64)

    smoothed = (
        pd.Series(p_arr)
        .rolling(window=smooth_window, min_periods=1)
        .mean()
        .to_numpy()
    )
    scale = max(float(pred_std), 1e-6)
    tgt_vol = max(float(target_vol), 1e-4)

    pos = np.empty(len(smoothed), dtype=np.float64)
    curr = float(initial_pos)
    for i in range(len(smoothed)):
        z_pred = np.clip((smoothed[i] - threshold) / scale, -6.0, 6.0)
        sig_prob = float(1.0 / (1.0 + np.exp(-z_pred)))
        vol_i = max(float(v_arr[i]), 1e-4) if np.isfinite(v_arr[i]) else tgt_vol
        vol_scale = float(np.clip(tgt_vol / vol_i, 0.25, 1.0))
        in_uptrend = bool(c_arr[i] > s200_arr[i])

        if in_uptrend and vol_i <= tgt_vol * 1.35:
            raw_w = float(np.clip(base_floor + (1.0 - base_floor) * sig_prob, 0.0, 1.0) * vol_scale)
        elif sig_prob < 0.25 and not in_uptrend:
            raw_w = 0.0
        else:
            raw_w = float(np.clip(sig_prob * vol_scale * 0.85, 0.0, 1.0))

        if abs(raw_w - curr) >= deadband or (raw_w == 0.0 and curr > 0.0):
            curr = raw_w
        pos[i] = curr
    return np.clip(pos, 0.0, 1.0)


def calibrate_continuous_overlay(
    val_preds: np.ndarray,
    val_actuals: np.ndarray,
    val_vol: np.ndarray,
    val_close: np.ndarray,
    val_sma200: np.ndarray,
    base_tau: float,
    cost_rate: float = TRANSACTION_COST_RATE,
) -> tuple[float, float, float]:
    """Calibrate (target_vol, base_floor, deadband) strictly inside training val_in."""
    val_std = max(float(np.std(val_preds)), 1e-6)
    med_vol = float(np.nanmedian(val_vol)) if len(val_vol) > 0 else 0.16
    med_vol = max(med_vol, 0.08)

    best_params = (med_vol * 1.15, 0.55, 0.15)
    best_score = -np.inf

    for vol_mult in (1.0, 1.25):
        tgt_vol = med_vol * vol_mult
        for floor in (0.45, 0.65):
            for db in (0.12, 0.20):
                pos = apply_continuous_vol_overlay(
                    val_preds,
                    val_vol,
                    val_close,
                    val_sma200,
                    threshold=base_tau,
                    pred_std=val_std,
                    target_vol=tgt_vol,
                    base_floor=floor,
                    deadband=db,
                )
                exp = float(np.mean(pos))
                if exp < 0.45:
                    continue
                net_ret = apply_transaction_costs(val_actuals, pos, cost_rate=cost_rate)
                score = compute_sortino(net_ret) + 0.5 * compute_sharpe(net_ret)
                if score > best_score:
                    best_score = score
                    best_params = (tgt_vol, floor, db)
    return best_params


def apply_pure_vol_target(
    vol_14d: np.ndarray,
    target_vol: float,
    deadband: float = 0.15,
    initial_pos: float = 1.0,
) -> np.ndarray:
    """Strictly causal pure volatility-targeting baseline (no ML signal, no trend filter)."""
    v_arr = np.asarray(vol_14d, dtype=np.float64)
    tgt_vol = max(float(target_vol), 1e-4)
    pos = np.empty(len(v_arr), dtype=np.float64)
    curr = float(initial_pos)
    for i in range(len(v_arr)):
        vol_i = max(float(v_arr[i]), 1e-4) if np.isfinite(v_arr[i]) else tgt_vol
        raw_w = float(np.clip(tgt_vol / vol_i, 0.25, 1.0))
        if abs(raw_w - curr) >= deadband:
            curr = raw_w
        pos[i] = curr
    return np.clip(pos, 0.0, 1.0)


def calibrate_pure_vol_target(
    val_actuals: np.ndarray,
    val_vol: np.ndarray,
    cost_rate: float = TRANSACTION_COST_RATE,
) -> tuple[float, float]:
    """Calibrate (target_vol, deadband) for pure vol-targeting strictly inside val_in."""
    med_vol = float(np.nanmedian(val_vol)) if len(val_vol) > 0 else 0.16
    med_vol = max(med_vol, 0.08)
    best_params = (med_vol * 1.15, 0.15)
    best_score = -np.inf
    for vol_mult in (1.0, 1.25):
        tgt_vol = med_vol * vol_mult
        for db in (0.12, 0.20):
            pos = apply_pure_vol_target(val_vol, target_vol=tgt_vol, deadband=db)
            net_ret = apply_transaction_costs(val_actuals, pos, cost_rate=cost_rate)
            score = compute_sortino(net_ret) + 0.5 * compute_sharpe(net_ret)
            if score > best_score:
                best_score = score
                best_params = (tgt_vol, db)
    return best_params


def _fit_predict_xgb_mse(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_te: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    dtr = xgb.DMatrix(X_tr, label=y_tr)
    dval = xgb.DMatrix(X_val, label=y_val)
    dte = xgb.DMatrix(X_te)
    params = {
        "objective": "reg:squarederror",
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "seed": RANDOM_SEED,
        "verbosity": 0,
    }
    bst = xgb.train(
        params,
        dtr,
        num_boost_round=400,
        evals=[(dval, "val")],
        early_stopping_rounds=30,
        verbose_eval=False,
    )
    best_it = bst.best_iteration + 1 if bst.best_iteration is not None else 400
    return (
        bst.predict(dval, iteration_range=(0, best_it)),
        bst.predict(dte, iteration_range=(0, best_it)),
    )


def _fit_predict_xgb_huber(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_te: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    dtr = xgb.DMatrix(X_tr, label=y_tr)
    dval = xgb.DMatrix(X_val, label=y_val)
    dte = xgb.DMatrix(X_te)
    params = {
        "objective": "reg:pseudohubererror",
        "huber_slope": 0.015,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "seed": RANDOM_SEED,
        "verbosity": 0,
    }
    bst = xgb.train(
        params,
        dtr,
        num_boost_round=400,
        evals=[(dval, "val")],
        early_stopping_rounds=30,
        verbose_eval=False,
    )
    best_it = bst.best_iteration + 1 if bst.best_iteration is not None else 400
    return (
        bst.predict(dval, iteration_range=(0, best_it)),
        bst.predict(dte, iteration_range=(0, best_it)),
    )


def _select_best_round_with_floor(
    evals_res: dict[str, dict[str, list[float]]],
    min_rounds: int = 15,
    patience: int = 30,
) -> int:
    """Pick optimal boosting round from validation curve after a minimum floor."""
    val_metrics = evals_res.get("val", {})
    if not val_metrics:
        return min_rounds
    val_losses = next(iter(val_metrics.values()))
    if not val_losses:
        return 1
    min_r = min(min_rounds, len(val_losses))
    best_idx = min_r - 1
    best_loss = float(val_losses[best_idx])
    no_improve = 0
    for idx in range(min_r, len(val_losses)):
        curr = float(val_losses[idx])
        if curr < best_loss - 1e-12:
            best_loss = curr
            best_idx = idx
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break
    return best_idx + 1


def _fit_predict_lgbm_mse(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_te: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    try:
        import lightgbm as lgb
        from lightgbm import LGBMRegressor
    except ImportError as exc:
        raise ImportError(
            "lightgbm is required for _fit_predict_lgbm_mse(); install lightgbm from requirements.txt."
        ) from exc
    model = LGBMRegressor(
        objective="regression",
        max_depth=4,
        num_leaves=15,
        learning_rate=0.05,
        n_estimators=400,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=RANDOM_SEED,
        verbose=-1,
    )
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    return model.predict(X_val), model.predict(X_te)


def _fit_xgb_avp_booster(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    sigma_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    sigma_val: np.ndarray,
    lam: float,
) -> tuple[xgb.Booster, int]:
    dtr = xgb.DMatrix(X_tr, label=y_tr, weight=sigma_tr)
    dval = xgb.DMatrix(X_val, label=y_val, weight=sigma_val)
    params = {
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "base_score": 0.0,
        "reg_lambda": 1.0,
        "seed": RANDOM_SEED,
        "verbosity": 0,
    }
    evals_res: dict[str, dict[str, list[float]]] = {}
    bst = xgb.train(
        params,
        dtr,
        num_boost_round=400,
        obj=make_avp_objective(lam),
        evals=[(dval, "val")],
        evals_result=evals_res,
        verbose_eval=False,
    )
    best_it = _select_best_round_with_floor(evals_res, min_rounds=10, patience=30)
    bst = bst[:best_it]
    return bst, best_it


def _fit_predict_xgb_avp(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    sigma_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    sigma_val: np.ndarray,
    X_te: pd.DataFrame,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    bst, best_it = _fit_xgb_avp_booster(X_tr, y_tr, sigma_tr, X_val, y_val, sigma_val, lam=lam)
    dval = xgb.DMatrix(X_val)
    dte = xgb.DMatrix(X_te)
    return (
        bst.predict(dval, iteration_range=(0, best_it)),
        bst.predict(dte, iteration_range=(0, best_it)),
    )


def _fit_xgb_vn_linex_booster(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    sigma_tr: np.ndarray,
    z_sigma_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    sigma_val: np.ndarray,
    lam: float,
) -> tuple[xgb.Booster, int]:
    dtr = xgb.DMatrix(X_tr, label=y_tr, weight=sigma_tr)
    dval = xgb.DMatrix(X_val, label=y_val, weight=sigma_val)
    params = {
        "max_depth": 3,
        "learning_rate": 0.02,
        "min_child_weight": 25,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "base_score": 0.0,
        "reg_lambda": 10.0,
        "reg_alpha": 0.1,
        "seed": RANDOM_SEED,
        "verbosity": 0,
    }
    evals_res: dict[str, dict[str, list[float]]] = {}
    bst = xgb.train(
        params,
        dtr,
        num_boost_round=300,
        obj=make_vn_linex_objective(lam, z_sigma=z_sigma_tr),
        evals=[(dval, "val")],
        evals_result=evals_res,
        verbose_eval=False,
    )
    best_it = _select_best_round_with_floor(evals_res, min_rounds=15, patience=30)
    bst = bst[:best_it]
    return bst, best_it


def _fit_predict_xgb_vn_linex(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    sigma_tr: np.ndarray,
    z_sigma_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    sigma_val: np.ndarray,
    X_te: pd.DataFrame,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    bst, best_it = _fit_xgb_vn_linex_booster(
        X_tr, y_tr, sigma_tr, z_sigma_tr, X_val, y_val, sigma_val, lam=lam
    )
    dval = xgb.DMatrix(X_val)
    dte = xgb.DMatrix(X_te)
    return (
        bst.predict(dval, iteration_range=(0, best_it)),
        bst.predict(dte, iteration_range=(0, best_it)),
    )


def train_and_save_production_model(
    df: pd.DataFrame,
    market_name: str,
    lam: float = DEFAULT_AVP_LAMBDA,
    feature_cols: list[str] = FEATURE_COLUMNS,
) -> Path:
    """Train final VN-LinEx model on supervised processed dataset and save .joblib bundle."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df_sup = slice_supervised(df)
    tr_in = df_sup.iloc[:-INNER_VAL_DAYS]
    val_in = df_sup.iloc[-INNER_VAL_DAYS:]

    X_tr, y_tr = tr_in[feature_cols], tr_in["Target"]
    X_val, y_val = val_in[feature_cols], val_in["Target"]
    sigma_tr = tr_in["Volatility_14d"].to_numpy(dtype=np.float64)
    z_sigma_tr = (
        tr_in["Vol_ZScore_252d"].to_numpy(dtype=np.float64)
        if "Vol_ZScore_252d" in tr_in.columns
        else np.zeros(len(tr_in), dtype=np.float64)
    )
    sigma_val = val_in["Volatility_14d"].to_numpy(dtype=np.float64)

    bst, best_it = _fit_xgb_vn_linex_booster(
        X_tr, y_tr, sigma_tr, z_sigma_tr, X_val, y_val, sigma_val, lam=lam
    )
    assert bst.num_boosted_rounds() == best_it, (
        f"Sliced booster rounds {bst.num_boosted_rounds()} != best_it {best_it}"
    )
    val_preds = bst.predict(xgb.DMatrix(X_val), iteration_range=(0, best_it))
    val_actuals = y_val.to_numpy(dtype=np.float64)
    tau = calibrate_threshold(val_preds, val_actuals)
    band = calibrate_overlay_params(val_preds, val_actuals, base_tau=tau)
    tgt_vol, base_floor, deadband = calibrate_continuous_overlay(
        val_preds,
        val_actuals,
        sigma_val,
        val_in["Close"].to_numpy(dtype=np.float64),
        val_in["SMA_200"].to_numpy(dtype=np.float64),
        base_tau=tau,
    )

    bundle = {
        "booster": bst,
        "best_iteration": best_it,
        "objective": "vn_linex",
        "lambda": float(lam),
        "threshold": float(tau),
        "hysteresis_band": float(band),
        "target_vol": float(tgt_vol),
        "base_floor": float(base_floor),
        "deadband": float(deadband),
        "val_pred_std": float(np.std(val_preds)),
        "feature_cols": list(feature_cols),
        "market_name": market_name,
        "train_end_date": str(df_sup.index.max().date()),
        "train_rows": len(df_sup),
        "reference_returns": tr_in["Log_Return_1d"].to_numpy(dtype=np.float64),
    }
    out_path = MODELS_DIR / f"{market_name}_avp_lam{lam:.2f}.joblib"
    joblib.dump(bundle, out_path)
    return out_path


def run_walkforward_benchmark(
    df: pd.DataFrame,
    avp_lambda: float = DEFAULT_AVP_LAMBDA,
    feature_cols: list[str] = FEATURE_COLUMNS,
    include_baselines: bool = True,
) -> pd.DataFrame:
    """Run all strategies + overlays across identical OOS dates."""
    df_sup = slice_supervised(df)
    splits = generate_walkforward_splits(len(df_sup))
    if not splits:
        raise ValueError(f"Dataset too short ({len(df_sup)} rows) for walk-forward splits.")

    records: dict[str, list[np.ndarray | pd.DatetimeIndex]] = {
        "Date": [],
        "Actual": [],
        "pos_BuyHold": [],
        "pos_BH_voltarget": [],
        "pos_SMA200": [],
        "pred_XGB_AVP": [],
        "pos_XGB_AVP_cal": [],
        "pos_XGB_AVP_overlay": [],
        "pos_XGB_AVP_raw": [],
        "pred_XGB_VNL": [],
        "pos_XGB_VNL_cal": [],
        "pos_XGB_VNL_overlay": [],
    }
    if include_baselines:
        records.update(
            {
                "pred_XGB_MSE": [],
                "pos_XGB_MSE_cal": [],
                "pos_XGB_MSE_overlay": [],
                "pos_XGB_MSE_raw": [],
                "pred_XGB_Huber": [],
                "pos_XGB_Huber_cal": [],
                "pos_XGB_Huber_raw": [],
                "pred_LGBM_MSE": [],
                "pos_LGBM_MSE_cal": [],
                "pos_LGBM_MSE_raw": [],
            }
        )

    for tr_slice, te_slice in splits:
        tr = df_sup.iloc[tr_slice]
        te = df_sup.iloc[te_slice]

        tr_in = tr.iloc[:-INNER_VAL_DAYS]
        val_in = tr.iloc[-INNER_VAL_DAYS:]

        X_tr, y_tr = tr_in[feature_cols], tr_in["Target"]
        X_val, y_val = val_in[feature_cols], val_in["Target"]
        X_te = te[feature_cols]

        sigma_tr = tr_in["Volatility_14d"].to_numpy(dtype=np.float64)
        z_sigma_tr = (
            tr_in["Vol_ZScore_252d"].to_numpy(dtype=np.float64)
            if "Vol_ZScore_252d" in tr_in.columns
            else np.zeros(len(tr_in), dtype=np.float64)
        )
        sigma_val = val_in["Volatility_14d"].to_numpy(dtype=np.float64)
        val_close = val_in["Close"].to_numpy(dtype=np.float64)
        val_sma200 = val_in["SMA_200"].to_numpy(dtype=np.float64)
        te_vol = te["Volatility_14d"].to_numpy(dtype=np.float64)
        te_close = te["Close"].to_numpy(dtype=np.float64)
        te_sma200 = te["SMA_200"].to_numpy(dtype=np.float64)

        records["Date"].append(te.index)
        records["Actual"].append(te["Target"].to_numpy(dtype=np.float64))
        records["pos_BuyHold"].append(np.ones(len(te), dtype=np.float64))
        records["pos_SMA200"].append((te["Close"] > te["SMA_200"]).to_numpy(dtype=np.float64))

        val_actuals = y_val.to_numpy(dtype=np.float64)
        bh_tgt_vol, bh_db = calibrate_pure_vol_target(val_actuals, sigma_val)
        records["pos_BH_voltarget"].append(
            apply_pure_vol_target(te_vol, target_vol=bh_tgt_vol, deadband=bh_db)
        )
        model_outputs: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "XGB_AVP": _fit_predict_xgb_avp(
                X_tr, y_tr, sigma_tr, X_val, y_val, sigma_val, X_te, lam=avp_lambda
            ),
            "XGB_VNL": _fit_predict_xgb_vn_linex(
                X_tr, y_tr, sigma_tr, z_sigma_tr, X_val, y_val, sigma_val, X_te, lam=avp_lambda
            ),
        }
        if include_baselines:
            model_outputs["XGB_MSE"] = _fit_predict_xgb_mse(X_tr, y_tr, X_val, y_val, X_te)
            model_outputs["XGB_Huber"] = _fit_predict_xgb_huber(X_tr, y_tr, X_val, y_val, X_te)
            model_outputs["LGBM_MSE"] = _fit_predict_lgbm_mse(X_tr, y_tr, X_val, y_val, X_te)

        for name, (val_preds, te_preds) in model_outputs.items():
            tau = calibrate_threshold(val_preds, val_actuals)
            records[f"pred_{name}"].append(te_preds)
            records[f"pos_{name}_cal"].append((te_preds > tau).astype(np.float64))
            if name != "XGB_VNL":
                records[f"pos_{name}_raw"].append((te_preds > 0.0).astype(np.float64))
            if name == "XGB_AVP":
                band = calibrate_overlay_params(val_preds, val_actuals, base_tau=tau)
                records["pos_XGB_AVP_overlay"].append(
                    apply_hysteresis_overlay(te_preds, threshold=tau, band=band, smooth_window=5)
                )
            elif name in ("XGB_MSE", "XGB_VNL"):
                tgt_vol, base_floor, deadband = calibrate_continuous_overlay(
                    val_preds,
                    val_actuals,
                    sigma_val,
                    val_close,
                    val_sma200,
                    base_tau=tau,
                )
                records[f"pos_{name}_overlay"].append(
                    apply_continuous_vol_overlay(
                        te_preds,
                        te_vol,
                        te_close,
                        te_sma200,
                        threshold=tau,
                        pred_std=max(float(np.std(val_preds)), 1e-6),
                        target_vol=tgt_vol,
                        base_floor=base_floor,
                        deadband=deadband,
                    )
                )

    out = pd.DataFrame(
        {
            k: np.concatenate(v) if k != "Date" else pd.DatetimeIndex(np.concatenate(v))
            for k, v in records.items()
        }
    ).set_index("Date")
    return out
