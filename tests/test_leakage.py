"""Leakage and walk-forward ordering tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS
from src.features import compute_features
from src.walkforward import (
    apply_continuous_vol_overlay,
    apply_hysteresis_overlay,
    generate_walkforward_splits,
)


def _make_synthetic_ohlcv(n: int = 320, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    rets = rng.normal(0.0003, 0.012, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    high = close * (1.0 + rng.uniform(0.001, 0.015, size=n))
    low = close * (1.0 - rng.uniform(0.001, 0.015, size=n))
    open_p = close * (1.0 + rng.normal(0.0, 0.004, size=n))
    volume = rng.integers(1_000_000, 5_000_000, size=n).astype(float)
    vix = 15.0 + np.cumsum(rng.normal(0.0, 0.4, size=n))
    vix = np.clip(vix, 9.0, 80.0)
    return pd.DataFrame(
        {
            "Open": open_p,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
            "VIX_Close": vix,
        },
        index=dates,
    )


def test_strict_future_perturbation_zero_leakage() -> None:
    """Perturbing the last 10 rows of raw prices must leave all earlier features bit-for-bit identical."""
    raw = _make_synthetic_ohlcv(n=320)
    raw_perturbed = raw.copy()
    cutoff_date = raw.index[-10]
    raw_perturbed.iloc[-10:, raw_perturbed.columns.get_indexer(["Open", "High", "Low", "Close", "VIX_Close"])] *= 2.5
    raw_perturbed.iloc[-10:, raw_perturbed.columns.get_indexer(["Volume"])] *= 10.0

    feat_orig = compute_features(raw)
    feat_pert = compute_features(raw_perturbed)

    # All rows strictly before cutoff_date must have identical features
    earlier_idx = feat_orig.index[feat_orig.index < cutoff_date]
    assert len(earlier_idx) > 50
    pd.testing.assert_frame_equal(
        feat_orig.loc[earlier_idx, FEATURE_COLUMNS + ["SMA_200", "Vol_ZScore_252d"]],
        feat_pert.loc[earlier_idx, FEATURE_COLUMNS + ["SMA_200", "Vol_ZScore_252d"]],
        check_exact=True,
    )


def test_walkforward_chronological_ordering_and_purge_gap() -> None:
    """Every walk-forward fold must satisfy max(train_dates) < min(test_dates) with purge gap."""
    n_samples = 2600
    dates = pd.bdate_range("2014-01-01", periods=n_samples)
    splits = generate_walkforward_splits(
        n_samples=n_samples,
        min_train=1260,
        test_window=252,
        purge_gap=1,
    )
    assert len(splits) >= 4
    for tr_slice, te_slice in splits:
        train_dates = dates[tr_slice]
        test_dates = dates[te_slice]
        assert train_dates.max() < test_dates.min()
        assert (te_slice.start - tr_slice.stop) >= 1


def test_hysteresis_overlay_zero_future_leakage() -> None:
    """Perturbing future predictions must leave earlier overlay positions bit-for-bit identical."""
    rng = np.random.default_rng(123)
    preds = rng.normal(0.0005, 0.005, size=200)
    preds_pert = preds.copy()
    preds_pert[-10:] = -0.50

    pos_orig = apply_hysteresis_overlay(preds, threshold=0.0, band=0.0005, smooth_window=5)
    pos_pert = apply_hysteresis_overlay(preds_pert, threshold=0.0, band=0.0005, smooth_window=5)

    np.testing.assert_array_equal(pos_orig[:-10], pos_pert[:-10])


def test_continuous_vol_overlay_zero_future_leakage() -> None:
    """Perturbing future predictions/volatility/prices must leave earlier continuous weights identical."""
    rng = np.random.default_rng(456)
    n = 200
    preds = rng.normal(0.0005, 0.005, size=n)
    vol = rng.uniform(0.10, 0.35, size=n)
    close = 100.0 + np.cumsum(rng.normal(0.0, 1.0, size=n))
    sma200 = np.full(n, 100.0)

    preds_pert = preds.copy()
    vol_pert = vol.copy()
    close_pert = close.copy()
    preds_pert[-10:] = -0.50
    vol_pert[-10:] = 0.85
    close_pert[-10:] = 20.0

    w_orig = apply_continuous_vol_overlay(
        preds, vol, close, sma200, threshold=0.0, pred_std=0.003, target_vol=0.18
    )
    w_pert = apply_continuous_vol_overlay(
        preds_pert, vol_pert, close_pert, sma200, threshold=0.0, pred_std=0.003, target_vol=0.18
    )

    assert np.all((w_orig >= 0.0) & (w_orig <= 1.0))
    np.testing.assert_array_equal(w_orig[:-10], w_pert[:-10])


def test_zero_price_and_vix_produce_zero_infs_and_preserve_live_bar() -> None:
    """Zero Close/VIX must not leak +/-inf, and valid latest live bar must be retained."""
    raw = _make_synthetic_ohlcv(n=300, seed=99)
    feat_clean = compute_features(raw)
    assert feat_clean.index[-1] == raw.index[-1]
    assert pd.isna(feat_clean["Target"].iloc[-1])
    assert feat_clean["Target"].iloc[:-1].isna().sum() == 0

    raw_corrupt = raw.copy()
    raw_corrupt.iloc[250, raw_corrupt.columns.get_loc("VIX_Close")] = 0.0
    raw_corrupt.iloc[260, raw_corrupt.columns.get_loc("Close")] = 0.0
    feat_corrupt = compute_features(raw_corrupt)
    numeric_vals = feat_corrupt[FEATURE_COLUMNS + ["Close", "SMA_200", "Vol_ZScore_252d"]].to_numpy(
        dtype=float
    )
    assert np.isinf(numeric_vals).sum() == 0
    assert np.isnan(numeric_vals).sum() == 0


def test_classical_var_baselines_zero_future_leakage() -> None:
    """Mutating the last 10 returns must leave all earlier causal VaR forecasts identical."""
    from src.risk_baselines import (
        forecast_ewma_var,
        forecast_garch11_var,
        forecast_historical_var,
        forecast_parametric_normal_var,
    )

    rng = np.random.default_rng(77)
    r = rng.normal(0.0003, 0.014, size=360)
    r_pert = r.copy()
    r_pert[-10:] = -0.25

    for fn in (
        forecast_historical_var,
        forecast_parametric_normal_var,
        forecast_ewma_var,
        forecast_garch11_var,
    ):
        f1 = fn(r)
        f2 = fn(r_pert)
        np.testing.assert_array_equal(f1[:-10], f2[:-10])


def test_lagged_error_feedback_zero_future_leakage() -> None:
    """Mutating future predictions/actuals must leave earlier error feedback identical."""
    from src.feedback import compute_lagged_error_feedback

    rng = np.random.default_rng(101)
    n = 320
    preds = rng.normal(0.0005, 0.004, size=n)
    actuals = rng.normal(0.0004, 0.012, size=n)

    fb1 = compute_lagged_error_feedback(preds, actuals, window=30, baseline_window=252)

    preds_pert = preds.copy()
    actuals_pert = actuals.copy()
    preds_pert[-10:] = -0.05
    actuals_pert[-10:] = 0.25
    fb2 = compute_lagged_error_feedback(preds_pert, actuals_pert, window=30, baseline_window=252)

    pd.testing.assert_frame_equal(fb1.iloc[:-10], fb2.iloc[:-10], check_exact=True)
    mult = fb1["confidence_multiplier"].to_numpy(dtype=float)
    assert np.all((mult >= 0.5) & (mult <= 1.0))
