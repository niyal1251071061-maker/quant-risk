"""Holiday-safe multi-asset portfolio mixer and cross-asset correlation engine."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_AVP_LAMBDA,
    LAMBDA_GRID,
    MARKETS,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    SCENARIO_WINDOWS,
    TICKER_TO_MARKET,
    TRANSACTION_COST_RATE,
)
from src.metrics import (
    apply_transaction_costs,
    compute_annualized_vol,
    compute_cagr,
    compute_mdd,
    compute_sharpe,
    compute_sortino,
)

PORTFOLIO_TICKERS: list[str] = ["^NSEI", "^NSEBANK", "^GSPC", "QQQ", "GLD"]
PORTFOLIO_LABELS: dict[str, str] = {
    "^NSEI": "NIFTY 50",
    "^NSEBANK": "Bank Nifty",
    "^GSPC": "S&P 500",
    "QQQ": "NASDAQ-100",
    "GLD": "Gold ETF",
}


def _snap_lambda(lam: float) -> float:
    return float(min(LAMBDA_GRID, key=lambda x: abs(x - lam)))


def load_aligned_oos_returns(
    lam: float = DEFAULT_AVP_LAMBDA,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Load 10 bps OOS daily simple returns across all 5 markets with holiday-safe alignment.

    Combines market series on the overlapping 2019-2026 OOS horizon via an outer date join
    and fills exchange-specific closed days with 0.0 return (capital remains flat).
    """
    snap = _snap_lambda(lam)
    bh_series: list[pd.Series] = []
    vnl_series: list[pd.Series] = []

    for ticker in PORTFOLIO_TICKERS:
        market_name = TICKER_TO_MARKET[ticker]
        lam_path = REPORTS_DIR / f"oos_predictions_{market_name}_lam{snap:.2f}.parquet"
        path = lam_path if lam_path.exists() else REPORTS_DIR / f"oos_predictions_{market_name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"OOS predictions missing for {market_name}: {path}")

        oos = pd.read_parquet(path)
        idx = pd.DatetimeIndex(oos.index).normalize()
        oos = oos.copy()
        oos.index = idx
        oos = oos[~oos.index.duplicated(keep="last")].sort_index()

        actual = oos["Actual"].to_numpy(dtype=np.float64)
        bh_log = apply_transaction_costs(
            actual,
            oos["pos_BuyHold"].to_numpy(dtype=np.float64),
            cost_rate=TRANSACTION_COST_RATE,
        )
        vnl_col = "pos_XGB_VNL_overlay" if "pos_XGB_VNL_overlay" in oos.columns else "pos_XGB_AVP_overlay"
        vnl_log = apply_transaction_costs(
            actual,
            oos[vnl_col].to_numpy(dtype=np.float64),
            cost_rate=TRANSACTION_COST_RATE,
        )
        bh_series.append(pd.Series(np.expm1(bh_log), index=oos.index, name=ticker))
        vnl_series.append(pd.Series(np.expm1(vnl_log), index=oos.index, name=ticker))

    overlap_start = max(s.index.min() for s in bh_series)
    overlap_end = min(s.index.max() for s in bh_series)

    bh_df = pd.concat(bh_series, axis=1, join="outer").sort_index()
    vnl_df = pd.concat(vnl_series, axis=1, join="outer").sort_index()

    bh_df = bh_df.loc[(bh_df.index >= overlap_start) & (bh_df.index <= overlap_end)].fillna(0.0)
    vnl_df = vnl_df.loc[(vnl_df.index >= overlap_start) & (vnl_df.index <= overlap_end)].fillna(0.0)
    return bh_df, vnl_df, snap


def normalize_portfolio_weights(raw_weights: dict[str, float]) -> dict[str, float]:
    """Normalize allowlisted weights across all 5 portfolio tickers to sum exactly to 1.0."""
    cleaned = {t: max(0.0, float(raw_weights.get(t, 0.0))) for t in PORTFOLIO_TICKERS}
    total = float(sum(cleaned.values()))
    if total <= 0.0:
        raise ValueError("Total portfolio weight must be strictly greater than zero.")
    norm = {t: cleaned[t] / total for t in PORTFOLIO_TICKERS}
    return norm


def _evaluate_blended(
    simple_df: pd.DataFrame,
    norm_weights: dict[str, float],
    capital: float,
    label: str,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Compute portfolio metrics, diversification MDD benefit, and equity/drawdown series."""
    r_simple = np.zeros(len(simple_df), dtype=np.float64)
    indiv_mdds: list[float] = []
    weights_vec: list[float] = []

    for ticker in PORTFOLIO_TICKERS:
        w = float(norm_weights[ticker])
        col_simple = simple_df[ticker].to_numpy(dtype=np.float64)
        r_simple += w * col_simple
        col_log = np.log1p(np.maximum(-0.999999, col_simple))
        indiv_mdds.append(compute_mdd(col_log) * 100.0)
        weights_vec.append(w)

    r_log = np.log1p(np.maximum(-0.999999, r_simple))
    vals = capital * np.exp(np.cumsum(r_log))
    peaks = np.maximum.accumulate(vals)
    dd_money = vals - peaks
    dd_pct = ((vals - peaks) / peaks) * 100.0

    mdd_pct = float(compute_mdd(r_log) * 100.0)
    weighted_avg_mdd_pct = float(np.dot(weights_vec, indiv_mdds))
    div_benefit_mdd = round(float(abs(weighted_avg_mdd_pct) - abs(mdd_pct)), 2)

    q05 = float(np.quantile(r_simple, 0.05)) if len(r_simple) > 0 else 0.0
    tail = r_simple[r_simple <= q05]
    cvar_95_pct = float(np.mean(tail) * 100.0) if len(tail) > 0 else 0.0

    final_val = float(vals[-1])
    metrics = {
        "strategy": label,
        "final_value": round(final_val, 2),
        "net_profit": round(final_val - capital, 2),
        "total_return_pct": round((final_val / capital - 1.0) * 100.0, 2),
        "cagr_pct": round(compute_cagr(r_log) * 100.0, 2),
        "ann_vol_pct": round(compute_annualized_vol(r_log) * 100.0, 2),
        "sharpe": round(compute_sharpe(r_log), 3),
        "sortino": round(compute_sortino(r_log), 3),
        "mdd_pct": round(mdd_pct, 2),
        "cvar_95_pct": round(cvar_95_pct, 2),
        "worst_crash_loss": round(float(np.min(dd_money)), 2),
        "weighted_avg_mdd_pct": round(weighted_avg_mdd_pct, 2),
        "diversification_benefit_mdd": div_benefit_mdd,
    }
    return metrics, vals, dd_pct


def simulate_blended_portfolio(
    weights: dict[str, float],
    capital: float = 100_000.0,
    lam: float = DEFAULT_AVP_LAMBDA,
    preset: str = "full",
) -> dict[str, Any]:
    """Simulate a blended 5-asset portfolio comparing Buy & Hold vs VN-LinEx Shield."""
    norm_w = normalize_portfolio_weights(weights)
    bh_df, vnl_df, snap_lam = load_aligned_oos_returns(lam=lam)

    if preset in SCENARIO_WINDOWS:
        _, start_d, end_d = SCENARIO_WINDOWS[preset]
        bh_df = bh_df.loc[(bh_df.index >= start_d) & (bh_df.index <= end_d)]
        vnl_df = vnl_df.loc[(vnl_df.index >= start_d) & (vnl_df.index <= end_d)]

    if bh_df.empty or vnl_df.empty:
        raise ValueError(f"No overlapping OOS observations in preset '{preset}'.")

    bh_metrics, bh_vals, bh_dd = _evaluate_blended(bh_df, norm_w, capital, "Blended Buy & Hold")
    vnl_metrics, vnl_vals, vnl_dd = _evaluate_blended(
        vnl_df, norm_w, capital, "Blended VN-LinEx Shield"
    )
    crash_saved = round(
        float(abs(bh_metrics["worst_crash_loss"]) - abs(vnl_metrics["worst_crash_loss"])), 2
    )

    n = len(bh_df)
    step = max(1, n // 290)
    idx = np.arange(0, n, step)
    if idx[-1] != n - 1:
        idx = np.append(idx, n - 1)
    dates_ds = [str(bh_df.index[i].date()) for i in idx]

    return {
        "normalized_weights": {t: round(norm_w[t], 6) for t in PORTFOLIO_TICKERS},
        "capital": round(float(capital), 2),
        "lam": snap_lam,
        "preset": preset,
        "days": int(n),
        "start_date": str(bh_df.index.min().date()),
        "end_date": str(bh_df.index.max().date()),
        "crash_loss_saved": crash_saved,
        "buy_hold": bh_metrics,
        "vn_linex": vnl_metrics,
        "dates": dates_ds,
        "series": {
            "Blended Buy & Hold": [round(float(bh_vals[i]), 2) for i in idx],
            "Blended VN-LinEx Shield": [round(float(vnl_vals[i]), 2) for i in idx],
        },
        "drawdown_series": {
            "Blended Buy & Hold": [round(float(bh_dd[i]), 2) for i in idx],
            "Blended VN-LinEx Shield": [round(float(vnl_dd[i]), 2) for i in idx],
        },
    }


def _clean_corr_matrix(df: pd.DataFrame) -> list[list[float]]:
    corr = df[PORTFOLIO_TICKERS].corr(method="pearson").to_numpy(dtype=np.float64)
    corr = np.nan_to_num(corr, nan=0.0)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    corr = np.clip(corr, -1.0, 1.0)
    return [[round(float(corr[i, j]), 4) for j in range(len(PORTFOLIO_TICKERS))] for i in range(len(PORTFOLIO_TICKERS))]


def compute_cross_asset_correlations(
    datasets: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Compute 5x5 full-period and high-volatility crisis-regime correlation matrices."""
    bh_df, _, _ = load_aligned_oos_returns(lam=DEFAULT_AVP_LAMBDA)

    def _load_vol_series(market_name: str) -> pd.Series:
        if datasets and market_name in datasets and not datasets[market_name].empty:
            proc = datasets[market_name]
        else:
            path = PROCESSED_DATA_DIR / f"{market_name}_features.parquet"
            if not path.exists():
                return pd.Series(0.0, index=bh_df.index)
            proc = pd.read_parquet(path)
        s = proc["Volatility_14d"].copy()
        s.index = pd.DatetimeIndex(s.index).normalize()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        return s.reindex(bh_df.index).ffill().bfill().fillna(0.0)

    sp_vol = _load_vol_series(MARKETS["SP500"].name)
    nif_vol = _load_vol_series(MARKETS["NIFTY50"].name)
    sp_q80 = float(np.nanquantile(sp_vol.to_numpy(dtype=np.float64), 0.80))
    nif_q80 = float(np.nanquantile(nif_vol.to_numpy(dtype=np.float64), 0.80))

    crisis_mask = (sp_vol >= sp_q80) | (nif_vol >= nif_q80)
    crisis_df = bh_df.loc[crisis_mask]
    if len(crisis_df) < 20:
        crisis_df = bh_df

    full_mat = _clean_corr_matrix(bh_df)
    crisis_mat = _clean_corr_matrix(crisis_df)
    labels = [PORTFOLIO_LABELS[t] for t in PORTFOLIO_TICKERS]

    # Summarize equity-equity shift vs Gold (index 4) diversification
    eq_idx = [0, 1, 2, 3]
    full_eq = [full_mat[i][j] for i in eq_idx for j in eq_idx if i < j]
    crisis_eq = [crisis_mat[i][j] for i in eq_idx for j in eq_idx if i < j]
    crisis_gold = [crisis_mat[i][4] for i in eq_idx]
    avg_full_eq = float(np.mean(full_eq))
    avg_crisis_eq = float(np.mean(crisis_eq))
    avg_crisis_gold = float(np.mean(crisis_gold))

    takeaway = (
        f"During high-volatility stress days (top 20% NIFTY/S&P vol), average cross-equity correlation "
        f"stays elevated ({avg_full_eq:.2f} → {avg_crisis_eq:.2f}), whereas Gold (GLD) maintains near-zero "
        f"equity correlation ({avg_crisis_gold:.2f}), preserving crisis diversification."
    )

    return {
        "start_date": str(bh_df.index.min().date()),
        "end_date": str(bh_df.index.max().date()),
        "full_period": {
            "days": len(bh_df),
            "tickers": list(PORTFOLIO_TICKERS),
            "labels": labels,
            "matrix": full_mat,
        },
        "crisis_regime": {
            "days": len(crisis_df),
            "tickers": list(PORTFOLIO_TICKERS),
            "labels": labels,
            "matrix": crisis_mat,
        },
        "takeaway": takeaway,
    }
