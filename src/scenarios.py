"""Best-case, worst-case, tail-risk (95% CVaR), and historical stress-regime analytics."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import SCENARIO_WINDOWS, TRADING_DAYS_PER_YEAR, TRANSACTION_COST_RATE
from src.metrics import apply_transaction_costs


def _max_underwater_days(equity: np.ndarray) -> int:
    """Longest consecutive trading-day run spent strictly below a prior equity peak."""
    if len(equity) == 0:
        return 0
    peaks = np.maximum.accumulate(equity)
    underwater = equity < (peaks - 1e-12)
    max_run = 0
    curr_run = 0
    for flag in underwater:
        if flag:
            curr_run += 1
            max_run = max(max_run, curr_run)
        else:
            curr_run = 0
    return int(max_run)


def _compute_strategy_tail_stats(
    dates: pd.DatetimeIndex,
    actual: np.ndarray,
    positions: np.ndarray,
    capital: float,
    strategy_name: str,
) -> dict[str, Any]:
    """Compute rolling 1Y best/worst windows, worst month/day, 95% CVaR, and recovery days."""
    net = apply_transaction_costs(actual, positions, cost_rate=TRANSACTION_COST_RATE)
    win = min(TRADING_DAYS_PER_YEAR, len(net))
    roll_1y = pd.Series(net).rolling(window=win, min_periods=win).sum()
    valid_1y = roll_1y.dropna()

    if valid_1y.empty:
        best_idx = worst_idx = len(net) - 1
        best_1y_log = worst_1y_log = float(np.sum(net))
        best_start_idx = worst_start_idx = 0
    else:
        best_idx = int(valid_1y.idxmax())
        worst_idx = int(valid_1y.idxmin())
        best_1y_log = float(valid_1y.loc[best_idx])
        worst_1y_log = float(valid_1y.loc[worst_idx])
        best_start_idx = max(0, best_idx - win + 1)
        worst_start_idx = max(0, worst_idx - win + 1)

    best_1y_ret = float(np.expm1(best_1y_log))
    worst_1y_ret = float(np.expm1(worst_1y_log))

    month_win = min(21, len(net))
    roll_m = pd.Series(net).rolling(window=month_win, min_periods=month_win).sum().dropna()
    worst_month_pct = float(np.expm1(roll_m.min()) * 100.0) if not roll_m.empty else 0.0
    worst_day_pct = float(np.expm1(np.min(net)) * 100.0) if len(net) > 0 else 0.0

    simple_ret = np.expm1(net)
    q05 = float(np.quantile(simple_ret, 0.05)) if len(simple_ret) > 0 else 0.0
    tail = simple_ret[simple_ret <= q05]
    cvar_95_pct = float(np.mean(tail) * 100.0) if len(tail) > 0 else 0.0
    cvar_95_amount = float(capital * (cvar_95_pct / 100.0))

    eq = np.exp(np.cumsum(net))
    max_rec_days = _max_underwater_days(eq)

    return {
        "strategy": strategy_name,
        "best_1y_pct": round(best_1y_ret * 100.0, 2),
        "best_1y_profit": round(capital * best_1y_ret, 2),
        "best_1y_start": str(dates[best_start_idx].date()),
        "best_1y_end": str(dates[best_idx].date()),
        "worst_1y_pct": round(worst_1y_ret * 100.0, 2),
        "worst_1y_loss": round(capital * worst_1y_ret, 2),
        "worst_1y_start": str(dates[worst_start_idx].date()),
        "worst_1y_end": str(dates[worst_idx].date()),
        "worst_month_pct": round(worst_month_pct, 2),
        "worst_day_pct": round(worst_day_pct, 2),
        "cvar_95_pct": round(cvar_95_pct, 3),
        "cvar_95_amount": round(cvar_95_amount, 2),
        "max_underwater_days": max_rec_days,
    }


def compute_market_scenarios(
    oos_df: pd.DataFrame,
    capital: float,
) -> dict[str, Any]:
    """Compute best/worst historical windows, 95% CVaR, and 3 named regime slices."""
    if oos_df.empty:
        return {"tail_metrics": [], "named_regimes": []}
    dates = pd.DatetimeIndex(oos_df.index)
    actual = oos_df["Actual"].to_numpy(dtype=np.float64)

    vnl_col = "pos_XGB_VNL_overlay" if "pos_XGB_VNL_overlay" in oos_df.columns else "pos_XGB_AVP_overlay"
    mse_col = "pos_XGB_MSE_overlay" if "pos_XGB_MSE_overlay" in oos_df.columns else "pos_XGB_MSE_cal"
    strategies = [
        ("Buy & Hold", "pos_BuyHold"),
        ("Buy & Hold [Vol-Target]", "pos_BH_voltarget"),
        ("XGBoost (MSE) [Vol-Overlay]", mse_col),
        ("VN-LinEx Shield (Overlay)", vnl_col),
    ]

    tail_metrics = [
        _compute_strategy_tail_stats(
            dates,
            actual,
            oos_df[col].to_numpy(dtype=np.float64),
            capital,
            label,
        )
        for label, col in strategies
    ]

    regimes: list[dict[str, Any]] = []
    for key, (title, start_d, end_d) in SCENARIO_WINDOWS.items():
        sub = oos_df.loc[(oos_df.index >= start_d) & (oos_df.index <= end_d)]
        if len(sub) < 5:
            continue
        sub_actual = sub["Actual"].to_numpy(dtype=np.float64)
        strat_rows: list[dict[str, Any]] = []
        for label, col in strategies:
            net = apply_transaction_costs(
                sub_actual,
                sub[col].to_numpy(dtype=np.float64),
                cost_rate=TRANSACTION_COST_RATE,
            )
            vals = capital * np.exp(np.cumsum(net))
            peaks = np.maximum.accumulate(vals)
            dd_money = vals - peaks
            dd = dd_money / peaks
            tot_ret = float(vals[-1] / capital - 1.0)
            mdd_pct = float(np.min(dd) * 100.0)
            worst_crash_loss = round(float(np.min(dd_money)), 2)
            strat_rows.append(
                {
                    "strategy": label,
                    "total_return_pct": round(tot_ret * 100.0, 2),
                    "profit_loss": round(capital * tot_ret, 2),
                    "mdd_pct": round(mdd_pct, 2),
                    "worst_crash_loss": worst_crash_loss,
                }
            )
        regimes.append(
            {
                "key": key,
                "label": title,
                "start_date": str(sub.index.min().date()),
                "end_date": str(sub.index.max().date()),
                "days": len(sub),
                "strategies": strat_rows,
            }
        )

    return {
        "tail_metrics": tail_metrics,
        "named_regimes": regimes,
    }
