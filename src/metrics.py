"""Portfolio, risk, turnover, and statistical evaluation metrics (strictly on net log returns)."""
from __future__ import annotations

import numpy as np
from scipy import stats

from src.config import TRADING_DAYS_PER_YEAR, TRANSACTION_COST_RATE


def apply_transaction_costs(
    actual_log_returns: np.ndarray,
    positions: np.ndarray,
    cost_rate: float = TRANSACTION_COST_RATE,
) -> np.ndarray:
    """Compute exact net portfolio log returns after transaction costs via simple returns."""
    pos = np.asarray(positions, dtype=np.float64)
    ret = np.asarray(actual_log_returns, dtype=np.float64)
    if len(pos) == 0:
        return np.array([], dtype=np.float64)
    prev_pos = np.concatenate([[0.0], pos[:-1]])
    turnover = np.abs(pos - prev_pos)
    simple_ret = np.expm1(ret)
    port_simple = pos * simple_ret - turnover * cost_rate
    return np.log1p(np.maximum(-0.999999, port_simple))


def compute_annualized_turnover(
    positions: np.ndarray,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Annualized one-way portfolio turnover (sum(|Delta pos|) / years)."""
    pos = np.asarray(positions, dtype=np.float64)
    if len(pos) == 0:
        return 0.0
    prev_pos = np.concatenate([[0.0], pos[:-1]])
    turnover = np.abs(pos - prev_pos)
    return float(np.mean(turnover) * periods_per_year)


def compute_cagr(
    net_log_returns: np.ndarray,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Compound Annual Growth Rate from daily log returns."""
    n = len(net_log_returns)
    if n == 0:
        return 0.0
    total_log_ret = float(np.sum(net_log_returns))
    years = n / float(periods_per_year)
    return float(np.exp(total_log_ret / years) - 1.0) if years > 0 else 0.0


def compute_annualized_vol(
    net_log_returns: np.ndarray,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Annualized volatility of daily log returns."""
    if len(net_log_returns) < 2:
        return 0.0
    return float(np.std(net_log_returns, ddof=1) * np.sqrt(periods_per_year))


def compute_sharpe(
    net_log_returns: np.ndarray,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Annualized Sharpe ratio (Rf = 0)."""
    if len(net_log_returns) < 2:
        return 0.0
    std = float(np.std(net_log_returns, ddof=1))
    if std < 1e-12:
        return 0.0
    return float(np.mean(net_log_returns) / std * np.sqrt(periods_per_year))


def compute_sortino(
    net_log_returns: np.ndarray,
    mar: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Annualized Sortino ratio using full-sample downside deviation around MAR=0."""
    if len(net_log_returns) < 2:
        return 0.0
    downside = np.minimum(0.0, net_log_returns - mar)
    downside_dev = float(np.sqrt(np.mean(np.square(downside))))
    if downside_dev < 1e-12:
        return 0.0
    return float((np.mean(net_log_returns) - mar) / downside_dev * np.sqrt(periods_per_year))


def compute_mdd(net_log_returns: np.ndarray) -> float:
    """Maximum Drawdown (negative fraction, e.g. -0.25) from daily log returns."""
    if len(net_log_returns) == 0:
        return 0.0
    equity = np.exp(np.cumsum(net_log_returns))
    peak = np.maximum.accumulate(equity)
    dd = (equity - peak) / peak
    return float(np.min(dd))


def compute_calmar(cagr: float, mdd: float) -> float:
    """Calmar ratio: CAGR / |MDD|."""
    if abs(mdd) < 1e-12:
        return 0.0
    return float(cagr / abs(mdd))


def compute_exposure(positions: np.ndarray) -> float:
    """Average capital deployed (mean portfolio weight in [0, 1])."""
    if len(positions) == 0:
        return 0.0
    return float(np.mean(np.clip(np.asarray(positions, dtype=np.float64), 0.0, 1.0)))


def compute_downside_hit_rate(
    actual_log_returns: np.ndarray,
    positions: np.ndarray,
) -> float:
    """Average capital kept out of market (1 - pos) on negative market days (actual < 0)."""
    neg_mask = actual_log_returns < 0.0
    if not np.any(neg_mask):
        return 0.0
    pos_clipped = np.clip(np.asarray(positions, dtype=np.float64), 0.0, 1.0)
    return float(np.mean(1.0 - pos_clipped[neg_mask]))


def compute_rmse(actual: np.ndarray, preds: np.ndarray) -> float:
    """Root Mean Squared Error between actual and predicted log returns."""
    if len(actual) == 0 or np.any(np.isnan(preds)):
        return float("nan")
    return float(np.sqrt(np.mean(np.square(actual - preds))))


def diebold_mariano_test(
    loss_benchmark: np.ndarray,
    loss_model: np.ndarray,
    h: int = 1,
) -> tuple[float, float]:
    """Harvey-Leybourne-Newbold modified Diebold-Mariano test."""
    d = np.asarray(loss_benchmark, dtype=np.float64) - np.asarray(loss_model, dtype=np.float64)
    n = len(d)
    if n < 10:
        return 0.0, 1.0
    d_mean = float(np.mean(d))
    d_var = float(np.var(d, ddof=1))
    gamma_sum = 0.0
    for k in range(1, h):
        gamma_k = float(np.mean((d[k:] - d_mean) * (d[:-k] - d_mean)))
        gamma_sum += 2.0 * (1.0 - k / h) * gamma_k
    var_d = (d_var + gamma_sum) / n
    if var_d <= 1e-18:
        return 0.0, 1.0
    dm_stat = d_mean / np.sqrt(var_d)
    correction = np.sqrt((n + 1.0 - 2.0 * h + h * (h - 1.0) / n) / n)
    dm_corr = float(dm_stat * correction)
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(dm_corr), df=n - 1)))
    return dm_corr, p_val


def evaluate_strategy(
    actual_log_returns: np.ndarray,
    positions: np.ndarray,
    preds: np.ndarray | None = None,
    cost_rate: float = TRANSACTION_COST_RATE,
    benchmark_net_returns: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute comprehensive net-of-cost performance, turnover, and risk metrics."""
    net_ret = apply_transaction_costs(actual_log_returns, positions, cost_rate=cost_rate)
    cagr = compute_cagr(net_ret)
    vol = compute_annualized_vol(net_ret)
    sharpe = compute_sharpe(net_ret)
    sortino = compute_sortino(net_ret)
    mdd = compute_mdd(net_ret)
    calmar = compute_calmar(cagr, mdd)
    exposure = compute_exposure(positions)
    downside_hit = compute_downside_hit_rate(actual_log_returns, positions)
    annual_turnover = compute_annualized_turnover(positions)
    rmse = compute_rmse(actual_log_returns, preds) if preds is not None else float("nan")
    trades = int(np.sum(np.abs(np.diff(np.concatenate([[0.0], positions]))) > 1e-9))

    dm_stat, dm_pval = (float("nan"), float("nan"))
    if benchmark_net_returns is not None:
        dm_stat, dm_pval = diebold_mariano_test(-benchmark_net_returns, -net_ret)

    return {
        "CAGR": cagr,
        "Ann_Vol": vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Calmar": calmar,
        "MDD": mdd,
        "Exposure": exposure,
        "Downside_Hit": downside_hit,
        "Annual_Turnover": annual_turnover,
        "RMSE": rmse,
        "Trades": float(trades),
        "DM_Stat_vs_BH": dm_stat,
        "DM_PVal_vs_BH": dm_pval,
    }
