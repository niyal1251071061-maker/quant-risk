"""Strictly causal classical 95% VaR baselines and Kupiec/Christoffersen VaR backtests."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, signal, stats

from src.config import TRANSACTION_COST_RATE
from src.metrics import apply_transaction_costs


def _garch_variance_path(
    r: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
    init_var: float,
) -> tuple[np.ndarray, float]:
    """Compute in-sample h_t = P(r_t^2 | F_{t-1}) and next-step h_{N | N-1}."""
    n = len(r)
    if n == 0:
        return np.array([], dtype=np.float64), init_var
    if n == 1:
        h = np.array([init_var], dtype=np.float64)
        next_var = omega + alpha * (r[0] ** 2) + beta * init_var
        return h, float(max(next_var, 1e-12))

    # h[0] = init_var; for t >= 1, h[t] = omega + alpha * r[t-1]^2 + beta * h[t-1]
    inputs = omega + alpha * np.square(r[:-1])
    h_tail, _ = signal.lfilter(
        [1.0],
        [1.0, -beta],
        inputs,
        zi=np.array([beta * init_var], dtype=np.float64),
    )
    h = np.maximum(np.concatenate([[init_var], h_tail]), 1e-12)
    next_var = float(max(omega + alpha * (r[-1] ** 2) + beta * h[-1], 1e-12))
    return h, next_var


def _fit_garch11_qmle(r_train: np.ndarray) -> tuple[float, float, float]:
    """Fit zero-mean GARCH(1,1) Gaussian QMLE parameters strictly on historical slice."""
    centered = r_train - float(np.mean(r_train))
    sample_var = float(max(np.var(centered, ddof=1) if len(centered) > 1 else 1e-4, 1e-10))
    init_var = float(
        np.var(centered[: min(20, len(centered))], ddof=1) if len(centered) >= 5 else sample_var
    )
    init_var = max(init_var, 1e-10)

    def _neg_loglik(theta: np.ndarray) -> float:
        w_ratio, alpha, beta = float(theta[0]), float(theta[1]), float(theta[2])
        if alpha + beta >= 0.995 or alpha < 0.005 or beta < 0.40 or w_ratio <= 1e-6:
            return 1e12
        omega = w_ratio * sample_var
        h, _ = _garch_variance_path(centered, omega, alpha, beta, init_var)
        return float(0.5 * np.sum(np.log(h) + np.square(centered) / h))

    # Parameterize omega as w_ratio * sample_var for scale-invariant optimization
    x0 = np.array([0.05, 0.08, 0.87], dtype=np.float64)
    bounds = [(1e-4, 0.50), (0.01, 0.35), (0.50, 0.98)]
    res = optimize.minimize(
        _neg_loglik,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 60, "ftol": 1e-7},
    )
    if res.success and np.all(np.isfinite(res.x)):
        w_ratio, alpha, beta = float(res.x[0]), float(res.x[1]), float(res.x[2])
        if alpha + beta < 0.995:
            return max(w_ratio * sample_var, 1e-12), alpha, beta

    # RiskMetrics-like stationary fallback if optimizer does not converge
    return max(0.02 * sample_var, 1e-12), 0.06, 0.92


def forecast_historical_var(
    returns: np.ndarray,
    window: int = 252,
    alpha: float = 0.05,
    min_periods: int = 20,
) -> np.ndarray:
    """Strictly causal trailing empirical quantile 1-day VaR forecast at each bar t."""
    r = np.asarray(returns, dtype=np.float64)
    if len(r) == 0:
        return np.array([], dtype=np.float64)
    return (
        pd.Series(r)
        .rolling(window=window, min_periods=min_periods)
        .quantile(alpha)
        .to_numpy(dtype=np.float64)
    )


def forecast_parametric_normal_var(
    returns: np.ndarray,
    window: int = 252,
    alpha: float = 0.05,
    min_periods: int = 20,
) -> np.ndarray:
    """Strictly causal rolling Gaussian mean + z_alpha * std 1-day VaR forecast at each bar t."""
    r = np.asarray(returns, dtype=np.float64)
    if len(r) == 0:
        return np.array([], dtype=np.float64)
    s = pd.Series(r)
    mu = s.rolling(window=window, min_periods=min_periods).mean().to_numpy(dtype=np.float64)
    sigma = s.rolling(window=window, min_periods=min_periods).std(ddof=1).to_numpy(dtype=np.float64)
    z = float(stats.norm.ppf(alpha))
    return mu + z * np.maximum(sigma, 1e-8)


def forecast_ewma_var(
    returns: np.ndarray,
    decay: float = 0.94,
    alpha: float = 0.05,
    min_periods: int = 20,
) -> np.ndarray:
    """Strictly causal RiskMetrics EWMA variance-scaled 1-day VaR forecast at bar t for t+1."""
    r = np.asarray(returns, dtype=np.float64)
    n = len(r)
    if n == 0:
        return np.array([], dtype=np.float64)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < min_periods:
        return out

    init_var = float(max(np.var(r[:min_periods], ddof=1), 1e-10))
    sigma2 = init_var
    z = float(stats.norm.ppf(alpha))
    # Initialize recursion up to index min_periods - 1 strictly from r[:min_periods]
    for t in range(min_periods):
        sigma2 = decay * sigma2 + (1.0 - decay) * (r[t] ** 2)
    out[min_periods - 1] = z * np.sqrt(max(sigma2, 1e-12))
    for t in range(min_periods, n):
        sigma2 = decay * sigma2 + (1.0 - decay) * (r[t] ** 2)
        out[t] = z * np.sqrt(max(sigma2, 1e-12))
    return out


def forecast_garch11_var(
    returns: np.ndarray,
    refit_every: int = 63,
    min_train: int = 252,
    alpha: float = 0.05,
) -> np.ndarray:
    """Strictly causal expanding-window GARCH(1,1) 1-day VaR forecast at bar t for t+1."""
    r = np.asarray(returns, dtype=np.float64)
    n = len(r)
    if n == 0:
        return np.array([], dtype=np.float64)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < min_train:
        return out

    z = float(stats.norm.ppf(alpha))
    omega = 1e-6
    g_alpha = 0.06
    g_beta = 0.92
    sigma2 = float(max(np.var(r[:min_train], ddof=1), 1e-10))
    mu = 0.0

    for t in range(min_train - 1, n):
        if (t - (min_train - 1)) % refit_every == 0:
            hist = r[: t + 1]
            mu = float(np.mean(hist))
            omega, g_alpha, g_beta = _fit_garch11_qmle(hist)
            centered_hist = hist - mu
            init_v = float(max(np.var(centered_hist[:20], ddof=1), 1e-10))
            _, next_v = _garch_variance_path(centered_hist, omega, g_alpha, g_beta, init_v)
            sigma2 = next_v
        else:
            eps_sq = float((r[t] - mu) ** 2)
            sigma2 = float(max(omega + g_alpha * eps_sq + g_beta * sigma2, 1e-12))
        out[t] = mu + z * np.sqrt(sigma2)
    return out


def kupiec_pof_test(breaches: np.ndarray, alpha: float = 0.05) -> dict[str, Any]:
    """Kupiec (1995) Proportion-of-Failures unconditional coverage likelihood ratio test."""
    b = np.asarray(breaches, dtype=np.int64)
    n = len(b)
    if n == 0:
        return {"n_obs": 0, "breaches": 0, "lr_uc": 0.0, "p_value": 1.0, "passed": True}
    x = int(np.sum(b == 1))
    p_hat = x / float(n)
    if x == 0 or x == n:
        ll_unrest = n * np.log(1.0)
    else:
        ll_unrest = (n - x) * np.log(1.0 - p_hat) + x * np.log(p_hat)
    ll_rest = (n - x) * np.log(1.0 - alpha) + x * np.log(alpha)
    lr_uc = float(max(0.0, -2.0 * (ll_rest - ll_unrest)))
    p_val = float(stats.chi2.sf(lr_uc, df=1))
    return {
        "n_obs": n,
        "breaches": x,
        "lr_uc": lr_uc,
        "p_value": p_val,
        "passed": bool(p_val >= 0.05),
    }


def christoffersen_test(breaches: np.ndarray, alpha: float = 0.05) -> dict[str, Any]:
    """Christoffersen (1998) Markov independence & conditional coverage VaR tests."""
    b = np.asarray(breaches, dtype=np.int64)
    kup = kupiec_pof_test(b, alpha=alpha)
    if len(b) < 2:
        return {
            "lr_ind": 0.0,
            "lr_cc": float(kup["lr_uc"]),
            "p_ind": 1.0,
            "p_cc": float(kup["p_value"]),
            "passed": bool(kup["passed"]),
        }

    prev_b = b[:-1]
    curr_b = b[1:]
    n00 = int(np.sum((prev_b == 0) & (curr_b == 0)))
    n01 = int(np.sum((prev_b == 0) & (curr_b == 1)))
    n10 = int(np.sum((prev_b == 1) & (curr_b == 0)))
    n11 = int(np.sum((prev_b == 1) & (curr_b == 1)))

    def _safe_term(count: int, prob: float) -> float:
        if count == 0:
            return 0.0
        return float(count * np.log(max(prob, 1e-12)))

    n0 = n00 + n01
    n1 = n10 + n11
    n_tot = n0 + n1
    pi = (n01 + n11) / float(max(n_tot, 1))
    pi0 = n01 / float(n0) if n0 > 0 else pi
    pi1 = n11 / float(n1) if n1 > 0 else pi

    ll_null = _safe_term(n00 + n10, 1.0 - pi) + _safe_term(n01 + n11, pi)
    ll_alt = (
        _safe_term(n00, 1.0 - pi0)
        + _safe_term(n01, pi0)
        + _safe_term(n10, 1.0 - pi1)
        + _safe_term(n11, pi1)
    )
    lr_ind = float(max(0.0, -2.0 * (ll_null - ll_alt)))
    lr_cc = float(kup["lr_uc"] + lr_ind)
    p_ind = float(stats.chi2.sf(lr_ind, df=1))
    p_cc = float(stats.chi2.sf(lr_cc, df=2))
    return {
        "lr_ind": lr_ind,
        "lr_cc": lr_cc,
        "p_ind": p_ind,
        "p_cc": p_cc,
        "passed": bool(p_cc >= 0.05),
    }


def _summarize_var_series(
    market_name: str,
    model_name: str,
    realized_simple: np.ndarray,
    var_95_forecast: np.ndarray,
    alpha: float = 0.05,
) -> dict[str, Any]:
    mask = np.isfinite(realized_simple) & np.isfinite(var_95_forecast)
    r_eval = realized_simple[mask]
    v_eval = var_95_forecast[mask]
    breaches = (r_eval < v_eval).astype(np.int64)
    kup = kupiec_pof_test(breaches, alpha=alpha)
    chr_res = christoffersen_test(breaches, alpha=alpha)

    q05 = float(np.quantile(r_eval, alpha)) if len(r_eval) > 0 else 0.0
    tail = r_eval[r_eval <= q05]
    realized_cvar = float(np.mean(tail) * 100.0) if len(tail) > 0 else 0.0
    n_obs = int(kup["n_obs"])
    n_br = int(kup["breaches"])

    return {
        "Market": market_name,
        "Model": model_name,
        "N_Obs": n_obs,
        "Breaches": n_br,
        "Expected_Rate_Pct": round(alpha * 100.0, 2),
        "Observed_Rate_Pct": round((n_br / float(max(n_obs, 1))) * 100.0, 2),
        "Avg_VaR_95_Pct": round(float(np.mean(v_eval) * 100.0), 3) if n_obs > 0 else 0.0,
        "Realized_CVaR_95_Pct": round(realized_cvar, 3),
        "Kupiec_LR": round(float(kup["lr_uc"]), 4),
        "Kupiec_PVal": round(float(kup["p_value"]), 4),
        "Kupiec_Pass": bool(kup["passed"]),
        "Christoffersen_LR_Ind": round(float(chr_res["lr_ind"]), 4),
        "Christoffersen_LR_CC": round(float(chr_res["lr_cc"]), 4),
        "Christoffersen_PVal": round(float(chr_res["p_cc"]), 4),
        "Christoffersen_Pass": bool(chr_res["passed"]),
    }


def evaluate_market_var_baselines(
    proc_df: pd.DataFrame,
    oos_df: pd.DataFrame,
    market_name: str,
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Compute strictly causal 95% 1-day VaR forecasts & Kupiec/Christoffersen backtests."""
    full_simple = np.expm1(proc_df["Log_Return_1d"].to_numpy(dtype=np.float64))
    idx = proc_df.index

    var_hist = pd.Series(forecast_historical_var(full_simple, alpha=alpha), index=idx)
    var_norm = pd.Series(forecast_parametric_normal_var(full_simple, alpha=alpha), index=idx)
    var_ewma = pd.Series(forecast_ewma_var(full_simple, decay=0.94, alpha=alpha), index=idx)
    var_garch = pd.Series(forecast_garch11_var(full_simple, refit_every=63, alpha=alpha), index=idx)

    oos_idx = oos_df.index
    r_oos = np.expm1(oos_df["Actual"].to_numpy(dtype=np.float64))

    rows: list[dict[str, Any]] = [
        _summarize_var_series(
            market_name,
            "Historical VaR (252d, 95%)",
            r_oos,
            var_hist.reindex(oos_idx).to_numpy(dtype=np.float64),
            alpha=alpha,
        ),
        _summarize_var_series(
            market_name,
            "Parametric Normal VaR (252d, 95%)",
            r_oos,
            var_norm.reindex(oos_idx).to_numpy(dtype=np.float64),
            alpha=alpha,
        ),
        _summarize_var_series(
            market_name,
            "EWMA RiskMetrics (λ=0.94, 95%)",
            r_oos,
            var_ewma.reindex(oos_idx).to_numpy(dtype=np.float64),
            alpha=alpha,
        ),
        _summarize_var_series(
            market_name,
            "GARCH(1,1) Causal VaR (95%)",
            r_oos,
            var_garch.reindex(oos_idx).to_numpy(dtype=np.float64),
            alpha=alpha,
        ),
    ]

    # Portfolio VaR for QuantRisk VN-LinEx [Overlay] using strictly past realized portfolio returns
    vnl_col = "pos_XGB_VNL_overlay" if "pos_XGB_VNL_overlay" in oos_df.columns else "pos_XGB_AVP_overlay"
    port_net_log = apply_transaction_costs(
        oos_df["Actual"].to_numpy(dtype=np.float64),
        oos_df[vnl_col].to_numpy(dtype=np.float64),
        cost_rate=TRANSACTION_COST_RATE,
    )
    r_port = np.expm1(port_net_log)
    # Shift by 1 so forecast at step i uses ONLY realized portfolio returns up to i - 1
    ewma_port_raw = forecast_ewma_var(r_port, decay=0.94, alpha=alpha, min_periods=20)
    var_port_causal = np.concatenate([[np.nan], ewma_port_raw[:-1]]) if len(r_port) > 0 else np.array([])
    rows.append(
        _summarize_var_series(
            market_name,
            "QuantRisk VN-LinEx [Overlay] (95% EWMA)",
            r_port,
            var_port_causal,
            alpha=alpha,
        )
    )
    return rows
