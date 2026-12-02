"""End-to-end scientific experiments, MLflow logging, and production model export."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    CRISIS_REGIMES,
    DEFAULT_AVP_LAMBDA,
    FIGURES_DIR,
    LAMBDA_GRID,
    MARKETS,
    REPORTS_DIR,
    TRANSACTION_COST_RATE,
)
from src.data_loader import download_market_data
from src.features import compute_features, run_adf_stationarity_tests, save_processed_dataset
from src.metrics import (
    apply_transaction_costs,
    diebold_mariano_test,
    evaluate_strategy,
)
from src.risk_baselines import evaluate_market_var_baselines
from src.tracking import log_experiment_run
from src.walkforward import run_walkforward_benchmark, train_and_save_production_model

STRATEGIES: list[tuple[str, str, str | None]] = [
    ("Buy & Hold", "pos_BuyHold", None),
    ("Buy & Hold [Vol-Target]", "pos_BH_voltarget", None),
    ("SMA-200 Filter", "pos_SMA200", None),
    ("XGBoost (MSE) [Cal]", "pos_XGB_MSE_cal", "pred_XGB_MSE"),
    ("XGBoost (MSE) [Vol-Overlay]", "pos_XGB_MSE_overlay", "pred_XGB_MSE"),
    ("XGBoost (Huber) [Cal]", "pos_XGB_Huber_cal", "pred_XGB_Huber"),
    ("LightGBM (MSE) [Cal]", "pos_LGBM_MSE_cal", "pred_LGBM_MSE"),
    ("XGBoost (AVP) [Cal]", "pos_XGB_AVP_cal", "pred_XGB_AVP"),
    ("XGBoost (AVP) [Overlay]", "pos_XGB_AVP_overlay", "pred_XGB_AVP"),
    ("XGBoost (VN-LinEx) [Cal]", "pos_XGB_VNL_cal", "pred_XGB_VNL"),
    ("XGBoost (VN-LinEx) [Overlay]", "pos_XGB_VNL_overlay", "pred_XGB_VNL"),
    ("XGBoost (MSE) [Raw>0]", "pos_XGB_MSE_raw", "pred_XGB_MSE"),
    ("XGBoost (AVP) [Raw>0]", "pos_XGB_AVP_raw", "pred_XGB_AVP"),
]


def _summarize_window(
    oos: pd.DataFrame,
    market: str,
    regime: str,
) -> list[dict[str, object]]:
    actual = oos["Actual"].to_numpy(dtype=np.float64)
    bh_net = apply_transaction_costs(
        actual, oos["pos_BuyHold"].to_numpy(dtype=np.float64), cost_rate=TRANSACTION_COST_RATE
    )
    mse_net = apply_transaction_costs(
        actual, oos["pos_XGB_MSE_cal"].to_numpy(dtype=np.float64), cost_rate=TRANSACTION_COST_RATE
    )

    rows: list[dict[str, object]] = []
    for label, pos_col, pred_col in STRATEGIES:
        pos = oos[pos_col].to_numpy(dtype=np.float64)
        preds = oos[pred_col].to_numpy(dtype=np.float64) if pred_col else None
        metrics = evaluate_strategy(
            actual, pos, preds=preds, cost_rate=TRANSACTION_COST_RATE, benchmark_net_returns=bh_net
        )
        net_ret = apply_transaction_costs(actual, pos, cost_rate=TRANSACTION_COST_RATE)
        dm_mse_stat, dm_mse_p = diebold_mariano_test(-mse_net, -net_ret)
        rows.append(
            {
                "Market": market,
                "Regime": regime,
                "Strategy": label,
                "Days": len(oos),
                **metrics,
                "DM_Stat_vs_MSE": dm_mse_stat,
                "DM_PVal_vs_MSE": dm_mse_p,
            }
        )
    return rows


def _plot_equity_and_drawdown(oos: pd.DataFrame, market: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    actual = oos["Actual"].to_numpy(dtype=np.float64)

    plot_items = [
        ("Buy & Hold", "pos_BuyHold", "--", "#64748b"),
        ("SMA-200 Filter", "pos_SMA200", ":", "#0ea5e9"),
        ("XGBoost (MSE) [Cal]", "pos_XGB_MSE_cal", "-", "#f59e0b"),
        ("XGBoost (AVP) [Overlay]", "pos_XGB_AVP_overlay", "-", "#8b5cf6"),
        ("XGBoost (VN-LinEx) [Overlay]", "pos_XGB_VNL_overlay", "-", "#10b981"),
    ]
    for label, col, ls, color in plot_items:
        net = apply_transaction_costs(actual, oos[col].to_numpy(dtype=np.float64))
        eq = np.exp(np.cumsum(net))
        peak = np.maximum.accumulate(eq)
        dd = (eq - peak) / peak
        ax1.plot(oos.index, eq, label=label, linestyle=ls, color=color, linewidth=1.6)
        ax2.plot(oos.index, dd * 100.0, label=label, linestyle=ls, color=color, linewidth=1.3)

    ax1.set_title(f"{market} — Out-of-Sample Net Equity Curve (10 bps Cost, λ={DEFAULT_AVP_LAMBDA})")
    ax1.set_ylabel("Growth of $1")
    ax1.legend(loc="upper left", ncol=2, fontsize=9)
    ax1.grid(True, alpha=0.25)

    ax2.set_title("Drawdown (%)")
    ax2.set_ylabel("Drawdown %")
    ax2.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"equity_drawdown_{market}.png", dpi=150)
    plt.close(fig)


def _plot_pareto_and_ablation(ablation_df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    markets = list(ablation_df["Market"].unique())
    fig, axes = plt.subplots(1, len(markets), figsize=(5.5 * len(markets), 5.0))
    if len(markets) == 1:
        axes = [axes]
    for ax, market in zip(axes, markets):
        sub = ablation_df[ablation_df["Market"] == market].sort_values("Lambda")
        x = sub["MDD"].to_numpy() * 100.0
        y = sub["CAGR"].to_numpy() * 100.0
        ax.plot(x, y, "-o", color="#10b981", linewidth=2)
        for _, row in sub.iterrows():
            ax.annotate(
                f"λ={row['Lambda']:.2f}\n(Exp {row['Exposure']*100:.0f}%)",
                (row["MDD"] * 100.0, row["CAGR"] * 100.0),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=8.0,
            )
        ax.set_title(f"{market}: Return vs. MDD Pareto")
        ax.set_xlabel("Max Drawdown (%)")
        ax.set_ylabel("Net CAGR (%)")
        ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pareto_return_vs_mdd.png", dpi=150)
    plt.close(fig)


def run_all_experiments() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute ingestion, ADF, 6-strategy benchmark, lambda ablation, MLflow, and model export."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    adf_rows: list[dict[str, object]] = []
    bench_rows: list[dict[str, object]] = []
    ablation_rows: list[dict[str, object]] = []
    var_rows: list[dict[str, object]] = []

    for market_name, cfg in MARKETS.items():
        print(f"\n{'=' * 72}")
        print(f"Processing {market_name} ({cfg.ticker} + {cfg.vix_ticker})")
        raw_df = download_market_data(cfg)
        proc_df = compute_features(raw_df)
        save_processed_dataset(proc_df, market_name)

        adf = run_adf_stationarity_tests(proc_df)
        for series_name, res in adf.items():
            adf_rows.append({"Market": market_name, "Series": series_name, **res})

        oos = run_walkforward_benchmark(proc_df, avp_lambda=DEFAULT_AVP_LAMBDA)
        oos.to_parquet(REPORTS_DIR / f"oos_predictions_{market_name}.parquet")
        _plot_equity_and_drawdown(oos, market_name)
        var_rows.extend(evaluate_market_var_baselines(proc_df, oos, market_name))

        bench_rows.extend(_summarize_window(oos, market_name, "FULL_OOS"))
        for crisis_name, (start_d, end_d) in CRISIS_REGIMES.items():
            sub_oos = oos.loc[(oos.index >= start_d) & (oos.index <= end_d)]
            if len(sub_oos) >= 10:
                bench_rows.extend(_summarize_window(sub_oos, market_name, crisis_name))

        for lam in LAMBDA_GRID:
            lam_oos = run_walkforward_benchmark(proc_df, avp_lambda=lam, include_baselines=False)
            lam_oos["pred_XGB_MSE"] = oos["pred_XGB_MSE"]
            lam_oos["pos_XGB_MSE_cal"] = oos["pos_XGB_MSE_cal"]
            lam_oos["pos_XGB_MSE_overlay"] = oos["pos_XGB_MSE_overlay"]
            lam_oos.to_parquet(REPORTS_DIR / f"oos_predictions_{market_name}_lam{lam:.2f}.parquet")
            actual = lam_oos["Actual"].to_numpy(dtype=np.float64)
            preds_vnl = lam_oos["pred_XGB_VNL"].to_numpy(dtype=np.float64)
            preds_avp = lam_oos["pred_XGB_AVP"].to_numpy(dtype=np.float64)

            for mode, pos_col, preds_arr in [
                ("Overlay", "pos_XGB_VNL_overlay", preds_vnl),
                ("VNL_Calibrated", "pos_XGB_VNL_cal", preds_vnl),
                ("AVP_Overlay", "pos_XGB_AVP_overlay", preds_avp),
            ]:
                pos = lam_oos[pos_col].to_numpy(dtype=np.float64)
                m = evaluate_strategy(actual, pos, preds=preds_arr, cost_rate=TRANSACTION_COST_RATE)
                ablation_rows.append({"Market": market_name, "Lambda": lam, "Mode": mode, **m})
                if mode == "Overlay":
                    model_path = train_and_save_production_model(proc_df, market_name, lam=lam)
                    log_experiment_run(
                        run_name=f"{market_name}_VNL_lam{lam:.2f}",
                        params={"market": market_name, "lambda": lam, "mode": mode, "cost_bps": 10},
                        metrics=m,
                        artifact_paths=[model_path],
                    )

    adf_df = pd.DataFrame(adf_rows)
    bench_df = pd.DataFrame(bench_rows)
    ablation_df = pd.DataFrame(ablation_rows)
    var_df = pd.DataFrame(var_rows)

    adf_df.to_csv(REPORTS_DIR / "adf_stationarity.csv", index=False)
    bench_df.to_csv(REPORTS_DIR / "benchmark_summary.csv", index=False)
    ablation_df.to_csv(REPORTS_DIR / "lambda_ablation.csv", index=False)
    var_df.to_csv(REPORTS_DIR / "var_backtest_summary.csv", index=False)
    _plot_pareto_and_ablation(ablation_df[ablation_df["Mode"] == "Overlay"])

    return adf_df, bench_df, ablation_df


if __name__ == "__main__":
    adf_df, bench_df, ablation_df = run_all_experiments()
    print("\n=== FULL OOS BENCHMARK (10 bps transaction cost, default lam=0.5) ===")
    full_oos = bench_df[bench_df["Regime"] == "FULL_OOS"]
    cols = [
        "Market", "Strategy", "CAGR", "Sharpe", "Sortino", "MDD",
        "Exposure", "Annual_Turnover", "Trades", "DM_PVal_vs_MSE",
    ]
    print(full_oos[cols].to_string(index=False))

    print("\n=== LAMBDA ABLATION (Overlay Mode) ===")
    abl_ov = ablation_df[ablation_df["Mode"] == "Overlay"]
    print(
        abl_ov[
            ["Market", "Lambda", "CAGR", "Sharpe", "Sortino", "MDD", "Exposure", "Annual_Turnover"]
        ].to_string(index=False)
    )
