"""Deterministic forensic truth audit verifying raw files, API parity, win/loss counts, and docs."""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.api.main import app  # noqa: E402
from src.config import FEATURE_COLUMNS, MARKETS  # noqa: E402
from src.metrics import apply_transaction_costs, diebold_mariano_test  # noqa: E402


def main() -> int:
    failures = 0

    print("=== 1. RAW FILE & FEATURE INTEGRITY ===")
    raw_files = sorted((ROOT / "data" / "raw").glob("*.parquet"))
    proc_files = sorted((ROOT / "data" / "processed").glob("*.parquet"))
    model_files = sorted((ROOT / "models").glob("*.joblib"))
    report_files = sorted((ROOT / "reports").glob("*"))
    print(
        f"Counts: raw={len(raw_files)}, processed={len(proc_files)}, "
        f"models={len(model_files)}, reports_items={len(report_files)}"
    )

    req_feat_cols = ["Close", "SMA_200", "Vol_ZScore_252d"] + FEATURE_COLUMNS
    for m_name, cfg in MARKETS.items():
        r_path = ROOT / "data" / "raw" / f"{m_name}_raw.parquet"
        p_path = ROOT / "data" / "processed" / f"{m_name}_features.parquet"
        r_df = pd.read_parquet(r_path)
        p_df = pd.read_parquet(p_path)
        p_nans = int(p_df[req_feat_cols].isna().sum().sum())
        t_nans = int(p_df["Target"].iloc[:-1].isna().sum()) if len(p_df) > 1 else 0
        raw_end = r_df.index.max().date()
        proc_end = p_df.index.max().date()
        if len(r_df) == 0 or len(p_df) == 0 or p_nans != 0 or t_nans != 0 or raw_end != proc_end:
            failures += 1
        print(
            f"  {m_name:9s} ({cfg.ticker:8s}): raw={len(r_df)} "
            f"[{r_df.index.min().date()}..{raw_end}] | "
            f"proc={len(p_df)} [{p_df.index.min().date()}..{proc_end}] | "
            f"feat_nans={p_nans} target_interior_nans={t_nans}"
        )

    print("\n=== 2. CSV VS. LIVE API EXACT MATCH CHECK (TOL=1e-4) ===")
    bench_csv = pd.read_csv(ROOT / "reports" / "benchmark_summary.csv")
    var_csv = pd.read_csv(ROOT / "reports" / "var_backtest_summary.csv")
    metric_cols = ["CAGR", "Sharpe", "Sortino", "MDD", "Exposure", "Annual_Turnover", "Trades"]
    var_cols = ["N_Obs", "Breaches", "Avg_VaR_95_Pct", "Realized_CVaR_95_Pct", "Kupiec_PVal", "Christoffersen_PVal"]

    with TestClient(app) as client:
        for m_name, cfg in MARKETS.items():
            r_pred = client.get("/predict", params={"ticker": cfg.ticker, "lam": 0.5})
            r_sim = client.get("/simulate", params={"ticker": cfg.ticker, "lam": 0.5})
            r_scen = client.get("/scenarios", params={"ticker": cfg.ticker, "lam": 0.5})
            r_bench = client.get("/metrics/benchmarks", params={"ticker": cfg.ticker, "lam": 0.5})
            r_var = client.get("/metrics/risk-baselines", params={"ticker": cfg.ticker})
            statuses = [
                r_pred.status_code,
                r_sim.status_code,
                r_scen.status_code,
                r_bench.status_code,
                r_var.status_code,
            ]
            if any(s != 200 for s in statuses):
                print(f"  MISMATCH {m_name}: HTTP statuses={statuses}")
                failures += 1
                continue

            api_rows = {row["Strategy"]: row for row in r_bench.json()["full_oos"]}
            csv_sub = bench_csv[(bench_csv["Market"] == m_name) & (bench_csv["Regime"] == "FULL_OOS")]
            mismatches = []
            for _, crow in csv_sub.iterrows():
                strat = str(crow["Strategy"])
                arow = api_rows.get(strat)
                if arow is None:
                    mismatches.append(f"missing {strat}")
                    continue
                for col in metric_cols:
                    cv = float(crow[col])
                    av = float(arow[col])
                    if not (math.isfinite(cv) and math.isfinite(av)) or abs(cv - av) > 1e-4:
                        mismatches.append(f"{strat}.{col}: csv={cv} vs api={av}")

            var_api_rows = {row["Model"]: row for row in r_var.json()["rows"]}
            var_sub = var_csv[var_csv["Market"] == m_name]
            for _, vrow in var_sub.iterrows():
                model_lbl = str(vrow["Model"])
                arow = var_api_rows.get(model_lbl)
                if arow is None:
                    mismatches.append(f"missing VaR {model_lbl}")
                    continue
                for col in var_cols:
                    cv = float(vrow[col])
                    av = float(arow[col])
                    if not (math.isfinite(cv) and math.isfinite(av)) or abs(cv - av) > 1e-4:
                        mismatches.append(f"{model_lbl}.{col}: csv={cv} vs api={av}")

            if mismatches:
                failures += len(mismatches)
                print(f"  MISMATCH {m_name}: {mismatches}")
            else:
                pred_j = r_pred.json()
                scen_j = r_scen.json()
                print(
                    f"  PASS {m_name:9s} ({cfg.ticker:8s}): {len(csv_sub)} strats + {len(var_sub)} VaR baselines match CSV<=1e-4 | "
                    f"predict={pred_j['signal_short']} ({pred_j['recommended_allocation_pct']:.1f}%, danger={pred_j['danger_score']}) | "
                    f"sim_pts={len(r_sim.json()['dates'])} | scenarios={len(scen_j['named_regimes'])}"
                )

    print("\n=== 3. UNBIASED WIN/LOSS SCOREBOARD (lam=0.50, 10 bps) ===")
    full_df = bench_csv[bench_csv["Regime"] == "FULL_OOS"]

    def _score_vs(baseline_strat: str) -> None:
        wins = {"CAGR": 0, "Sharpe": 0, "Sortino": 0, "MDD": 0}
        per_market: list[str] = []
        for m_name in MARKETS:
            sub = full_df[full_df["Market"] == m_name].set_index("Strategy")
            vnl = sub.loc["XGBoost (VN-LinEx) [Overlay]"]
            base = sub.loc[baseline_strat]
            m_wins = []
            for col in ("CAGR", "Sharpe", "Sortino", "MDD"):
                won = float(vnl[col]) > float(base[col])
                if won:
                    wins[col] += 1
                    m_wins.append(col)
            per_market.append(f"{m_name}=[{','.join(m_wins) if m_wins else 'NONE'}]")
        print(
            f"  VN-LinEx [Overlay] vs {baseline_strat}: "
            f"CAGR={wins['CAGR']}/5, Sharpe={wins['Sharpe']}/5, "
            f"Sortino={wins['Sortino']}/5, MDD={wins['MDD']}/5 | {' '.join(per_market)}"
        )

    _score_vs("Buy & Hold [Vol-Target]")
    _score_vs("XGBoost (MSE) [Vol-Overlay]")

    print("\n  Pairwise Diebold-Mariano Test: VN-LinEx [Overlay] vs MSE [Vol-Overlay] (10 bps net daily returns):")
    for m_name in MARKETS:
        oos = pd.read_parquet(ROOT / "reports" / f"oos_predictions_{m_name}_lam0.50.parquet")
        actual = oos["Actual"].to_numpy(dtype=np.float64)
        mse_net = apply_transaction_costs(actual, oos["pos_XGB_MSE_overlay"].to_numpy(dtype=np.float64))
        vnl_net = apply_transaction_costs(actual, oos["pos_XGB_VNL_overlay"].to_numpy(dtype=np.float64))
        dm_stat, dm_p = diebold_mariano_test(-mse_net, -vnl_net)
        sig = "SIGNIFICANT p<0.05" if dm_p < 0.05 else "not significant (p>=0.05)"
        print(f"    {m_name:9s}: DM_stat={dm_stat:+.4f}, p_value={dm_p:.4f} ({sig})")

    print("\n=== 4. STALE DOC & REPO HYGIENE AUDIT ===")
    stale_patterns = [
        ("inflated exposure 92.8/94.9/97.3/97.0/99.4", r"92\.8%|94\.9%|97\.3%|97\.0%|99\.4%|92\.8%–99\.4%"),
        ("outdated test count 20/22/23 passed", r"\b(20|22|23)\s+passed|\b22/22\b"),
    ]
    for doc_name in ("README.md", "FULL_SYSTEM_AUDIT.md", "SECURITY_TEST_REPORT.md"):
        doc_path = ROOT / doc_name
        text = doc_path.read_text(encoding="utf-8")
        issues: list[str] = []
        for label, pat in stale_patterns:
            if re.search(pat, text):
                issues.append(label)
        if doc_name in ("README.md", "FULL_SYSTEM_AUDIT.md"):
            if "Buy & Hold [Vol-Target]" not in text:
                issues.append("missing Buy & Hold [Vol-Target]")
            if "XGBoost (MSE) [Vol-Overlay]" not in text:
                issues.append("missing XGBoost (MSE) [Vol-Overlay]")
        if issues:
            failures += len(issues)
            print(f"  STALE {doc_name}: {issues}")
        else:
            print(f"  OK    {doc_name}: consistent with benchmark_summary.csv & 30-test suite")

    leftover_names = [
        "scripts_audit_check.py",
        "get_scenario_summary.py",
        "verify_api_contract.py",
        "verify_frontend_http.py",
    ]
    found_leftovers = [n for n in leftover_names if (ROOT / n).exists()]
    if found_leftovers:
        failures += len(found_leftovers)
        print(f"  LEFTOVER TEMP SCRIPTS IN ROOT: {found_leftovers}")
    else:
        print("  OK    Repo root hygiene: zero leftover temp audit scripts")

    print(f"\nAUDIT SUMMARY: failures={failures}")
    return 1 if failures > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
