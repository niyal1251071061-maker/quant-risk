"use client";

import React, { useEffect, useMemo, useState } from "react";
import {
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from "recharts";
import { fetchBenchmarks } from "@/lib/api";
import type { BenchmarksResponse, LamValue } from "@/lib/types";
import { fmtPct, fmtRatio, safeFixed } from "@/lib/utils";

interface ComparisonTabProps {
  ticker: string;
  lam: LamValue;
  isQuantMode: boolean;
}

const SIMPLE_STRATEGIES = new Set([
  "Buy & Hold",
  "Buy & Hold [Vol-Target]",
  "SMA-200 Filter",
  "XGBoost (MSE) [Vol-Overlay]",
  "XGBoost (VN-LinEx) [Overlay]",
]);

const TOOLTIPS: Record<string, string> = {
  CAGR: "Compound Annual Growth Rate — annualized net return over the out-of-sample period.",
  Sharpe: "Risk-adjusted return: mean net return / annualized volatility. Higher is better.",
  Sortino: "Downside-risk-adjusted return: penalizes only negative volatility. Higher is better.",
  MDD: "Maximum Drawdown — largest peak-to-trough percentage drop. Smaller loss magnitude is better.",
  "Exposure %":
    "Average fraction of capital deployed in equities across the out-of-sample window (mean continuous weight).",
  Turnover: "Annualized position turnover (10 bps cost deducted on every change). Lower is cleaner.",
  Calmar: "CAGR divided by |MDD|. Reward per unit of worst historical drawdown.",
  Trades: "Total number of position switches across the out-of-sample window.",
};

const LAM_COLORS: Record<number, string> = {
  0.0: "#94a3b8",
  0.25: "#60a5fa",
  0.5: "#34d399",
  1.0: "#fbbf24",
  2.5: "#fb7185",
};

export default function ComparisonTab({
  ticker,
  lam,
  isQuantMode,
}: ComparisonTabProps) {
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null);
  const [loadedKey, setLoadedKey] = useState<string>("");
  const [errorState, setErrorState] = useState<{ key: string; message: string } | null>(null);

  const reqKey = `${ticker}:${lam}`;
  const loading = loadedKey !== reqKey && errorState?.key !== reqKey;
  const error = errorState?.key === reqKey ? errorState.message : null;

  useEffect(() => {
    let cancelled = false;
    fetchBenchmarks(ticker, lam)
      .then((b) => {
        if (cancelled) return;
        setBenchmarks(b);
        setErrorState(null);
        setLoadedKey(reqKey);
      })
      .catch((e: Error) => {
        if (!cancelled) setErrorState({ key: reqKey, message: e.message });
      });
    return () => {
      cancelled = true;
    };
  }, [ticker, lam, reqKey]);

  const rows = useMemo(() => {
    if (!benchmarks) return [];
    return isQuantMode
      ? benchmarks.full_oos
      : benchmarks.full_oos.filter((r) => SIMPLE_STRATEGIES.has(r.Strategy));
  }, [benchmarks, isQuantMode]);

  const bestStats = useMemo(() => {
    if (!rows.length) return { sharpe: -Infinity, sortino: -Infinity, mdd: -Infinity };
    return {
      sharpe: Math.max(...rows.map((r) => r.Sharpe)),
      sortino: Math.max(...rows.map((r) => r.Sortino)),
      // MDD is negative, so least severe drawdown is the highest number (closest to 0)
      mdd: Math.max(...rows.map((r) => r.MDD)),
    };
  }, [rows]);

  const paretoData = useMemo(() => {
    if (!benchmarks) return [];
    return benchmarks.lambda_ablation
      .filter((r) => r.Mode === "Overlay")
      .sort((a, b) => a.Lambda - b.Lambda)
      .map((r) => ({
        cagr: Math.round((Number(r.CAGR) || 0) * 10000) / 100,
        mddAbs: Math.round(Math.abs(Number(r.MDD) || 0) * 10000) / 100,
        sharpe: Math.round((Number(r.Sharpe) || 0) * 1000) / 1000,
        exposure: Math.round((Number(r.Exposure) || 0) * 1000) / 10,
        lam: Number(r.Lambda) || 0,
        label: `λ=${safeFixed(r.Lambda, 2, "0.00")}`,
      }));
  }, [benchmarks]);

  if (loading) {
    return (
      <div className="space-y-4 animate-pulse">
        <div className="h-64 bg-slate-900 border border-slate-800 rounded-xl" />
        <div className="h-72 bg-slate-900 border border-slate-800 rounded-xl" />
      </div>
    );
  }
  if (error) {
    return (
      <div className="bg-rose-950/30 border border-rose-500/40 rounded-xl p-6 text-rose-300 text-sm font-mono">
        {error}
      </div>
    );
  }
  if (!benchmarks) return null;

  return (
    <div className="space-y-6">
      {/* Full OOS Benchmark table */}
      <div className="bg-[#111827] border border-slate-800 rounded-xl overflow-hidden shadow-sm">
        <div className="px-5 py-3.5 border-b border-slate-800 flex items-center justify-between flex-wrap gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">
              Walk-Forward Out-of-Sample Benchmark — {benchmarks.market} ({ticker})
            </h2>
            <p className="text-xs text-slate-400">
              Fixed λ = 0.50 reference benchmark (net of 10 bps cost); inspect λ = 0.00–2.50 in the Pareto chart below. Best Sharpe, Sortino, and lowest Drawdown are highlighted.
            </p>
          </div>
          {!isQuantMode && (
            <span className="text-xs text-slate-400 bg-slate-900 border border-slate-700 rounded-full px-3 py-1">
              Showing 5 core strategies • Switch to Quant Mode for all {benchmarks.full_oos.length}
            </span>
          )}
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="bg-slate-900/70 border-b border-slate-800">
                <th className="text-left px-4 py-3 text-slate-300 font-semibold whitespace-nowrap">
                  Strategy
                </th>
                {Object.keys(TOOLTIPS).map((col) => (
                  <th
                    key={col}
                    className="text-right px-3 py-3 text-slate-300 font-semibold whitespace-nowrap"
                  >
                    <span className="inline-flex items-center justify-end gap-1 group relative">
                      <span>{col}</span>
                      <button
                        type="button"
                        aria-label={`Explain ${col}`}
                        className="w-3.5 h-3.5 rounded-full border border-slate-600 bg-slate-800 text-slate-400 hover:text-white inline-flex items-center justify-center text-[9px] font-bold cursor-help"
                      >
                        i
                      </button>
                      <span className="absolute top-full right-0 mt-1.5 w-56 bg-[#1e293b] border border-slate-600 text-slate-200 rounded-lg p-2.5 shadow-xl opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 pointer-events-none z-50 font-normal text-left leading-relaxed whitespace-normal">
                        {TOOLTIPS[col]}
                      </span>
                    </span>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, i) => {
                const isVnlOverlay = r.Strategy.includes("VN-LinEx") && r.Strategy.includes("Overlay");
                const isBestSharpe = Math.abs(r.Sharpe - bestStats.sharpe) < 1e-6;
                const isBestSortino = Math.abs(r.Sortino - bestStats.sortino) < 1e-6;
                const isBestMdd = Math.abs(r.MDD - bestStats.mdd) < 1e-6;
                return (
                  <tr
                    key={`${r.Strategy}-${i}`}
                    className={`border-t border-slate-800/80 ${
                      isVnlOverlay ? "bg-emerald-950/15" : "hover:bg-slate-800/30"
                    }`}
                  >
                    <td className="px-4 py-2.5 text-slate-100 font-medium whitespace-nowrap">
                      {r.Strategy}
                      {isVnlOverlay && (
                        <span className="ml-2 text-[10px] font-semibold bg-emerald-600/90 text-white px-2 py-0.5 rounded-full">
                          VN-LinEx
                        </span>
                      )}
                    </td>
                    <td
                      className={`px-3 py-2.5 text-right font-mono whitespace-nowrap ${
                        r.CAGR >= 0 ? "text-emerald-400" : "text-rose-400"
                      }`}
                    >
                      {fmtPct(r.CAGR)}
                    </td>
                    <td
                      className={`px-3 py-2.5 text-right font-mono whitespace-nowrap ${
                        isBestSharpe ? "text-emerald-300 font-bold" : "text-slate-200"
                      }`}
                    >
                      {fmtRatio(r.Sharpe)}
                    </td>
                    <td
                      className={`px-3 py-2.5 text-right font-mono whitespace-nowrap ${
                        isBestSortino ? "text-emerald-300 font-bold" : "text-slate-200"
                      }`}
                    >
                      {fmtRatio(r.Sortino)}
                    </td>
                    <td
                      className={`px-3 py-2.5 text-right font-mono whitespace-nowrap ${
                        isBestMdd ? "text-emerald-300 font-bold" : "text-rose-400"
                      }`}
                    >
                      {fmtPct(r.MDD, 2, false)}
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono text-slate-300 whitespace-nowrap">
                      {fmtPct(r.Exposure, 1, false)}
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono text-slate-300 whitespace-nowrap">
                      {safeFixed(r.Annual_Turnover, 2)}x
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono text-slate-300 whitespace-nowrap">
                      {fmtRatio(r.Calmar)}
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono text-slate-400 whitespace-nowrap">
                      {Math.round(r.Trades)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="px-5 py-3 border-t border-slate-800/80 bg-slate-900/40 text-xs text-slate-300 leading-relaxed">
          <span className="font-semibold text-emerald-400">Risk-Reduction Attribution: </span>
          Comparing <span className="font-mono text-slate-100">Buy &amp; Hold</span> →{" "}
          <span className="font-mono text-sky-300">Buy &amp; Hold [Vol-Target]</span> →{" "}
          <span className="font-mono text-purple-300">XGBoost (MSE) [Vol-Overlay]</span> →{" "}
          <span className="font-mono text-emerald-300">XGBoost (VN-LinEx) [Overlay]</span> isolates how much
          drawdown reduction comes from causal volatility scaling versus asymmetric VN-LinEx return forecasting.
        </div>
      </div>

      {/* Classical Risk Baselines & VaR Backtests */}
      {benchmarks.var_backtest && benchmarks.var_backtest.length > 0 && (
        <div className="bg-[#111827] border border-slate-800 rounded-xl overflow-hidden shadow-sm">
          <div className="px-5 py-3.5 border-b border-slate-800 flex items-center justify-between flex-wrap gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                Classical Risk Baselines &amp; 95% VaR Backtest (Kupiec POF &amp; Christoffersen)
              </h3>
              <p className="text-xs text-slate-400">
                Strictly causal 1-day 95% Value-at-Risk (expected breach rate = 5.00%). Passing Kupiec &amp; Christoffersen (p ≥ 0.05) validates unbiased, non-clustered tail coverage.
              </p>
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="bg-slate-900/70 border-b border-slate-800">
                  <th className="text-left px-4 py-2.5 text-slate-300 font-semibold">Risk Model</th>
                  <th className="text-right px-3 py-2.5 text-slate-300 font-semibold">Breaches / N</th>
                  <th className="text-right px-3 py-2.5 text-slate-300 font-semibold">Obs vs Exp %</th>
                  <th className="text-right px-3 py-2.5 text-slate-300 font-semibold">Avg 95% VaR</th>
                  <th className="text-right px-3 py-2.5 text-slate-300 font-semibold">Realized CVaR</th>
                  <th className="text-right px-3 py-2.5 text-slate-300 font-semibold">Kupiec POF (p)</th>
                  <th className="text-right px-4 py-2.5 text-slate-300 font-semibold">Christoffersen CC (p)</th>
                </tr>
              </thead>
              <tbody>
                {benchmarks.var_backtest.map((v, idx) => {
                  const isQuantRisk = v.Model.includes("QuantRisk");
                  return (
                    <tr
                      key={`${v.Model}-${idx}`}
                      className={`border-t border-slate-800/80 ${
                        isQuantRisk ? "bg-emerald-950/15" : "hover:bg-slate-800/30"
                      }`}
                    >
                      <td className="px-4 py-2.5 text-slate-100 font-medium whitespace-nowrap">
                        {v.Model}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono text-slate-300 whitespace-nowrap">
                        {v.Breaches} / {v.N_Obs}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono text-slate-300 whitespace-nowrap">
                        {safeFixed(v.Observed_Rate_Pct, 2)}% / {safeFixed(v.Expected_Rate_Pct, 2)}%
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono text-amber-300 whitespace-nowrap">
                        {safeFixed(v.Avg_VaR_95_Pct, 2)}%
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono text-rose-400 whitespace-nowrap">
                        {safeFixed(v.Realized_CVaR_95_Pct, 2)}%
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono whitespace-nowrap">
                        <span
                          className={`px-2 py-0.5 rounded-full border text-[10px] ${
                            v.Kupiec_Pass
                              ? "border-emerald-500/40 bg-emerald-950/40 text-emerald-300"
                              : "border-rose-500/40 bg-rose-950/40 text-rose-300"
                          }`}
                        >
                          {safeFixed(v.Kupiec_PVal, 3)} • {v.Kupiec_Pass ? "PASS" : "FAIL"}
                        </span>
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono whitespace-nowrap">
                        <span
                          className={`px-2 py-0.5 rounded-full border text-[10px] ${
                            v.Christoffersen_Pass
                              ? "border-emerald-500/40 bg-emerald-950/40 text-emerald-300"
                              : "border-rose-500/40 bg-rose-950/40 text-rose-300"
                          }`}
                        >
                          {safeFixed(v.Christoffersen_PVal, 3)} • {v.Christoffersen_Pass ? "PASS" : "FAIL"}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Lambda Pareto scatter */}
      {paretoData.length > 0 && (
        <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 shadow-sm">
          <div className="flex items-center justify-between flex-wrap gap-2 mb-1">
            <h3 className="text-sm font-semibold text-slate-100">
              λ Pareto Front (Overlay Mode) — Net CAGR vs. Max Drawdown
            </h3>
            <span className="text-xs text-slate-400">
              Top-left = highest return with lowest drawdown
            </span>
          </div>
          <p className="text-xs text-slate-400 mb-4">
            Each point represents one AVP asymmetry level (λ = 0.00, 0.25, 0.50, 1.00, 2.50).
          </p>

          <div className="w-full" style={{ height: 280 }}>
            <ResponsiveContainer width="100%" height={280}>
              <ScatterChart margin={{ top: 12, right: 24, left: 10, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="mddAbs"
                  name="Max Drawdown Magnitude"
                  type="number"
                  domain={["auto", "auto"]}
                  tick={{ fontSize: 11, fill: "#94a3b8" }}
                  tickLine={false}
                  tickFormatter={(v: number) => `${safeFixed(v, 0, "0")}%`}
                  label={{
                    value: "Max Drawdown Magnitude (%, lower is safer)",
                    position: "insideBottom",
                    offset: -12,
                    fill: "#94a3b8",
                    fontSize: 11,
                  }}
                />
                <YAxis
                  dataKey="cagr"
                  name="Net CAGR"
                  type="number"
                  domain={["auto", "auto"]}
                  tick={{ fontSize: 11, fill: "#94a3b8" }}
                  tickLine={false}
                  tickFormatter={(v: number) => `${safeFixed(v, 1, "0")}%`}
                  label={{
                    value: "Net CAGR (%)",
                    angle: -90,
                    position: "insideLeft",
                    fill: "#94a3b8",
                    fontSize: 11,
                  }}
                />
                <Tooltip
                  cursor={{ strokeDasharray: "3 3", stroke: "#475569" }}
                  content={({ payload }) => {
                    if (!payload || !payload.length) return null;
                    const d = payload[0].payload as (typeof paretoData)[0];
                    return (
                      <div className="bg-[#0f172a] border border-slate-600 rounded-lg p-2.5 text-xs text-slate-200 shadow-xl space-y-0.5">
                        <div className="font-bold text-emerald-400">{d.label}</div>
                        <div>Net CAGR: {safeFixed(d.cagr, 2)}%</div>
                        <div>Max Drawdown: -{safeFixed(d.mddAbs, 2)}%</div>
                        <div>Sharpe: {safeFixed(d.sharpe, 3)}</div>
                        <div>Exposure: {safeFixed(d.exposure, 1)}%</div>
                      </div>
                    );
                  }}
                />
                <Scatter data={paretoData} name="λ Overlay" isAnimationActive={false}>
                  {paretoData.map((entry, index) => (
                    <Cell
                      key={index}
                      fill={LAM_COLORS[entry.lam] ?? "#94a3b8"}
                      stroke={Math.abs(entry.lam - lam) < 1e-6 ? "#ffffff" : "none"}
                      strokeWidth={Math.abs(entry.lam - lam) < 1e-6 ? 2.5 : 0}
                    />
                  ))}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>

          <div className="flex flex-wrap gap-4 mt-2 justify-center">
            {paretoData.map((d) => (
              <div key={d.lam} className="flex items-center gap-1.5 text-xs text-slate-300 font-mono">
                <span
                  className="w-3 h-3 rounded-full inline-block"
                  style={{ backgroundColor: LAM_COLORS[d.lam] ?? "#94a3b8" }}
                />
                {d.label}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Crisis Stress Tests */}
      {benchmarks.crisis_regimes.length > 0 && (
        <div className="bg-[#111827] border border-slate-800 rounded-xl overflow-hidden shadow-sm">
          <div className="px-5 py-3.5 border-b border-slate-800 flex items-center justify-between flex-wrap gap-2">
            <h3 className="text-sm font-semibold text-slate-100">
              Crisis Stress Tests (2020 COVID Crash &amp; 2022 Rate Hikes)
            </h3>
            <span className="text-xs text-slate-400">
              Period total return &amp; max drawdown net of 10 bps costs
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="bg-slate-900/70 border-b border-slate-800">
                  <th className="text-left px-4 py-2.5 text-slate-300 font-semibold">Crisis Window</th>
                  <th className="text-left px-3 py-2.5 text-slate-300 font-semibold">Strategy</th>
                  <th className="text-right px-3 py-2.5 text-slate-300 font-semibold">Period Return</th>
                  <th className="text-right px-3 py-2.5 text-slate-300 font-semibold">Max Drawdown</th>
                  <th className="text-right px-3 py-2.5 text-slate-300 font-semibold">Exposure</th>
                </tr>
              </thead>
              <tbody>
                {benchmarks.crisis_regimes
                  .filter((r) => isQuantMode || SIMPLE_STRATEGIES.has(r.Strategy))
                  .map((r, i) => {
                    const periodRet =
                      typeof r.Total_Return === "number" && Number.isFinite(r.Total_Return)
                        ? r.Total_Return
                        : r.CAGR;
                    const isAvp = r.Strategy.includes("AVP") && r.Strategy.includes("Overlay");
                    return (
                      <tr
                        key={`${r.Regime}-${r.Strategy}-${i}`}
                        className={`border-t border-slate-800/80 ${
                          isAvp ? "bg-emerald-950/15" : "hover:bg-slate-800/30"
                        }`}
                      >
                        <td className="px-4 py-2 text-slate-300 font-medium whitespace-nowrap">
                          {r.Regime === "COVID_2020" ? "2020 COVID Crash" : r.Regime === "RATE_HIKES_2022" ? "2022 Rate Hikes" : r.Regime}
                        </td>
                        <td className="px-3 py-2 text-slate-200 whitespace-nowrap">{r.Strategy}</td>
                        <td
                          className={`px-3 py-2 text-right font-mono whitespace-nowrap ${
                            periodRet >= 0 ? "text-emerald-400" : "text-rose-400"
                          }`}
                        >
                          {fmtPct(periodRet)}
                        </td>
                        <td className="px-3 py-2 text-right font-mono text-rose-400 whitespace-nowrap">
                          {fmtPct(r.MDD, 2, false)}
                        </td>
                        <td className="px-3 py-2 text-right font-mono text-slate-300 whitespace-nowrap">
                          {fmtPct(r.Exposure, 1, false)}
                        </td>
                      </tr>
                    );
                  })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
