"use client";

import React, { useEffect, useMemo, useState } from "react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";
import { fetchPortfolioCorrelation, fetchPortfolioMix } from "@/lib/api";
import type {
  BlendedStrategyMetrics,
  LamValue,
  PortfolioCorrelationResponse,
  PortfolioMixResponse,
  SimPreset,
} from "@/lib/types";
import {
  fmtCurrency,
  fmtPctRaw,
  fmtRatio,
  fmtSignedCurrency,
  safeFixed,
} from "@/lib/utils";

interface PortfolioTabProps {
  lam: LamValue;
}

const ASSETS: { ticker: string; label: string; tag: string; color: string }[] = [
  { ticker: "^NSEI", label: "NIFTY 50", tag: "India Broad", color: "text-emerald-300" },
  { ticker: "^NSEBANK", label: "Bank Nifty", tag: "India Financials", color: "text-sky-300" },
  { ticker: "^GSPC", label: "S&P 500", tag: "US Broad", color: "text-indigo-300" },
  { ticker: "QQQ", label: "NASDAQ-100", tag: "US Tech", color: "text-purple-300" },
  { ticker: "GLD", label: "Gold ETF", tag: "Safe Haven", color: "text-amber-300" },
];

const MIX_PRESETS: { name: string; weights: Record<string, number> }[] = [
  {
    name: "India + US + Gold (40/30/30)",
    weights: { "^NSEI": 40, "^NSEBANK": 0, "^GSPC": 30, QQQ: 0, GLD: 30 },
  },
  {
    name: "Global Growth (20/0/30/30/20)",
    weights: { "^NSEI": 20, "^NSEBANK": 0, "^GSPC": 30, QQQ: 30, GLD: 20 },
  },
  {
    name: "Defensive Gold Tilt (20/0/25/15/40)",
    weights: { "^NSEI": 20, "^NSEBANK": 0, "^GSPC": 25, QQQ: 15, GLD: 40 },
  },
];

const SCENARIOS: { id: SimPreset; label: string }[] = [
  { id: "full", label: "Full History" },
  { id: "covid_2020", label: "2020 COVID Crash" },
  { id: "rate_hikes_2022", label: "2022 Rate Hikes" },
  { id: "bull_2023_2024", label: "2023–2024 Bull Rally" },
];

function corrCellClasses(val: number, isDiag: boolean): string {
  if (isDiag) return "bg-slate-800/80 text-slate-300 border-slate-700";
  if (val <= 0.15) return "bg-emerald-950/60 text-emerald-300 border-emerald-500/40";
  if (val <= 0.4) return "bg-teal-950/40 text-teal-200 border-teal-500/30";
  if (val <= 0.65) return "bg-amber-950/40 text-amber-200 border-amber-500/30";
  return "bg-rose-950/50 text-rose-300 border-rose-500/40";
}

export default function PortfolioTab({ lam }: PortfolioTabProps) {
  const [weights, setWeights] = useState<Record<string, number>>(
    MIX_PRESETS[0].weights
  );
  const [capital, setCapital] = useState<number>(100000);
  const [preset, setPreset] = useState<SimPreset>("full");
  const [currencySymbol, setCurrencySymbol] = useState<"₹" | "$">("$");
  const [corrRegime, setCorrRegime] = useState<"full_period" | "crisis_regime">("full_period");

  const [mix, setMix] = useState<PortfolioMixResponse | null>(null);
  const [corr, setCorr] = useState<PortfolioCorrelationResponse | null>(null);
  const [manualLoading, setManualLoading] = useState<boolean>(false);
  const [loadedKey, setLoadedKey] = useState<string>("");
  const [error, setError] = useState<string | null>(null);

  const reqKey = `${lam}:${preset}`;
  const loading = manualLoading || (loadedKey !== reqKey && error === null);

  const totalRaw = useMemo(
    () => ASSETS.reduce((acc, a) => acc + Math.max(0, Number(weights[a.ticker] ?? 0)), 0),
    [weights]
  );

  function runMix(
    wMap: Record<string, number>,
    capVal: number,
    lamVal: LamValue,
    presetVal: SimPreset
  ) {
    const sum = Object.values(wMap).reduce((a, b) => a + Math.max(0, Number(b) || 0), 0);
    if (sum <= 0) {
      setError("Total allocation must be greater than 0% before simulating.");
      return;
    }
    const safeCap = Math.max(100, Math.min(100_000_000, Number(capVal) || 100000));
    setManualLoading(true);
    setError(null);
    fetchPortfolioMix({
      weights: wMap,
      capital: safeCap,
      lam: lamVal,
      preset: presetVal,
    })
      .then((res) => {
        setMix(res);
        setLoadedKey(`${lamVal}:${presetVal}`);
      })
      .catch((e: Error) => setError(e.message))
      .finally(() => setManualLoading(false));
  }

  useEffect(() => {
    let cancelled = false;
    fetchPortfolioCorrelation()
      .then((res) => {
        if (!cancelled) setCorr(res);
      })
      .catch(() => {
        /* correlation card remains optional if offline/missing */
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    const sum = Object.values(weights).reduce((a, b) => a + Math.max(0, Number(b) || 0), 0);
    if (sum <= 0) return;
    const safeCap = Math.max(100, Math.min(100_000_000, Number(capital) || 100000));
    fetchPortfolioMix({
      weights,
      capital: safeCap,
      lam,
      preset,
    })
      .then((res) => {
        if (cancelled) return;
        setMix(res);
        setError(null);
        setLoadedKey(reqKey);
      })
      .catch((e: Error) => {
        if (!cancelled) setError(e.message);
      });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lam, preset, reqKey]);

  function handleNormalize() {
    if (totalRaw <= 0) return;
    const next: Record<string, number> = {};
    let running = 0;
    ASSETS.forEach((a, idx) => {
      if (idx === ASSETS.length - 1) {
        next[a.ticker] = Math.max(0, Math.round((100 - running) * 10) / 10);
      } else {
        const val = Math.round(((Math.max(0, weights[a.ticker] ?? 0) / totalRaw) * 100) * 10) / 10;
        next[a.ticker] = val;
        running += val;
      }
    });
    setWeights(next);
    runMix(next, capital, lam, preset);
  }

  const chartData = useMemo(() => {
    if (!mix?.dates?.length) return [];
    const bh = mix.series["Blended Buy & Hold"] ?? [];
    const vnl = mix.series["Blended VN-LinEx Shield"] ?? [];
    return mix.dates.map((d, i) => ({
      date: d.slice(0, 10),
      "Blended Buy & Hold": bh[i],
      "Blended VN-LinEx Shield": vnl[i],
    }));
  }, [mix]);

  const activeCorr = corr ? corr[corrRegime] : null;

  return (
    <div className="space-y-6">
      {/* Controls Card */}
      <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 space-y-5 shadow-sm">
        <div className="flex items-center justify-between flex-wrap gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">
              Multi-Asset Portfolio Mixer — Blended 10 bps Walk-Forward Engine
            </h2>
            <p className="text-xs text-slate-400">
              Holiday-aligned outer join across India, US Equities &amp; Gold (closed exchange days stay flat at 0.0% return).
            </p>
          </div>
          <div className="flex items-center gap-2">
            <span
              className={`text-xs font-mono px-2.5 py-1 rounded-full border ${
                Math.abs(totalRaw - 100) < 0.2
                  ? "border-emerald-500/40 bg-emerald-950/40 text-emerald-300"
                  : "border-amber-500/40 bg-amber-950/40 text-amber-300"
              }`}
            >
              Total: {safeFixed(totalRaw, 1)}%
            </span>
            <button
              type="button"
              onClick={handleNormalize}
              disabled={totalRaw <= 0}
              className="px-3 py-1 rounded-lg border border-slate-700 bg-slate-900 hover:border-emerald-500/60 text-xs text-slate-200 transition-colors disabled:opacity-40 cursor-pointer"
            >
              Auto-Normalize
            </button>
          </div>
        </div>

        {/* 1-Click Presets */}
        <div className="flex flex-wrap gap-2">
          {MIX_PRESETS.map((p) => (
            <button
              key={p.name}
              type="button"
              onClick={() => {
                setWeights(p.weights);
                runMix(p.weights, capital, lam, preset);
              }}
              className="px-3 py-1.5 rounded-lg border border-slate-700 bg-slate-900/90 hover:border-emerald-500/60 hover:text-emerald-300 text-xs font-medium text-slate-200 transition-colors cursor-pointer"
            >
              {p.name}
            </button>
          ))}
        </div>

        {/* 5 Sliders */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
          {ASSETS.map((a) => {
            const rawVal = Number(weights[a.ticker] ?? 0);
            const normPct =
              mix?.normalized_weights?.[a.ticker] !== undefined
                ? mix.normalized_weights[a.ticker] * 100
                : totalRaw > 0
                  ? (rawVal / totalRaw) * 100
                  : 0;
            return (
              <div
                key={a.ticker}
                className="bg-slate-900/60 border border-slate-800 rounded-xl p-3 space-y-2"
              >
                <div className="flex items-center justify-between">
                  <div>
                    <div className={`text-xs font-semibold ${a.color}`}>{a.label}</div>
                    <div className="text-[10px] text-slate-500">{a.tag}</div>
                  </div>
                  <div className="text-right font-mono">
                    <div className="text-xs font-bold text-white">{safeFixed(rawVal, 0)}%</div>
                    <div
                      className={`text-[10px] text-slate-400 transition-opacity ${loading ? "opacity-50" : ""}`}
                    >
                      {loading ? "eff …" : `eff ${safeFixed(normPct, 1)}%`}
                    </div>
                  </div>
                </div>
                <input
                  type="range"
                  min={0}
                  max={100}
                  step={5}
                  value={rawVal}
                  aria-label={`${a.label} allocation percentage`}
                  onChange={(e) =>
                    setWeights((prev) => ({
                      ...prev,
                      [a.ticker]: Number(e.target.value),
                    }))
                  }
                  className="w-full accent-emerald-500 cursor-pointer"
                />
              </div>
            );
          })}
        </div>

        {/* Capital, Currency, Scenario, Run */}
        <div className="flex flex-wrap items-end gap-4 pt-1">
          <div className="flex flex-col gap-1">
            <label className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
              Starting Capital
            </label>
            <div className="flex items-center gap-1.5">
              <div className="flex items-center bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 focus-within:border-emerald-500">
                <span className="text-sm text-slate-400 mr-1.5 font-semibold">
                  {currencySymbol}
                </span>
                <input
                  type="number"
                  min={100}
                  max={100000000}
                  step={1000}
                  value={capital}
                  onChange={(e) => setCapital(Number(e.target.value))}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") runMix(weights, capital, lam, preset);
                  }}
                  className="bg-transparent text-sm text-white font-mono w-28 focus:outline-none"
                />
              </div>
              <button
                type="button"
                onClick={() => setCurrencySymbol((c) => (c === "$" ? "₹" : "$"))}
                className="px-2.5 py-1.5 rounded-lg border border-slate-700 bg-slate-900 text-xs font-mono text-slate-300 hover:border-slate-500 cursor-pointer"
                title="Toggle display currency symbol"
              >
                {currencySymbol === "$" ? "USD $" : "INR ₹"}
              </button>
            </div>
          </div>

          <div className="flex flex-col gap-1">
            <label className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
              Scenario Window
            </label>
            <div className="flex flex-wrap gap-1.5">
              {SCENARIOS.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => setPreset(s.id)}
                  className={`px-3 py-1.5 rounded-lg border text-xs font-medium transition-colors cursor-pointer ${
                    preset === s.id
                      ? "bg-emerald-600 border-emerald-500 text-white"
                      : "bg-slate-900 border-slate-700 text-slate-300 hover:border-slate-500"
                  }`}
                >
                  {s.label}
                </button>
              ))}
            </div>
          </div>

          <button
            type="button"
            onClick={() => runMix(weights, capital, lam, preset)}
            disabled={loading || totalRaw <= 0}
            className="ml-auto px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-sm font-semibold transition-colors disabled:opacity-50 cursor-pointer"
          >
            {loading ? "Computing Mix…" : "Simulate Portfolio Mix"}
          </button>
        </div>
      </div>

      {error && (
        <div className="bg-rose-950/30 border border-rose-500/40 rounded-xl p-4 text-rose-300 text-sm font-mono">
          {error}
        </div>
      )}

      {/* Highlight Banner */}
      {mix && (
        <div
          className={`rounded-xl border p-4 text-sm leading-relaxed ${
            mix.crash_loss_saved >= 0
              ? "bg-emerald-950/25 border-emerald-500/40 text-emerald-100"
              : "bg-amber-950/20 border-amber-500/30 text-slate-200"
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <span className="font-bold text-emerald-400">Blended Protection &amp; Diversification: </span>
              Across {mix.days} trading days ({mix.start_date} → {mix.end_date}, λ={safeFixed(mix.lam, 2, "0.50")}),{" "}
              <span className="font-semibold text-white">Blended VN-LinEx Shield</span>{" "}
              {mix.crash_loss_saved >= 0 ? "reduced " : "trailed by "}
              <span className="font-mono font-bold text-white">
                {fmtCurrency(Math.abs(mix.crash_loss_saved), currencySymbol)}
              </span>
              {mix.crash_loss_saved >= 0
                ? ` in worst-case peak-to-trough drop across each strategy's equity path vs. Blended Buy & Hold (MDD: ${safeFixed(mix.vn_linex.mdd_pct, 2)}% vs ${safeFixed(mix.buy_hold.mdd_pct, 2)}%, ${safeFixed(Math.abs(mix.buy_hold.mdd_pct) - Math.abs(mix.vn_linex.mdd_pct), 2)} pct pts shallower).`
                : " in worst peak-to-trough drop across each strategy's equity path in this slice."}
            </div>
            <div className="px-3 py-1.5 rounded-lg bg-slate-900/90 border border-emerald-500/40 text-xs font-mono">
              Diversification MDD Benefit:{" "}
              <span className="font-bold text-emerald-300">
                {safeFixed(mix.vn_linex.diversification_benefit_mdd, 2)}%
              </span>{" "}
              <span className="text-slate-400">
                (BH: {safeFixed(mix.buy_hold.diversification_benefit_mdd, 2)}%)
              </span>
            </div>
          </div>
        </div>
      )}

      {/* Side-by-Side Comparison Cards */}
      {mix && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <BlendedCard
            metrics={mix.buy_hold}
            currencySymbol={currencySymbol}
            highlight={false}
          />
          <BlendedCard
            metrics={mix.vn_linex}
            currencySymbol={currencySymbol}
            highlight={true}
          />
        </div>
      )}

      {/* Blended Equity Curve */}
      {mix && chartData.length > 0 && (
        <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 shadow-sm">
          <div className="flex items-center justify-between flex-wrap gap-2 mb-4">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                Blended Portfolio Value Over Time (λ = {safeFixed(mix.lam, 2, "0.50")})
              </h3>
              <p className="text-xs text-slate-400">
                Net of 10 bps transaction costs • Capital {fmtCurrency(mix.capital, currencySymbol)}
              </p>
            </div>
            <div className="flex gap-4 text-xs text-slate-300">
              <div className="flex items-center gap-1.5">
                <span className="w-4 h-0.5 bg-emerald-400 inline-block" />
                Blended VN-LinEx Shield
              </div>
              <div className="flex items-center gap-1.5">
                <span className="w-4 h-0.5 bg-sky-400 inline-block" />
                Blended Buy &amp; Hold
              </div>
            </div>
          </div>
          <div className="w-full" style={{ height: 300 }}>
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={chartData} margin={{ top: 5, right: 12, left: 6, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="date"
                  tick={{ fontSize: 11, fill: "#94a3b8" }}
                  tickLine={false}
                  minTickGap={45}
                />
                <YAxis
                  tick={{ fontSize: 11, fill: "#94a3b8" }}
                  tickLine={false}
                  tickFormatter={(v: number) =>
                    currencySymbol === "₹" && v >= 1e5
                      ? `₹${safeFixed(v / 1e5, 1, "0")}L`
                      : `${currencySymbol}${safeFixed(v / 1e3, 0, "0")}K`
                  }
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    border: "1px solid #334155",
                    borderRadius: "8px",
                    fontSize: "12px",
                    color: "#f1f5f9",
                  }}
                  formatter={(v, name) => [
                    fmtCurrency(Number(v ?? 0), currencySymbol),
                    String(name),
                  ]}
                />
                <Line
                  type="monotone"
                  dataKey="Blended VN-LinEx Shield"
                  stroke="#34d399"
                  strokeWidth={2.4}
                  dot={false}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="Blended Buy & Hold"
                  stroke="#60a5fa"
                  strokeWidth={1.7}
                  strokeDasharray="5 3"
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* 5x5 Cross-Asset Correlation Heatmap */}
      {corr && activeCorr && (
        <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 shadow-sm space-y-4">
          <div className="flex items-center justify-between flex-wrap gap-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                5×5 Cross-Asset Return Correlation Matrix ({activeCorr.days} trading days)
              </h3>
              <p className="text-xs text-slate-400">
                Emerald = low/negative correlation (strong diversification); Rose = high correlation (moves together).
              </p>
            </div>
            <div className="flex gap-1.5">
              <button
                type="button"
                onClick={() => setCorrRegime("full_period")}
                className={`px-3 py-1.5 rounded-lg border text-xs font-medium cursor-pointer transition-colors ${
                  corrRegime === "full_period"
                    ? "bg-emerald-600 border-emerald-500 text-white"
                    : "bg-slate-900 border-slate-700 text-slate-300 hover:border-slate-500"
                }`}
              >
                Full Period ({corr.full_period.days}d)
              </button>
              <button
                type="button"
                onClick={() => setCorrRegime("crisis_regime")}
                className={`px-3 py-1.5 rounded-lg border text-xs font-medium cursor-pointer transition-colors ${
                  corrRegime === "crisis_regime"
                    ? "bg-rose-600 border-rose-500 text-white"
                    : "bg-slate-900 border-slate-700 text-slate-300 hover:border-slate-500"
                }`}
              >
                Crisis Regime (High Vol, {corr.crisis_regime.days}d)
              </button>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs border-collapse">
              <thead>
                <tr>
                  <th className="text-left px-3 py-2 text-slate-400 font-semibold">Asset</th>
                  {activeCorr.labels.map((lbl) => (
                    <th
                      key={lbl}
                      className="text-center px-3 py-2 text-slate-300 font-semibold whitespace-nowrap"
                    >
                      {lbl}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {activeCorr.matrix.map((row, i) => (
                  <tr key={activeCorr.tickers[i]}>
                    <td className="px-3 py-2 text-slate-200 font-semibold whitespace-nowrap">
                      {activeCorr.labels[i]}
                    </td>
                    {row.map((val, j) => (
                      <td key={`${i}-${j}`} className="p-1 text-center">
                        <div
                          className={`rounded-md border py-2 px-2 font-mono font-semibold ${corrCellClasses(
                            val,
                            i === j
                          )}`}
                        >
                          {safeFixed(val, 2)}
                        </div>
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="bg-slate-900/60 border border-slate-800 rounded-lg px-4 py-2.5 text-xs text-slate-300 leading-relaxed">
            <span className="font-semibold text-emerald-400">Diversification Takeaway: </span>
            {corr.takeaway}
          </div>
        </div>
      )}
    </div>
  );
}

function BlendedCard({
  metrics,
  currencySymbol,
  highlight,
}: {
  metrics: BlendedStrategyMetrics;
  currencySymbol: string;
  highlight: boolean;
}) {
  return (
    <div
      className={`rounded-xl border p-5 space-y-4 shadow-sm ${
        highlight
          ? "bg-emerald-950/15 border-emerald-500/40"
          : "bg-[#111827] border-slate-800"
      }`}
    >
      <div className="flex items-center justify-between gap-2">
        <div className="text-sm font-bold text-slate-100">{metrics.strategy}</div>
        <span
          className={`text-[11px] font-semibold px-2.5 py-0.5 rounded-full border ${
            highlight
              ? "border-emerald-500/40 bg-emerald-950/50 text-emerald-300"
              : "border-slate-700 bg-slate-900 text-slate-300"
          }`}
        >
          {highlight ? "AI Risk Shield" : "Passive Blend"}
        </span>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs">
        <StatBox
          label="Final Value"
          value={fmtCurrency(metrics.final_value, currencySymbol)}
          valClass="text-white"
        />
        <StatBox
          label="Net Profit / Loss"
          value={fmtSignedCurrency(metrics.net_profit, currencySymbol)}
          valClass={metrics.net_profit >= 0 ? "text-emerald-400" : "text-rose-400"}
        />
        <StatBox
          label="CAGR"
          value={fmtPctRaw(metrics.cagr_pct)}
          valClass={metrics.cagr_pct >= 0 ? "text-emerald-400" : "text-rose-400"}
        />
        <StatBox
          label="Ann. Volatility"
          value={fmtPctRaw(metrics.ann_vol_pct, 2, false)}
          valClass="text-slate-200"
        />
        <StatBox
          label="Sharpe / Sortino"
          value={`${fmtRatio(metrics.sharpe, 2)} / ${fmtRatio(metrics.sortino, 2)}`}
          valClass="text-sky-300"
        />
        <StatBox
          label="Max Drawdown"
          value={fmtPctRaw(metrics.mdd_pct, 2, false)}
          valClass="text-rose-400"
        />
        <StatBox
          label="95% Daily CVaR"
          value={fmtPctRaw(metrics.cvar_95_pct, 2, false)}
          valClass="text-amber-300"
        />
        <StatBox
          label="Worst Crash Loss"
          value={fmtSignedCurrency(metrics.worst_crash_loss, currencySymbol)}
          valClass="text-rose-400"
        />
        <StatBox
          label="Diversification MDD Benefit"
          value={`${safeFixed(metrics.diversification_benefit_mdd, 2)}%`}
          valClass="text-emerald-300"
        />
      </div>
    </div>
  );
}

function StatBox({
  label,
  value,
  valClass,
}: {
  label: string;
  value: string;
  valClass: string;
}) {
  return (
    <div className="bg-slate-900/50 border border-slate-800/80 rounded-lg p-2.5">
      <div className="text-[10px] font-semibold text-slate-400 uppercase tracking-wider">
        {label}
      </div>
      <div className={`text-sm font-mono font-bold mt-0.5 ${valClass}`}>{value}</div>
    </div>
  );
}
