"use client";

import React, { useEffect, useState } from "react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";
import PortfolioCard from "@/components/ui/PortfolioCard";
import { fetchScenarios, fetchSimulate } from "@/lib/api";
import type {
  LamValue,
  ScenariosResponse,
  SimPreset,
  SimulateResponse,
} from "@/lib/types";
import { fmtCurrency, fmtPctRaw, fmtSignedCurrency, safeFixed } from "@/lib/utils";

interface SimulatorTabProps {
  ticker: string;
  lam: LamValue;
  defaultCapital: number;
  currencySymbol: string;
}

const PRESETS: { id: SimPreset; label: string; desc: string }[] = [
  { id: "full", label: "Full History", desc: "2019 → Today" },
  { id: "covid_2020", label: "2020 COVID Crash", desc: "Feb–May 2020" },
  { id: "rate_hikes_2022", label: "2022 Rate Hikes", desc: "Jan–Oct 2022" },
  { id: "bull_2023_2024", label: "2023–2024 Bull Rally", desc: "Jan 2023–Dec 2024" },
];

const STRATEGY_SERIES: { key: string; color: string; dashed?: boolean }[] = [
  { key: "VN-LinEx Shield (Overlay)", color: "#34d399" },
  { key: "XGBoost (MSE) [Vol-Overlay]", color: "#a78bfa" },
  { key: "Buy & Hold [Vol-Target]", color: "#38bdf8", dashed: true },
  { key: "Buy & Hold", color: "#60a5fa", dashed: true },
  { key: "SMA-200 Filter", color: "#fbbf24" },
];

export default function SimulatorTab({
  ticker,
  lam,
  defaultCapital,
  currencySymbol,
}: SimulatorTabProps) {
  const [capital, setCapital] = useState(defaultCapital);
  const [preset, setPreset] = useState<SimPreset>("full");
  const [sim, setSim] = useState<SimulateResponse | null>(null);
  const [scenarios, setScenarios] = useState<ScenariosResponse | null>(null);
  const [manualLoading, setManualLoading] = useState(false);
  const [loadedKey, setLoadedKey] = useState<string>("");
  const [error, setError] = useState<string | null>(null);

  const reqKey = `${ticker}:${lam}:${preset}`;
  const loading = manualLoading || (loadedKey !== reqKey && error === null);

  useEffect(() => {
    let cancelled = false;
    const safeCapital = Math.max(100, Math.min(100_000_000, Number(capital) || defaultCapital));
    Promise.all([
      fetchSimulate(ticker, lam, safeCapital, preset),
      fetchScenarios(ticker, lam, safeCapital),
    ])
      .then(([simRes, scRes]) => {
        if (cancelled) return;
        setSim(simRes);
        setScenarios(scRes);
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
  }, [ticker, lam, preset, reqKey]);

  function executeSimulation(capValue: number, presetValue: SimPreset) {
    const safeCapital = Math.max(100, Math.min(100_000_000, Number(capValue) || defaultCapital));
    setManualLoading(true);
    setError(null);
    Promise.all([
      fetchSimulate(ticker, lam, safeCapital, presetValue),
      fetchScenarios(ticker, lam, safeCapital),
    ])
      .then(([simRes, scRes]) => {
        setSim(simRes);
        setScenarios(scRes);
        setLoadedKey(`${ticker}:${lam}:${presetValue}`);
      })
      .catch((e: Error) => setError(e.message))
      .finally(() => setManualLoading(false));
  }

  const quickAmounts =
    currencySymbol === "₹"
      ? [
          { label: "₹50K", value: 50000 },
          { label: "₹1L", value: 100000 },
          { label: "₹5L", value: 500000 },
        ]
      : [
          { label: "$5K", value: 5000 },
          { label: "$10K", value: 10000 },
          { label: "$50K", value: 50000 },
        ];

  const chartData =
    sim && sim.dates.length > 0
      ? sim.dates.map((d, i) => {
          const row: Record<string, number | string> = { date: d.slice(0, 10) };
          for (const [k, vals] of Object.entries(sim.series)) {
            row[k] = vals[i];
          }
          return row;
        })
      : [];

  const bhResult = sim?.strategies.find((s) => s.strategy === "Buy & Hold");
  const shieldResult = sim?.strategies.find((s) => s.strategy.startsWith("VN-LinEx"));

  const bhTail = scenarios?.tail_metrics.find((t) => t.strategy === "Buy & Hold");
  const shieldTail = scenarios?.tail_metrics.find((t) => t.strategy.includes("VN-LinEx"));

  return (
    <div className="space-y-6">
      {/* Controls */}
      <div className="bg-[#111827] border border-slate-800 rounded-xl p-4 flex flex-wrap items-end gap-4 shadow-sm">
        <div className="flex flex-col gap-1.5">
          <label className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
            Starting Capital ({currencySymbol})
          </label>
          <div className="flex items-center gap-2 flex-wrap">
            <div className="flex items-center bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 focus-within:border-emerald-500">
              <span className="text-sm text-slate-400 mr-1.5 font-semibold">{currencySymbol}</span>
              <input
                type="number"
                value={capital}
                onChange={(e) => setCapital(Number(e.target.value))}
                onKeyDown={(e) => {
                  if (e.key === "Enter") executeSimulation(capital, preset);
                }}
                className="bg-transparent text-sm text-white font-mono w-28 focus:outline-none"
                min={100}
                max={100000000}
                step={1000}
              />
            </div>
            <div className="flex gap-1">
              {quickAmounts.map((q) => (
                <button
                  key={q.value}
                  type="button"
                  onClick={() => {
                    setCapital(q.value);
                    executeSimulation(q.value, preset);
                  }}
                  className={`px-2.5 py-1.5 rounded-lg border text-xs font-mono transition-colors cursor-pointer ${
                    capital === q.value
                      ? "bg-emerald-600/20 border-emerald-500/60 text-emerald-300"
                      : "bg-slate-900 border-slate-700 text-slate-300 hover:border-slate-500"
                  }`}
                >
                  {q.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="flex flex-col gap-1.5">
          <label className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
            Historical Scenario
          </label>
          <div className="flex gap-2 flex-wrap">
            {PRESETS.map(({ id, label, desc }) => (
              <button
                key={id}
                type="button"
                onClick={() => setPreset(id)}
                className={`px-3 py-1.5 rounded-lg border text-xs font-medium transition-all cursor-pointer ${
                  preset === id
                    ? "bg-emerald-600 border-emerald-500 text-white"
                    : "bg-slate-900 border-slate-700 text-slate-300 hover:border-slate-500"
                }`}
              >
                {label} <span className="opacity-70 text-[10px]">({desc})</span>
              </button>
            ))}
          </div>
        </div>

        <button
          type="button"
          onClick={() => executeSimulation(capital, preset)}
          disabled={loading}
          className="ml-auto px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-sm font-semibold transition-colors disabled:opacity-50 cursor-pointer"
        >
          {loading ? "Simulating…" : "Run Simulation"}
        </button>
      </div>

      {error && (
        <div className="bg-rose-950/30 border border-rose-500/40 rounded-xl p-4 text-rose-300 text-sm font-mono">
          {error}
        </div>
      )}

      {loading && !sim && (
        <div className="space-y-4 animate-pulse">
          <div className="h-14 bg-slate-900 border border-slate-800 rounded-xl" />
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            <div className="h-36 bg-slate-900 border border-slate-800 rounded-xl" />
            <div className="h-36 bg-slate-900 border border-slate-800 rounded-xl" />
            <div className="h-36 bg-slate-900 border border-slate-800 rounded-xl" />
            <div className="h-36 bg-slate-900 border border-slate-800 rounded-xl" />
          </div>
        </div>
      )}

      {/* Honest Crash-Money-Saved Callout */}
      {sim && (
        <div
          className={`rounded-xl border p-4 text-sm leading-relaxed ${
            sim.crash_money_saved > 0
              ? "bg-emerald-950/25 border-emerald-500/40 text-emerald-200"
              : "bg-amber-950/20 border-amber-500/30 text-slate-200"
          }`}
        >
          {sim.crash_money_saved > 0 ? (
            <>
              <span className="font-bold text-emerald-400">Crash Protection Saved: </span>
              In this {PRESETS.find((p) => p.id === sim.preset)?.label} window ({sim.start_date} →{" "}
              {sim.end_date}, λ={safeFixed(sim.lam ?? lam, 2, "0.50")}), the VN-LinEx Shield reduced
              worst-case peak-to-trough drop across each strategy&apos;s equity path by{" "}
              <span className="font-bold text-white font-mono">
                {fmtCurrency(sim.crash_money_saved, sim.currency_symbol)}
              </span>
              {bhResult && shieldResult ? (
                <>
                  {" "}
                  (Max Drawdown improved by{" "}
                  <span className="font-mono font-semibold text-emerald-300">
                    {safeFixed(Math.abs(bhResult.mdd_pct) - Math.abs(shieldResult.mdd_pct), 2)} pct pts
                  </span>
                  : {safeFixed(shieldResult.mdd_pct, 2)}% vs {safeFixed(bhResult.mdd_pct, 2)}% for Buy &amp; Hold).
                </>
              ) : (
                " compared to Buy & Hold."
              )}
            </>
          ) : (
            <>
              <span className="font-bold text-amber-400">Honest Assessment: </span>
              Buy &amp; Hold had a{" "}
              <span className="font-semibold text-white">
                {fmtCurrency(Math.abs(sim.crash_money_saved), sim.currency_symbol)}
              </span>{" "}
              smaller worst-case peak-to-trough drop across each strategy&apos;s equity path in this window ({sim.start_date} →{" "}
              {sim.end_date}).{" "}
              {bhResult && shieldResult && bhResult.final_value > shieldResult.final_value
                ? `Buy & Hold also finished higher (${fmtCurrency(bhResult.final_value, sim.currency_symbol)} vs. ${fmtCurrency(shieldResult.final_value, sim.currency_symbol)}).`
                : "Volatility-targeted overlays trade upside in strong rallies for downside protection."}
            </>
          )}
        </div>
      )}

      {/* Portfolio Cards */}
      {sim && (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
          {sim.strategies.map((s) => (
            <PortfolioCard
              key={s.strategy}
              result={s}
              startingCapital={sim.capital}
              currencySymbol={sim.currency_symbol}
              highlight={s.strategy.startsWith("VN-LinEx")}
            />
          ))}
        </div>
      )}

      {/* Portfolio Value Line Chart */}
      {chartData.length > 0 && sim && (
        <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 shadow-sm">
          <div className="flex items-center justify-between flex-wrap gap-2 mb-4">
            <div>
              <div className="text-sm font-semibold text-slate-100">
                Portfolio Value Over Time — {sim.display_name} ({sim.currency_symbol}, λ={safeFixed(sim.lam ?? lam, 2, "0.50")})
              </div>
              <div className="text-xs text-slate-400">
                {sim.days} trading days ({sim.start_date} to {sim.end_date}), net of 10 bps transaction cost
              </div>
            </div>
            <div className="flex flex-wrap gap-3">
              {STRATEGY_SERIES.filter((s) => sim.series[s.key] !== undefined).map((s) => (
                <div key={s.key} className="flex items-center gap-1.5 text-xs text-slate-300">
                  <span className="w-4 h-0.5 inline-block rounded" style={{ backgroundColor: s.color }} />
                  {s.key}
                </div>
              ))}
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
                    sim.currency_symbol === "₹" && v >= 1e5
                      ? `₹${safeFixed(v / 1e5, 1, "0")}L`
                      : `${sim.currency_symbol}${safeFixed(v / 1e3, 0, "0")}K`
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
                    fmtCurrency(Number(v ?? 0), sim.currency_symbol),
                    String(name),
                  ]}
                />
                {STRATEGY_SERIES.filter((s) => sim.series[s.key] !== undefined).map((s) => (
                  <Line
                    key={s.key}
                    type="monotone"
                    dataKey={s.key}
                    stroke={s.color}
                    strokeWidth={s.key.startsWith("VN-LinEx") ? 2.4 : 1.6}
                    strokeDasharray={s.dashed ? "5 3" : undefined}
                    dot={false}
                    isAnimationActive={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Best-Case & Worst-Case Scenario Panel */}
      {scenarios && bhTail && shieldTail && (
        <div className="space-y-4">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              Best-Case, Worst-Case &amp; Tail Risk Scenarios ({scenarios.display_name}, λ={safeFixed(scenarios.lam ?? lam, 2, "0.50")})
            </h3>
            <p className="text-xs text-slate-400">
              Rolling 1-year extremes, 95% daily CVaR, and recovery duration computed from verified 10 bps out-of-sample returns
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {/* Card 1: Best-Case 1Y Rally */}
            <div className="bg-[#111827] border border-emerald-500/30 rounded-xl p-4 space-y-3 shadow-sm">
              <div className="text-xs font-semibold uppercase tracking-wider text-emerald-400">
                Best-Case 1Y Rally
              </div>
              <div className="space-y-2 text-xs">
                <div className="flex justify-between items-baseline">
                  <span className="text-slate-300 font-medium">VN-LinEx Shield</span>
                  <span className="font-mono font-bold text-emerald-400">
                    {fmtPctRaw(shieldTail.best_1y_pct)} ({fmtSignedCurrency(shieldTail.best_1y_profit, scenarios.currency_symbol)})
                  </span>
                </div>
                <div className="text-[11px] text-slate-400 font-mono">
                  {shieldTail.best_1y_start} → {shieldTail.best_1y_end}
                </div>
                <div className="border-t border-slate-800 pt-2 flex justify-between items-baseline">
                  <span className="text-slate-400">Buy &amp; Hold</span>
                  <span className="font-mono font-semibold text-sky-400">
                    {fmtPctRaw(bhTail.best_1y_pct)} ({fmtSignedCurrency(bhTail.best_1y_profit, scenarios.currency_symbol)})
                  </span>
                </div>
                <div className="text-[11px] text-slate-500 font-mono">
                  {bhTail.best_1y_start} → {bhTail.best_1y_end}
                </div>
              </div>
            </div>

            {/* Card 2: Worst-Case 1Y Crash */}
            <div className="bg-[#111827] border border-rose-500/30 rounded-xl p-4 space-y-3 shadow-sm">
              <div className="text-xs font-semibold uppercase tracking-wider text-rose-400">
                Worst-Case 1Y Crash
              </div>
              <div className="space-y-2 text-xs">
                <div className="flex justify-between items-baseline">
                  <span className="text-slate-300 font-medium">VN-LinEx Shield</span>
                  <span className="font-mono font-bold text-emerald-300">
                    {fmtPctRaw(shieldTail.worst_1y_pct)} ({fmtSignedCurrency(shieldTail.worst_1y_loss, scenarios.currency_symbol)})
                  </span>
                </div>
                <div className="text-[11px] text-slate-400 font-mono">
                  Worst Month: {fmtPctRaw(shieldTail.worst_month_pct)} • Day: {fmtPctRaw(shieldTail.worst_day_pct)}
                </div>
                <div className="border-t border-slate-800 pt-2 flex justify-between items-baseline">
                  <span className="text-slate-400">Buy &amp; Hold</span>
                  <span className="font-mono font-semibold text-rose-400">
                    {fmtPctRaw(bhTail.worst_1y_pct)} ({fmtSignedCurrency(bhTail.worst_1y_loss, scenarios.currency_symbol)})
                  </span>
                </div>
                <div className="text-[11px] text-slate-500 font-mono">
                  Worst Month: {fmtPctRaw(bhTail.worst_month_pct)} • Day: {fmtPctRaw(bhTail.worst_day_pct)}
                </div>
              </div>
            </div>

            {/* Card 3: Tail Risk (95% CVaR & Recovery) */}
            <div className="bg-[#111827] border border-amber-500/30 rounded-xl p-4 space-y-3 shadow-sm">
              <div className="text-xs font-semibold uppercase tracking-wider text-amber-400">
                Tail Risk (95% CVaR &amp; Recovery)
              </div>
              <div className="space-y-2 text-xs">
                <div className="flex justify-between items-baseline">
                  <span className="text-slate-300 font-medium">VN-LinEx 95% CVaR</span>
                  <span className="font-mono font-bold text-emerald-300">
                    {fmtPctRaw(shieldTail.cvar_95_pct)} ({fmtSignedCurrency(shieldTail.cvar_95_amount, scenarios.currency_symbol)}/day)
                  </span>
                </div>
                <div className="text-[11px] text-slate-400">
                  Longest Underwater Recovery:{" "}
                  <span className="font-mono text-slate-200">{shieldTail.max_underwater_days} trading days</span>
                </div>
                <div className="border-t border-slate-800 pt-2 flex justify-between items-baseline">
                  <span className="text-slate-400">Buy &amp; Hold 95% CVaR</span>
                  <span className="font-mono font-semibold text-rose-400">
                    {fmtPctRaw(bhTail.cvar_95_pct)} ({fmtSignedCurrency(bhTail.cvar_95_amount, scenarios.currency_symbol)}/day)
                  </span>
                </div>
                <div className="text-[11px] text-slate-500">
                  Longest Underwater Recovery:{" "}
                  <span className="font-mono text-slate-300">{bhTail.max_underwater_days} trading days</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
