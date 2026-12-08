"use client";

import React, { useEffect, useMemo, useState } from "react";
import { Download } from "lucide-react";
import {
  LineChart,
  Line,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
} from "recharts";
import DangerGauge from "@/components/ui/DangerGauge";
import MetricCard from "@/components/ui/MetricCard";
import { fetchPredict, fetchBenchmarks, fetchNewsRisk } from "@/lib/api";
import { downloadRiskBriefPdf } from "@/lib/exportPdf";
import type {
  PredictResponse,
  BenchmarksResponse,
  NewsRiskResponse,
  NewsHeadlineItem,
  LamValue,
} from "@/lib/types";
import {
  fmtPct,
  safeFixed,
  volColor,
  vixColor,
  driftColor,
  driftLabel,
  signalBg,
  signalBadgeClasses,
  signalColor,
} from "@/lib/utils";

interface OverviewTabProps {
  ticker: string;
  lam: LamValue;
  isQuantMode: boolean;
  onDriftUpdate?: (status: string) => void;
  onLatencyUpdate?: (ms: number) => void;
}

const EQUITY_STRATEGIES: { key: string; label: string; color: string; dashed?: boolean }[] = [
  { key: "XGBoost (VN-LinEx) [Overlay]", label: "VN-LinEx Shield", color: "#34d399" },
  { key: "XGBoost (MSE) [Vol-Overlay]", label: "XGBoost MSE [Vol-Overlay]", color: "#a78bfa" },
  { key: "Buy & Hold [Vol-Target]", label: "Buy & Hold [Vol-Target]", color: "#38bdf8", dashed: true },
  { key: "Buy & Hold", label: "Buy & Hold", color: "#60a5fa", dashed: true },
  { key: "SMA-200 Filter", label: "SMA-200 Filter", color: "#fbbf24" },
];

export default function OverviewTab({
  ticker,
  lam,
  isQuantMode,
  onDriftUpdate,
  onLatencyUpdate,
}: OverviewTabProps) {
  const [predict, setPredict] = useState<PredictResponse | null>(null);
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null);
  const [newsRisk, setNewsRisk] = useState<NewsRiskResponse | null>(null);
  const [loadedKey, setLoadedKey] = useState<string>("");
  const [errorState, setErrorState] = useState<{ key: string; message: string } | null>(null);

  const reqKey = `${ticker}:${lam}`;
  const loading = loadedKey !== reqKey && errorState?.key !== reqKey;
  const error = errorState?.key === reqKey ? errorState.message : null;

  useEffect(() => {
    let cancelled = false;
    const predictTimed = (async () => {
      const t0 = performance.now();
      const res = await fetchPredict(ticker, lam);
      return { res, rttMs: Math.max(0.1, performance.now() - t0) };
    })();
    Promise.all([
      predictTimed,
      fetchBenchmarks(ticker, lam),
      fetchNewsRisk(ticker).catch(() => null),
    ])
      .then(([{ res: p, rttMs }, b, n]) => {
        if (cancelled) return;
        setPredict(p);
        setBenchmarks(b);
        setNewsRisk(n);
        setErrorState(null);
        setLoadedKey(reqKey);
        onDriftUpdate?.(p.drift.status);
        onLatencyUpdate?.(rttMs);
      })
      .catch((e: Error) => {
        if (!cancelled) setErrorState({ key: reqKey, message: e.message });
      });
    return () => {
      cancelled = true;
    };
  }, [ticker, lam, reqKey]); // eslint-disable-line react-hooks/exhaustive-deps

  // Downsample equity & drawdown series cleanly while preserving start and end dates
  const { equityData, drawdownData } = useMemo(() => {
    if (!benchmarks?.equity_series?.dates?.length) {
      return { equityData: [], drawdownData: [] };
    }
    const dates = benchmarks.equity_series.dates;
    const eqMap = benchmarks.equity_series.equity ?? {};
    const ddMap = benchmarks.equity_series.drawdown_pct ?? {};
    const n = dates.length;
    const step = Math.max(1, Math.floor(n / 260));
    const eqRows: Record<string, string | number>[] = [];
    const ddRows: Record<string, string | number>[] = [];

    for (let i = 0; i < n; i += step) {
      const eqRow: Record<string, string | number> = { date: dates[i].slice(0, 10) };
      const ddRow: Record<string, string | number> = { date: dates[i].slice(0, 10) };
      for (const s of EQUITY_STRATEGIES) {
        const val = eqMap[s.key]?.[i];
        if (typeof val === "number" && Number.isFinite(val)) {
          eqRow[s.label] = Math.round((val - 1.0) * 10000.0) / 100.0;
        }
        const ddVal = ddMap[s.key]?.[i];
        if (typeof ddVal === "number" && Number.isFinite(ddVal)) {
          ddRow[s.label] = Math.round(ddVal * 100.0) / 100.0;
        }
      }
      eqRows.push(eqRow);
      ddRows.push(ddRow);
    }

    if ((n - 1) % step !== 0) {
      const last = n - 1;
      const eqRow: Record<string, string | number> = { date: dates[last].slice(0, 10) };
      const ddRow: Record<string, string | number> = { date: dates[last].slice(0, 10) };
      for (const s of EQUITY_STRATEGIES) {
        const val = eqMap[s.key]?.[last];
        if (typeof val === "number" && Number.isFinite(val)) {
          eqRow[s.label] = Math.round((val - 1.0) * 10000.0) / 100.0;
        }
        const ddVal = ddMap[s.key]?.[last];
        if (typeof ddVal === "number" && Number.isFinite(ddVal)) {
          ddRow[s.label] = Math.round(ddVal * 100.0) / 100.0;
        }
      }
      eqRows.push(eqRow);
      ddRows.push(ddRow);
    }

    return { equityData: eqRows, drawdownData: ddRows };
  }, [benchmarks]);

  if (loading) return <LoadingSkeleton />;
  if (error) return <ErrorBanner message={error} />;
  if (!predict || !benchmarks) return null;

  const volVal = predict.volatility_14d;
  const hasVol = typeof volVal === "number" && Number.isFinite(volVal);
  const vixVal = predict.vix_close;
  const hasVix = typeof vixVal === "number" && Number.isFinite(vixVal);
  const hasPredRet =
    typeof predict.predicted_return === "number" &&
    Number.isFinite(predict.predicted_return);
  const topDriver = predict.top_shap_drivers?.[0];

  const allocEquity =
    typeof predict.recommended_allocation_pct === "number" &&
    Number.isFinite(predict.recommended_allocation_pct)
      ? predict.recommended_allocation_pct
      : null;
  const allocCash = allocEquity !== null ? Math.max(0, 100 - allocEquity) : null;

  const bullets = [
    {
      title: "Signal & Volatility",
      text: `Shield recommends ${predict.signal_short} (${allocEquity !== null ? `${safeFixed(allocEquity, 1)}% Equity / ${safeFixed(allocCash, 1)}% Cash` : predict.signal}). 14-day annualized turbulence is ${hasVol ? fmtPct(volVal, 1, false) : "N/A"} and fear index (VIX) is ${safeFixed(vixVal, 1)}.`,
    },
    {
      title: "Market Stability (Drift)",
      text:
        predict.drift?.status === "normal"
          ? `Distribution status is Normal — recent ${predict.drift?.window_days ?? 60}-day returns align with historical training patterns.`
          : `Distribution status is ${driftLabel(predict.drift?.status ?? "watch")} — market behavior is shifting relative to history, warranting extra caution.`,
    },
    {
      title: "Main SHAP Driver",
      text: topDriver
        ? `${topDriver.human_label} has the strongest impact today (${topDriver.shap_value >= 0 ? "pushing toward staying invested" : "pushing toward defensive cash"}).`
        : "No dominant driver detected for today's bar.",
    },
  ];

  const combinedScore = predict.combined_danger_score ?? predict.danger_score;
  const combinedLabel =
    combinedScore >= 65 ? "High Danger" : combinedScore >= 35 ? "Caution" : "Calm";

  return (
    <div className="space-y-6">
      {/* Action Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 bg-[#111827] border border-slate-800 rounded-xl px-4 py-3 shadow-sm">
        <div className="flex flex-wrap items-center gap-2 text-xs text-slate-300">
          <span className="font-semibold text-white">{predict.display_name}</span>
          <span className="text-slate-600">|</span>
          <span className="font-mono text-slate-300">
            λ = {safeFixed(predict.lam ?? lam, 2)}
          </span>
          <span className="text-slate-600">|</span>
          <span className="text-slate-400">
            As of <span className="font-mono text-slate-200">{predict.as_of_date}</span>
          </span>
        </div>
        <button
          type="button"
          onClick={() => downloadRiskBriefPdf({ predict, newsRisk, lam })}
          className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-semibold bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-300 border border-emerald-500/40 transition-colors cursor-pointer"
        >
          <Download className="w-4 h-4" />
          Download PDF Brief
        </button>
      </div>

      {/* Top row: Gauge + Signal + Plain-English Brief */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* Danger Gauge */}
        <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 flex flex-col items-center justify-center gap-2 shadow-sm">
          <div className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
            Market Danger Score
          </div>
          <DangerGauge
            score={combinedScore}
            label={combinedLabel}
          />
          <div className="flex flex-wrap items-center justify-center gap-2 text-[11px] font-mono">
            <span className="px-2 py-0.5 rounded bg-slate-900 border border-slate-700 text-slate-300">
              Quant: {predict.quant_danger_score ?? predict.danger_score}
            </span>
            <span
              className={`px-2 py-0.5 rounded border ${
                (predict.news_risk_adjustment ?? 0) > 0
                  ? "bg-rose-950/40 border-rose-500/40 text-rose-300"
                  : (predict.news_risk_adjustment ?? 0) < 0
                    ? "bg-emerald-950/40 border-emerald-500/40 text-emerald-300"
                    : "bg-slate-900 border-slate-700 text-slate-300"
              }`}
            >
              News Adj: {(predict.news_risk_adjustment ?? 0) > 0 ? `+${predict.news_risk_adjustment}` : (predict.news_risk_adjustment ?? 0)}
            </span>
            <span className="px-2 py-0.5 rounded bg-slate-900 border border-slate-700 text-white font-semibold">
              Combined: {predict.combined_danger_score ?? predict.danger_score}
            </span>
          </div>
          <div className="text-xs text-slate-400 mt-0.5">
            Data as of <span className="font-mono text-slate-300">{predict.as_of_date}</span>
          </div>
        </div>

        {/* Signal badge */}
        <div
          className={`border rounded-xl p-5 flex flex-col items-center justify-center gap-3 shadow-sm ${signalBg(predict.signal_short)}`}
        >
          <div className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider text-center">
            Strategy Signal — {predict.display_name}
          </div>
          <div
            className={`text-3xl font-black tracking-tight whitespace-nowrap px-4 py-1.5 rounded-xl border ${signalBadgeClasses(predict.signal_short)}`}
          >
            {predict.signal_short}
          </div>
          <div className={`text-xs font-medium text-center ${signalColor(predict.signal_short)}`}>
            {predict.signal}
          </div>
          <div className="text-xs text-slate-400">
            Target Allocation:{" "}
            <span className="text-slate-200 font-mono font-semibold">
              {allocEquity !== null
                ? `${safeFixed(allocEquity, 1)}% Equity / ${safeFixed(allocCash, 1)}% Cash`
                : "N/A"}
            </span>
          </div>
          {predict.uncertainty_guardrail && (
            <div className="text-[11px] text-amber-300/90 bg-amber-950/40 border border-amber-500/30 rounded-lg px-2.5 py-1 text-center">
              {predict.uncertainty_guardrail}
            </div>
          )}
        </div>

        {/* Plain-English Brief */}
        <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 flex flex-col justify-between shadow-sm">
          <div>
            <div className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider mb-3">
              {isQuantMode ? "Quantitative Risk Brief" : "Plain-English Risk Brief"}
            </div>
            <ul className="space-y-3">
              {bullets.map((b) => (
                <li key={b.title} className="flex items-start gap-2.5 text-sm leading-relaxed">
                  <span className="mt-1.5 w-1.5 h-1.5 rounded-full bg-emerald-400 flex-shrink-0" />
                  <div className="text-slate-200">
                    <span className="font-semibold text-white">{b.title}: </span>
                    <span className="text-slate-300">{b.text}</span>
                  </div>
                </li>
              ))}
            </ul>
          </div>

          {isQuantMode && (
            <div className="mt-4 pt-3 border-t border-slate-800 grid grid-cols-2 gap-2 text-xs font-mono text-slate-400">
              <div>
                K-S p-val:{" "}
                <span className="text-slate-200">
                  {safeFixed(predict.drift?.ks_p_value, 4)}
                </span>
              </div>
              <div>
                Wasserstein:{" "}
                <span className="text-slate-200">
                  {safeFixed(predict.drift?.wasserstein_distance, 5)}
                </span>
              </div>
              <div>
                Threshold τ:{" "}
                <span className="text-slate-200">
                  {safeFixed(predict.calibrated_threshold, 5)}
                </span>
              </div>
              <div>
                Cache / ms:{" "}
                <span className="text-slate-200">
                  {predict.cache_status ?? "N/A"} ({safeFixed(predict.latency_ms, 1)}ms)
                </span>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <MetricCard
          label="14-Day Realized Vol"
          value={hasVol ? fmtPct(volVal, 2, false) : "N/A"}
          valueClass={hasVol ? volColor(volVal) : "text-slate-400"}
          tooltip="Annualized 14-day realized volatility of daily market returns. Calm (<20%) is green; elevated (>20%) triggers amber or rose caution."
          subtext={predict.volatility_regime}
        />
        <MetricCard
          label="VIX Level"
          value={safeFixed(vixVal, 1)}
          valueClass={hasVix ? vixColor(vixVal) : "text-slate-400"}
          tooltip="Market fear gauge (India VIX / CBOE VIX / GVZ). Below 20 is calm; 20–30 is caution; above 30 signals high market stress."
          subtext={hasVix ? (vixVal > 30 ? "High Stress" : vixVal > 20 ? "Elevated" : "Calm") : undefined}
        />
        <MetricCard
          label="Predicted Return"
          value={hasPredRet ? fmtPct(predict.predicted_return, 3, true) : "N/A"}
          valueClass={
            hasPredRet
              ? predict.predicted_return >= 0
                ? "text-emerald-400"
                : "text-rose-400"
              : "text-slate-400"
          }
          tooltip="Model's expected next-day log return used alongside the calibrated threshold and hysteresis overlay — not a price target."
          subtext={`λ = ${safeFixed(predict.lam ?? lam, 2, "0.50")}`}
        />
        <MetricCard
          label="Drift Status"
          value={predict.drift?.status ? driftLabel(predict.drift.status) : "N/A"}
          valueClass={predict.drift?.status ? driftColor(predict.drift.status) : "text-slate-400"}
          tooltip="Kolmogorov-Smirnov distribution test comparing the latest 60-day return window against the training distribution."
          subtext={`As of ${predict.as_of_date}`}
        />
      </div>

      {/* Live News & Global Spillover Radar (isolated from historical price backtest) */}
      {newsRisk && (
        <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 shadow-sm space-y-4">
          <div className="flex items-center justify-between flex-wrap gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Live News &amp; Global Spillover Radar — {newsRisk.display_name}
              </h2>
              <p className="text-xs text-slate-400">
                Real-time headline risk radar (30m cache, isolated from 12-year walk-forward backtests) • Bounded Danger Adj:{" "}
                <span className="font-mono text-slate-200">
                  {newsRisk.news_risk_adjustment > 0 ? `+${newsRisk.news_risk_adjustment}` : newsRisk.news_risk_adjustment}
                </span>
              </p>
            </div>
            <span
              className={`text-[11px] font-medium px-2.5 py-1 rounded-full border ${
                newsRisk.source_status === "live"
                  ? "border-emerald-500/40 bg-emerald-950/40 text-emerald-300"
                  : newsRisk.source_status === "partial"
                    ? "border-amber-500/40 bg-amber-950/40 text-amber-300"
                    : "border-slate-600 bg-slate-900 text-slate-300"
              }`}
            >
              {newsRisk.source_status === "live"
                ? "Live RSS + GDELT"
                : newsRisk.source_status === "partial"
                  ? "Partial Live Feeds"
                  : "Offline Baseline Monitor"}
            </span>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <NewsBucketColumn
              title="Direct Market Headlines"
              subtitle={`Index & central-bank drivers for ${newsRisk.market}`}
              items={newsRisk.direct_headlines}
            />
            <NewsBucketColumn
              title="Indirect Global Spillover"
              subtitle="Oil/OPEC, tariffs, Treasury yields, FX & geopolitical shocks"
              items={newsRisk.indirect_headlines}
            />
          </div>
        </div>
      )}

      {/* Walk-Forward Equity + Drawdown Charts */}
      {equityData.length > 0 && (
        <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 shadow-sm space-y-4">
          <div className="flex items-center justify-between flex-wrap gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Out-of-Sample Walk-Forward Equity Curve — {predict.display_name}
              </h2>
              <p className="text-xs text-slate-400">
                Cumulative net return (%) after 10 bps transaction costs (λ = {safeFixed(benchmarks?.lam ?? lam, 2, "0.50")} VN-LinEx Shield vs. benchmarks)
              </p>
              <p className="text-[11px] text-slate-500 mt-0.5">
                Live signals refresh daily (as of {predict.as_of_date}); walk-forward curves reflect the verified OOS benchmark window ({String(equityData[0]?.date ?? "")} to {String(equityData[equityData.length - 1]?.date ?? "")}).
              </p>
            </div>
            <div className="flex flex-wrap gap-3">
              {EQUITY_STRATEGIES.map((s) => (
                <div key={s.key} className="flex items-center gap-1.5 text-xs text-slate-300">
                  <span
                    className="w-4 h-0.5 inline-block rounded"
                    style={{
                      backgroundColor: s.color,
                      borderBottom: s.dashed ? `2px dashed ${s.color}` : undefined,
                    }}
                  />
                  {s.label}
                </div>
              ))}
            </div>
          </div>

          <div className="w-full" style={{ height: 320 }}>
            <ResponsiveContainer width="100%" height={320}>
              <LineChart data={equityData} margin={{ top: 8, right: 12, left: 4, bottom: 0 }}>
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
                  tickFormatter={(v: number) => `${v >= 0 ? "+" : ""}${safeFixed(v, 0, "0")}%`}
                />
                <ReferenceLine y={0} stroke="#475569" strokeDasharray="3 3" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    border: "1px solid #334155",
                    borderRadius: "8px",
                    fontSize: "12px",
                    color: "#f1f5f9",
                  }}
                  formatter={(v, name) => [
                    `${Number(v ?? 0) >= 0 ? "+" : ""}${safeFixed(Number(v ?? 0), 2, "0.00")}%`,
                    String(name),
                  ]}
                />
                {EQUITY_STRATEGIES.map((s) => (
                  <Line
                    key={s.key}
                    type="monotone"
                    dataKey={s.label}
                    stroke={s.color}
                    strokeWidth={s.key.includes("AVP") ? 2.4 : 1.6}
                    strokeDasharray={s.dashed ? "5 3" : undefined}
                    dot={false}
                    isAnimationActive={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="pt-2 border-t border-slate-800/80">
            <div className="text-xs font-medium text-slate-400 mb-2">
              Underwater Drawdown (%) — VN-LinEx Shield vs. Buy &amp; Hold (λ = {safeFixed(benchmarks?.lam ?? lam, 2, "0.50")})
            </div>
            <div className="w-full" style={{ height: 160 }}>
              <ResponsiveContainer width="100%" height={160}>
                <AreaChart data={drawdownData} margin={{ top: 4, right: 12, left: 4, bottom: 0 }}>
                  <defs>
                    <linearGradient id="ddAvpGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#34d399" stopOpacity={0.35} />
                      <stop offset="95%" stopColor="#34d399" stopOpacity={0.02} />
                    </linearGradient>
                    <linearGradient id="ddBhGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#fb7185" stopOpacity={0.28} />
                      <stop offset="95%" stopColor="#fb7185" stopOpacity={0.02} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis
                    dataKey="date"
                    tick={{ fontSize: 10, fill: "#94a3b8" }}
                    tickLine={false}
                    minTickGap={45}
                  />
                  <YAxis
                    tick={{ fontSize: 10, fill: "#94a3b8" }}
                    tickLine={false}
                    tickFormatter={(v: number) => `${safeFixed(v, 0, "0")}%`}
                  />
                  <ReferenceLine y={0} stroke="#475569" />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0f172a",
                      border: "1px solid #334155",
                      borderRadius: "8px",
                      fontSize: "12px",
                      color: "#f1f5f9",
                    }}
                    formatter={(v, name) => [`${safeFixed(Number(v ?? 0), 2, "0.00")}%`, String(name)]}
                  />
                  <Area
                    type="monotone"
                    dataKey="Buy & Hold"
                    stroke="#fb7185"
                    fill="url(#ddBhGrad)"
                    strokeWidth={1.3}
                    dot={false}
                    isAnimationActive={false}
                  />
                  <Area
                    type="monotone"
                    dataKey="VN-LinEx Shield"
                    stroke="#34d399"
                    fill="url(#ddAvpGrad)"
                    strokeWidth={1.8}
                    dot={false}
                    isAnimationActive={false}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function NewsBucketColumn({
  title,
  subtitle,
  items,
}: {
  title: string;
  subtitle: string;
  items: NewsHeadlineItem[];
}) {
  return (
    <div className="bg-slate-900/50 border border-slate-800 rounded-xl p-4 space-y-3">
      <div>
        <div className="text-xs font-semibold text-slate-100">{title}</div>
        <div className="text-[11px] text-slate-400">{subtitle}</div>
      </div>
      <div className="space-y-2.5">
        {items.slice(0, 3).map((item, idx) => {
          const pillCls =
            item.sentiment === "Risk Alert"
              ? "border-rose-500/40 bg-rose-950/50 text-rose-300"
              : item.sentiment === "Positive"
                ? "border-emerald-500/40 bg-emerald-950/50 text-emerald-300"
                : "border-slate-600 bg-slate-800/80 text-slate-300";
          return (
            <div
              key={`${item.title}-${idx}`}
              className="border border-slate-800 bg-[#0d1322] rounded-lg p-3 space-y-1.5"
            >
              <div className="flex items-start justify-between gap-2">
                {item.url ? (
                  <a
                    href={item.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-xs font-medium text-slate-100 hover:text-emerald-300 leading-snug transition-colors"
                  >
                    {item.title}
                  </a>
                ) : (
                  <span className="text-xs font-medium text-slate-100 leading-snug">
                    {item.title}
                  </span>
                )}
                <span className={`text-[10px] font-semibold px-2 py-0.5 rounded-full border whitespace-nowrap ${pillCls}`}>
                  {item.sentiment}
                </span>
              </div>
              <div className="text-[11px] text-slate-300 leading-relaxed">
                {item.spillover_note}
              </div>
              <div className="text-[10px] text-slate-500 font-mono">
                {item.source} • {item.published_at}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function LoadingSkeleton() {
  return (
    <div className="space-y-6 animate-pulse">
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="h-52 bg-slate-900 border border-slate-800 rounded-xl" />
        <div className="h-52 bg-slate-900 border border-slate-800 rounded-xl" />
        <div className="h-52 bg-slate-900 border border-slate-800 rounded-xl" />
      </div>
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="h-24 bg-slate-900 border border-slate-800 rounded-xl" />
        <div className="h-24 bg-slate-900 border border-slate-800 rounded-xl" />
        <div className="h-24 bg-slate-900 border border-slate-800 rounded-xl" />
        <div className="h-24 bg-slate-900 border border-slate-800 rounded-xl" />
      </div>
      <div className="h-80 bg-slate-900 border border-slate-800 rounded-xl" />
    </div>
  );
}

function ErrorBanner({ message }: { message: string }) {
  return (
    <div className="bg-rose-950/30 border border-rose-500/40 rounded-xl p-6 text-center space-y-2">
      <div className="text-rose-400 font-semibold">Unable to reach QuantRisk API</div>
      <div className="text-xs text-rose-200/90 font-mono">{message}</div>
      <div className="text-xs text-slate-400 pt-1">
        Verify your configured{" "}
        <code className="bg-slate-900 px-2 py-0.5 rounded text-slate-200">
          NEXT_PUBLIC_API_URL
        </code>{" "}
        backend is reachable (free-tier cloud instances may take ~30–60s to wake).
      </div>
    </div>
  );
}
