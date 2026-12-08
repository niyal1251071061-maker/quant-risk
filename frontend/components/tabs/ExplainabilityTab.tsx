"use client";

import React, { useEffect, useState } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
  ReferenceLine,
} from "recharts";
import { fetchPredict, fetchHealth, fetchModelFeedback } from "@/lib/api";
import type {
  PredictResponse,
  HealthResponse,
  ModelFeedbackResponse,
  LamValue,
} from "@/lib/types";
import { driftColor, driftLabel, safeFixed, shapColor } from "@/lib/utils";

interface ExplainabilityTabProps {
  ticker: string;
  lam: LamValue;
  isQuantMode: boolean;
}

export default function ExplainabilityTab({
  ticker,
  lam,
  isQuantMode,
}: ExplainabilityTabProps) {
  const [predict, setPredict] = useState<PredictResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [feedbackState, setFeedbackState] = useState<{
    key: string;
    data: ModelFeedbackResponse | null;
  } | null>(null);
  const [loadedKey, setLoadedKey] = useState<string>("");
  const [errorState, setErrorState] = useState<{ key: string; message: string } | null>(null);
  const [showJson, setShowJson] = useState(false);

  const reqKey = `${ticker}:${lam}`;
  const loading = loadedKey !== reqKey && errorState?.key !== reqKey;
  const error = errorState?.key === reqKey ? errorState.message : null;
  const feedback = feedbackState?.key === reqKey ? feedbackState.data : null;

  useEffect(() => {
    let cancelled = false;
    Promise.all([fetchPredict(ticker, lam), fetchHealth()])
      .then(([p, h]) => {
        if (cancelled) return;
        setPredict(p);
        setHealth(h);
        setErrorState(null);
        setLoadedKey(reqKey);
      })
      .catch((e: Error) => {
        if (!cancelled) setErrorState({ key: reqKey, message: e.message });
      });

    fetchModelFeedback(ticker, lam)
      .then((f) => {
        if (!cancelled) setFeedbackState({ key: reqKey, data: f });
      })
      .catch(() => {
        if (!cancelled) setFeedbackState({ key: reqKey, data: null });
      });

    return () => {
      cancelled = true;
    };
  }, [ticker, lam, reqKey]);

  if (loading) {
    return (
      <div className="space-y-4 animate-pulse">
        <div className="h-64 bg-slate-900 border border-slate-800 rounded-xl" />
        <div className="h-24 bg-slate-900 border border-slate-800 rounded-xl" />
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
  if (!predict) return null;

  const shapData = (predict.top_shap_drivers ?? []).map((d) => ({
    name: isQuantMode ? d.feature : d.human_label,
    value: d.shap_value,
    feature_value: d.feature_value,
  }));

  return (
    <div className="space-y-6">
      {/* SHAP chart */}
      <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 shadow-sm">
        <div className="text-sm font-semibold text-slate-100 mb-1">
          Why This Signal? — Top SHAP Feature Drivers ({predict.display_name}, λ={safeFixed(lam, 2, "0.50")})
        </div>
        <div className="text-xs text-slate-400 mb-4 space-y-1">
          <div>
            <span className="text-emerald-400 font-semibold">Green bars</span> push the expected return upward toward staying invested;{" "}
            <span className="text-rose-400 font-semibold">red bars</span> pull it downward toward defensive cash.
          </div>
          {predict.recommended_allocation_pct < 50 &&
            (predict.top_shap_drivers?.[0]?.shap_value ?? 0) > 0 && (
              <div className="text-amber-300/90">
                Note: Volatility targeting and the 200-day trend filter can keep allocation defensive even when the top return-predictor SHAP feature is mildly positive.
              </div>
            )}
        </div>
        <div className="w-full" style={{ height: Math.max(220, shapData.length * 46) }}>
          <ResponsiveContainer width="100%" height={Math.max(220, shapData.length * 46)}>
            <BarChart
              data={shapData}
              layout="vertical"
              margin={{ top: 5, right: 32, left: 10, bottom: 5 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
              <XAxis
                type="number"
                tick={{ fontSize: 11, fill: "#94a3b8" }}
                tickLine={false}
                tickFormatter={(v: number) => safeFixed(v, 4, "0")}
              />
              <YAxis
                type="category"
                dataKey="name"
                tick={{ fontSize: 11, fill: "#e2e8f0" }}
                tickLine={false}
                width={200}
              />
              <ReferenceLine x={0} stroke="#64748b" />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#0f172a",
                  border: "1px solid #334155",
                  borderRadius: "8px",
                  fontSize: "12px",
                  color: "#f1f5f9",
                }}
                formatter={(v, _name, props) => [
                  safeFixed(v, 6),
                  `SHAP impact (feature value: ${safeFixed((props?.payload as { feature_value?: number } | undefined)?.feature_value, 4)})`,
                ]}
              />
              <Bar dataKey="value" radius={[0, 4, 4, 0]} isAnimationActive={false}>
                {shapData.map((entry, index) => (
                  <Cell key={index} fill={shapColor(entry.value)} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* System health cards */}
      {health && (
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
          <HealthCard
            label="API Status"
            value={health.status.toUpperCase()}
            valueClass={health.status === "ok" ? "text-emerald-400" : "text-rose-400"}
          />
          <HealthCard
            label="Database"
            value={health.db_backend}
            valueClass="text-slate-200"
          />
          <HealthCard
            label="Cache"
            value={health.cache_backend}
            valueClass="text-slate-200"
          />
          <HealthCard
            label="Loaded Models"
            value={`${health.loaded_models.length}`}
            valueClass="text-emerald-400"
            sub="5 markets × 5 λ"
          />
          <HealthCard
            label="API Uptime"
            value={`${safeFixed(health.uptime_seconds, 0, "0")}s`}
            valueClass="text-slate-200"
          />
        </div>
      )}

      {/* Causal Feedback & Calibration Card */}
      {feedback && (
        <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 shadow-sm space-y-3">
          <div className="flex items-center justify-between flex-wrap gap-2">
            <div>
              <div className="text-sm font-semibold text-slate-100">
                Causal Feedback &amp; Calibration ({feedback.display_name}, λ={safeFixed(feedback.lam, 2, "0.50")})
              </div>
              <div className="text-xs text-slate-400">
                Strictly lagged (t − 1) realized forecast error monitoring — zero future data used.
              </div>
            </div>
            <span className={`text-xs font-semibold ${driftColor(feedback.drift_status)}`}>
              Drift: {driftLabel(feedback.drift_status)}
            </span>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 pt-1">
            <div className="bg-slate-900/50 border border-slate-800 rounded-lg p-3.5">
              <div className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider mb-1">
                Trailing {feedback.window_days}d Hit Rate
              </div>
              <div className="text-lg font-mono font-bold text-slate-100">
                {safeFixed((feedback.trailing_30d_hit_rate ?? 0) * 100, 1)}%
              </div>
              <div className="text-xs text-slate-400 mt-1">
                30d MAE: {safeFixed(feedback.rolling_mae_30d, 5)} vs 252d med {safeFixed(feedback.baseline_mae_252d, 5)}
              </div>
            </div>
            <div className="bg-slate-900/50 border border-slate-800 rounded-lg p-3.5">
              <div className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider mb-1">
                Adaptive Confidence Multiplier
              </div>
              <div
                className={`text-lg font-mono font-bold ${
                  feedback.adaptive_confidence_multiplier >= 0.9
                    ? "text-emerald-400"
                    : feedback.adaptive_confidence_multiplier >= 0.7
                      ? "text-amber-400"
                      : "text-rose-400"
                }`}
              >
                {safeFixed(feedback.adaptive_confidence_multiplier, 2)}x
              </div>
              <div className="text-xs text-slate-400 mt-1">
                Error ratio: {safeFixed(feedback.error_ratio, 2)}x historical median
              </div>
            </div>
            <div className="bg-slate-900/50 border border-slate-800 rounded-lg p-3.5">
              <div className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider mb-1">
                Last Expanding Retrain
              </div>
              <div className="text-lg font-mono font-bold text-slate-100">
                {feedback.last_trained_date}
              </div>
              <div className="text-xs text-slate-400 mt-1">
                {feedback.train_rows} supervised bars
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Drift Monitoring Card */}
      <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 grid grid-cols-1 sm:grid-cols-3 gap-4 shadow-sm">
        <div>
          <div className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider mb-1">
            Drift Status
          </div>
          <div className={`text-lg font-bold ${driftColor(predict.drift.status)}`}>
            {driftLabel(predict.drift.status)}
          </div>
          <div className="text-xs text-slate-400 mt-1">
            Window: {predict.drift?.window_days ?? 60}d • As of {predict.as_of_date}
          </div>
        </div>
        <div>
          <div className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider mb-1">
            K-S p-value
          </div>
          <div className="text-lg font-mono text-slate-200">
            {safeFixed(predict.drift?.ks_p_value, 4)}
          </div>
          <div className="text-xs text-slate-400 mt-1">
            &lt;0.05 signals return distribution shift
          </div>
        </div>
        <div>
          <div className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider mb-1">
            Wasserstein Distance
          </div>
          <div className="text-lg font-mono text-slate-200">
            {safeFixed(predict.drift?.wasserstein_distance, 5)}
          </div>
          <div className="text-xs text-slate-400 mt-1">
            Normalized drift score: {safeFixed(predict.drift?.normalized_drift_score, 2)}
          </div>
        </div>
      </div>

      {/* Collapsed Developer JSON accordion */}
      {health && (
        <div className="bg-[#111827] border border-slate-800 rounded-xl overflow-hidden shadow-sm">
          <button
            type="button"
            onClick={() => setShowJson(!showJson)}
            className="w-full px-5 py-3 flex items-center justify-between text-xs font-medium text-slate-400 hover:text-slate-100 transition-colors cursor-pointer"
          >
            <span>Show Developer JSON — raw /health response</span>
            <span>{showJson ? "▲" : "▼"}</span>
          </button>
          {showJson && (
            <div className="border-t border-slate-800 p-4 bg-slate-950/60">
              <pre className="text-xs text-slate-300 overflow-x-auto leading-relaxed font-mono">
                {JSON.stringify(health, null, 2)}
              </pre>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function HealthCard({
  label,
  value,
  valueClass,
  sub,
}: {
  label: string;
  value: string;
  valueClass: string;
  sub?: string;
}) {
  return (
    <div className="bg-[#111827] border border-slate-800 rounded-xl p-3.5 shadow-sm">
      <div className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider mb-1">
        {label}
      </div>
      <div className={`text-base font-bold font-mono ${valueClass}`}>{value}</div>
      {sub && <div className="text-[11px] text-slate-400 mt-0.5">{sub}</div>}
    </div>
  );
}
