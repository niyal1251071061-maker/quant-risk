"use client";

import React from "react";
import { ShieldCheck } from "lucide-react";
import type { MarketMeta, LamValue } from "@/lib/types";
import { driftBadgeClasses, driftLabel, safeFixed } from "@/lib/utils";

interface HeaderProps {
  markets: MarketMeta[];
  selectedTicker: string;
  onTickerChange: (ticker: string) => void;
  selectedLam: LamValue;
  onLamChange: (lam: LamValue) => void;
  isQuantMode: boolean;
  onModeToggle: () => void;
  driftStatus?: string;
  apiLatencyMs?: number;
}

const SIMPLE_LAMS: { lam: LamValue; label: string; desc: string }[] = [
  { lam: 0.25, label: "Low", desc: "λ=0.25" },
  { lam: 0.5, label: "Balanced", desc: "λ=0.5" },
  { lam: 1.0, label: "Strict", desc: "λ=1.0" },
];

const ALL_LAMS: LamValue[] = [0.0, 0.25, 0.5, 1.0, 2.5];

export default function Header({
  markets,
  selectedTicker,
  onTickerChange,
  selectedLam,
  onLamChange,
  isQuantMode,
  onModeToggle,
  driftStatus,
  apiLatencyMs,
}: HeaderProps) {
  return (
    <header className="bg-[#0B0F19]/95 backdrop-blur border-b border-slate-800 px-4 py-3.5">
      <div className="max-w-7xl mx-auto space-y-3">
        {/* Top row: Brand + status pills + mode toggle */}
        <div className="flex items-center justify-between gap-4 flex-wrap">
          <div className="flex items-center gap-3 flex-wrap">
            <div className="flex items-center gap-2">
              <div className="w-7 h-7 rounded-lg bg-emerald-500/15 border border-emerald-500/40 flex items-center justify-center text-emerald-400">
                <ShieldCheck className="w-4 h-4" />
              </div>
              <span className="text-xl font-extrabold tracking-tight text-white">
                Quant<span className="text-emerald-400">Risk</span>
              </span>
            </div>
            <div className="hidden sm:flex items-center gap-1.5 flex-wrap">
              <span className="text-[11px] font-semibold px-2.5 py-0.5 rounded-full border bg-emerald-950/50 text-emerald-300 border-emerald-500/30">
                Read-Only • Zero PII
              </span>
              <span className="text-[11px] font-semibold px-2.5 py-0.5 rounded-full border bg-slate-800/80 text-slate-300 border-slate-700">
                Walk-Forward Verified
              </span>
              {driftStatus && (
                <span
                  className={`text-[11px] font-semibold px-2.5 py-0.5 rounded-full border ${driftBadgeClasses(driftStatus)}`}
                >
                  Drift: {driftLabel(driftStatus)}
                </span>
              )}
              {apiLatencyMs !== undefined && (
                <span className="text-[11px] font-mono font-semibold px-2.5 py-0.5 rounded-full border border-slate-700 bg-slate-800/80 text-slate-300">
                  API: {apiLatencyMs < 1 ? "<1" : safeFixed(apiLatencyMs, 0, "1")} ms
                </span>
              )}
            </div>
          </div>

          {/* Simple / Quant Mode toggle */}
          <div className="flex items-center gap-2.5 bg-slate-900/90 border border-slate-800 rounded-full px-3 py-1 text-xs font-medium">
            <span
              className={`transition-colors ${!isQuantMode ? "text-emerald-400 font-semibold" : "text-slate-400"}`}
            >
              Simple Mode
            </span>
            <button
              type="button"
              role="switch"
              aria-checked={isQuantMode}
              onClick={onModeToggle}
              className={`relative w-10 h-5 rounded-full transition-colors cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400 ${
                isQuantMode ? "bg-emerald-600" : "bg-slate-700"
              }`}
              aria-label="Toggle Simple or Quant mode"
            >
              <span
                className={`absolute top-0.5 left-0.5 w-4 h-4 rounded-full bg-white shadow transition-transform ${
                  isQuantMode ? "translate-x-5" : "translate-x-0"
                }`}
              />
            </button>
            <span
              className={`transition-colors ${isQuantMode ? "text-emerald-400 font-semibold" : "text-slate-400"}`}
            >
              Quant Mode
            </span>
          </div>
        </div>

        {/* Control bar: Market + Lambda selectors (always visible) */}
        <div className="flex items-center justify-between gap-4 flex-wrap pt-1 border-t border-slate-800/70">
          {/* Market selector */}
          <div className="flex items-center gap-1.5 flex-wrap">
            <span className="text-xs font-semibold text-slate-400 mr-1 uppercase tracking-wider">
              Market:
            </span>
            {markets.map((m) => {
              const active = selectedTicker === m.ticker;
              return (
                <button
                  key={m.ticker}
                  type="button"
                  onClick={() => onTickerChange(m.ticker)}
                  className={`text-xs px-3 py-1.5 rounded-lg border font-medium transition-all cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400 ${
                    active
                      ? "bg-emerald-600 border-emerald-500 text-white shadow-sm shadow-emerald-950/60"
                      : "bg-slate-900 border-slate-700/80 text-slate-300 hover:border-slate-500 hover:text-white"
                  }`}
                >
                  {m.display_name}
                </button>
              );
            })}
          </div>

          {/* Lambda / Risk Shield selector */}
          <div className="flex items-center gap-1.5 flex-wrap">
            <span className="text-xs font-semibold text-slate-400 mr-1 uppercase tracking-wider">
              {isQuantMode ? "Asymmetry λ:" : "Risk Shield:"}
            </span>
            {isQuantMode
              ? ALL_LAMS.map((l) => {
                  const active = selectedLam === l;
                  return (
                    <button
                      key={l}
                      type="button"
                      onClick={() => onLamChange(l)}
                      className={`text-xs px-2.5 py-1.5 rounded-lg border font-mono transition-all cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400 ${
                        active
                          ? "bg-emerald-600 border-emerald-500 text-white shadow-sm"
                          : "bg-slate-900 border-slate-700/80 text-slate-300 hover:border-slate-500 hover:text-white"
                      }`}
                    >
                      {safeFixed(l, 2)}
                    </button>
                  );
                })
              : SIMPLE_LAMS.map(({ lam, label, desc }) => {
                  const active = selectedLam === lam;
                  return (
                    <button
                      key={lam}
                      type="button"
                      onClick={() => onLamChange(lam)}
                      className={`text-xs px-3 py-1.5 rounded-lg border font-medium transition-all cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400 ${
                        active
                          ? "bg-emerald-600 border-emerald-500 text-white shadow-sm"
                          : "bg-slate-900 border-slate-700/80 text-slate-300 hover:border-slate-500 hover:text-white"
                      }`}
                    >
                      {label}{" "}
                      <span className="opacity-75 font-mono text-[10px]">
                        ({desc})
                      </span>
                    </button>
                  );
                })}
          </div>
        </div>
      </div>
    </header>
  );
}
