"use client";

import React from "react";

interface MetricCardProps {
  label: string;
  value: string;
  valueClass?: string;
  tooltip?: string;
  subtext?: string;
}

export default function MetricCard({
  label,
  value,
  valueClass = "text-slate-100",
  tooltip,
  subtext,
}: MetricCardProps) {
  return (
    <div className="relative bg-[#111827] border border-slate-800 hover:border-slate-700 transition-colors rounded-xl p-4 flex flex-col gap-1.5 shadow-sm">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] text-slate-400 uppercase tracking-wider font-semibold">
          {label}
        </span>
        {tooltip && (
          <div className="relative group flex-shrink-0">
            <button
              type="button"
              aria-label={`Info about ${label}`}
              className="w-4 h-4 rounded-full border border-slate-600/80 bg-slate-800/90 text-slate-400 hover:text-white hover:border-slate-400 inline-flex items-center justify-center text-[10px] font-bold transition-colors cursor-help focus:outline-none focus:ring-1 focus:ring-emerald-400"
            >
              i
            </button>
            <div className="absolute bottom-full right-0 mb-2 w-60 bg-[#1e293b] border border-slate-600 text-slate-200 text-xs rounded-lg p-2.5 shadow-xl opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 pointer-events-none transition-opacity z-50 leading-relaxed font-normal normal-case tracking-normal">
              {tooltip}
            </div>
          </div>
        )}
      </div>
      <span className={`text-xl font-bold tabular-nums ${valueClass}`}>
        {value}
      </span>
      {subtext && (
        <span className="text-xs text-slate-400">{subtext}</span>
      )}
    </div>
  );
}
