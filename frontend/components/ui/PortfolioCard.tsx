"use client";

import React from "react";
import { fmtCurrency, fmtPctRaw, fmtSignedCurrency } from "@/lib/utils";
import type { StrategySimResult } from "@/lib/types";

interface PortfolioCardProps {
  result: StrategySimResult;
  startingCapital: number;
  currencySymbol: string;
  highlight?: boolean;
}

export default function PortfolioCard({
  result,
  startingCapital,
  currencySymbol,
  highlight = false,
}: PortfolioCardProps) {
  const isPositive = result.total_profit >= 0;
  const plColor = isPositive ? "text-emerald-400" : "text-rose-400";
  const borderClass = highlight
    ? "border-emerald-500/60 bg-emerald-950/10"
    : "border-slate-800 bg-[#111827]";

  return (
    <div
      className={`border ${borderClass} rounded-xl p-4 flex flex-col gap-3 relative shadow-sm`}
    >
      {highlight && (
        <span className="absolute -top-2.5 left-4 text-[10px] font-bold bg-emerald-600 text-white px-2.5 py-0.5 rounded-full uppercase tracking-wider shadow">
          VN-LinEx Shield
        </span>
      )}
      <div className="text-sm font-semibold text-slate-100 pt-0.5">
        {result.strategy}
      </div>
      <div className="flex justify-between items-end">
        <div>
          <div className="text-[11px] text-slate-400">Starting Capital</div>
          <div className="text-sm text-slate-300 font-mono tabular-nums">
            {fmtCurrency(startingCapital, currencySymbol)}
          </div>
        </div>
        <div className="text-slate-500 text-sm">→</div>
        <div className="text-right">
          <div className="text-[11px] text-slate-400">Final Value</div>
          <div className="text-base text-white font-mono font-bold tabular-nums">
            {fmtCurrency(result.final_value, currencySymbol)}
          </div>
        </div>
      </div>
      <div className="border-t border-slate-800 pt-2.5 flex justify-between gap-2">
        <div>
          <div className="text-[11px] text-slate-400">Net Profit / Loss</div>
          <div className={`text-sm font-bold font-mono tabular-nums ${plColor}`}>
            {fmtSignedCurrency(result.total_profit, currencySymbol)}
          </div>
          <div className={`text-[11px] font-mono tabular-nums ${plColor}`}>
            ({fmtPctRaw(result.total_return_pct)})
          </div>
        </div>
        <div className="text-right">
          <div className="text-[11px] text-slate-400">Worst Crash Loss</div>
          <div className="text-sm text-rose-400 font-mono font-semibold tabular-nums">
            -{fmtCurrency(Math.abs(result.worst_crash_loss), currencySymbol)}
          </div>
          <div className="text-[11px] text-slate-400 font-mono tabular-nums">
            ({fmtPctRaw(result.mdd_pct)})
          </div>
        </div>
      </div>
    </div>
  );
}
