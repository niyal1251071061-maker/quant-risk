"use client";

export default function DisclaimerBar() {
  return (
    <div className="bg-slate-900/80 border-b border-slate-800 px-4 py-1.5 text-center">
      <p className="text-[11px] text-slate-500">
        <span className="font-semibold text-slate-400">Research Only</span> —
        QuantRisk is an educational demonstration of walk-forward quantitative
        strategies. It does not constitute financial advice. Past performance is
        not indicative of future results. No real orders are placed.
      </p>
    </div>
  );
}
