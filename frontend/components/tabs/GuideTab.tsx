"use client";

import React, { useState } from "react";

const GLOSSARY: { term: string; def: string }[] = [
  { term: "AVP-Loss (λ)", def: "Asymmetric Variance Penalty loss function. Penalizes downside prediction errors more heavily than upside misses. Higher λ increases downside caution." },
  { term: "VN-LinEx", def: "Volatility-Normalized Linear-Exponential asymmetric loss. Normalizes errors by 14-day daily volatility and scales asymmetry by trailing 252-day volatility z-score with smooth [-8, 8] linear continuation and strictly positive Hessian." },
  { term: "CVaR (95%)", def: "Conditional Value at Risk (Expected Shortfall) at 95% confidence — the average loss on the worst 5% of trading days, measuring extreme crash tail exposure." },
  { term: "λ (Lambda)", def: "Controls AVP-Loss asymmetry. λ=0.00 behaves like symmetric MSE; λ=0.50 is the validated Balanced Shield; λ=1.00–2.50 is stricter and spends more days in cash." },
  { term: "CAGR", def: "Compound Annual Growth Rate — the annualized percentage return assuming compounding over the evaluation window." },
  { term: "MDD", def: "Maximum Drawdown — the largest peak-to-trough percentage drop. Lower loss magnitude means better capital preservation." },
  { term: "Sharpe Ratio", def: "Risk-adjusted return: annualized mean return divided by annualized volatility. Higher is better." },
  { term: "Sortino Ratio", def: "Downside-risk-adjusted return: divides return only by negative return volatility instead of total volatility." },
  { term: "Calmar Ratio", def: "CAGR divided by |MDD|. Measures return earned per unit of worst historical drawdown." },
  { term: "VIX", def: "Volatility Index (India VIX / CBOE VIX / GVZ) — measures expected short-term market turbulence. Above 20 indicates elevated fear." },
  { term: "SHAP", def: "SHapley Additive exPlanations — attributes today's prediction to each input feature. Green bars push toward staying invested; red bars push toward cash." },
  { term: "K-S Test", def: "Kolmogorov-Smirnov statistical test comparing recent 60-day returns against the training window. A p-value below 0.05 signals regime drift." },
  { term: "Wasserstein Distance", def: "Earth-mover distance measuring how far recent return distributions have shifted from the historical baseline." },
  { term: "OHLCV", def: "Open, High, Low, Close, Volume — standard daily market bars used to engineer strictly causal features." },
  { term: "bps (Basis Points)", def: "1 bps = 0.01%. QuantRisk deducts 10 bps (0.10%) per unit turnover on every position switch to model realistic trading friction." },
  { term: "Walk-Forward", def: "Strict expanding-window evaluation: models are trained only on past data (with a 1-day purge gap) and scored strictly on unseen future dates." },
  { term: "Exposure %", def: "Percentage of out-of-sample trading days the strategy held equity exposure instead of defensive cash." },
  { term: "Turnover", def: "Annualized position changes per year. The 5-day hysteresis overlay suppresses noisy daily whipsaws and lowers turnover." },
  { term: "SMA-200", def: "200-day Simple Moving Average trend filter — invests when price > 200-day average and shifts to cash otherwise." },
  { term: "MSE / Huber Loss", def: "Symmetric regression loss baselines (Mean Squared Error and robust Huber loss) benchmarked directly against AVP-Loss." },
];

export default function GuideTab() {
  const [search, setSearch] = useState("");

  const filtered = GLOSSARY.filter(
    (g) =>
      g.term.toLowerCase().includes(search.toLowerCase()) ||
      g.def.toLowerCase().includes(search.toLowerCase())
  );

  return (
    <div className="space-y-6 max-w-4xl">
      {/* What is QuantRisk */}
      <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 shadow-sm">
        <div className="text-base font-bold text-white mb-2">What Is QuantRisk For?</div>
        <div className="text-sm text-slate-300 leading-relaxed space-y-2">
          <p>
            QuantRisk is a <span className="text-emerald-400 font-medium">read-only educational research platform</span>{" "}
            demonstrating walk-forward risk-mitigation strategies across NIFTY 50, Bank Nifty, S&amp;P 500, NASDAQ-100, and Gold ETF.
          </p>
          <p>
            It does <span className="text-amber-400 font-medium">not</span> provide financial advice, store personal user data, or place broker orders.
          </p>
        </div>
      </div>

      {/* 30-Second Quick Start */}
      <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 shadow-sm">
        <div className="text-base font-bold text-white mb-4">How to Use QuantRisk in 30 Seconds</div>
        <div className="space-y-4">
          {[
            {
              step: "1",
              title: "Choose a Market in the Top Bar",
              desc: "Switch instantly between NIFTY 50, Bank Nifty, S&P 500, NASDAQ-100, and Gold ETF.",
              color: "bg-emerald-600",
            },
            {
              step: "2",
              title: "Pick Your Risk Shield Level",
              desc: "Simple Mode offers Low (λ=0.25), Balanced (λ=0.50 default), and Strict (λ=1.00). Flip Quant Mode on to inspect all 5 λ values and full statistical tables.",
              color: "bg-sky-600",
            },
            {
              step: "3",
              title: "Inspect Overview, Crash Simulator & SHAP Drivers",
              desc: "Check today's 0–100 Danger Gauge, test historical crises in real ₹/$ currency, and verify which features drive the model.",
              color: "bg-amber-600",
            },
          ].map(({ step, title, desc, color }) => (
            <div key={step} className="flex items-start gap-4">
              <div
                className={`${color} text-white text-sm font-black w-7 h-7 rounded-full flex items-center justify-center flex-shrink-0 mt-0.5`}
              >
                {step}
              </div>
              <div>
                <div className="text-sm font-semibold text-slate-100 mb-0.5">{title}</div>
                <div className="text-xs text-slate-400 leading-relaxed">{desc}</div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Searchable Glossary */}
      <div className="bg-[#111827] border border-slate-800 rounded-xl overflow-hidden shadow-sm">
        <div className="px-5 py-4 border-b border-slate-800 flex items-center gap-3 flex-wrap">
          <div className="text-base font-bold text-white">Plain-English Glossary ({filtered.length})</div>
          <input
            type="text"
            placeholder="Search terms…"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="ml-auto bg-slate-900 border border-slate-700 rounded-lg px-3 py-1.5 text-xs text-white w-56 focus:outline-none focus:border-emerald-500 placeholder-slate-500"
          />
        </div>
        <div className="divide-y divide-slate-800">
          {filtered.map(({ term, def }) => (
            <div key={term} className="px-5 py-3.5 hover:bg-slate-800/30 transition-colors">
              <div className="text-sm font-semibold text-emerald-400 mb-1">{term}</div>
              <div className="text-xs text-slate-300 leading-relaxed">{def}</div>
            </div>
          ))}
          {filtered.length === 0 && (
            <div className="px-5 py-6 text-center text-sm text-slate-500">
              No terms match &ldquo;{search}&rdquo;
            </div>
          )}
        </div>
      </div>

      {/* Full Forms */}
      <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 shadow-sm">
        <div className="text-base font-bold text-white mb-3">Full Forms Reference</div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-2 text-xs text-slate-300">
          {[
            ["AVP", "Asymmetric Variance Penalty"],
            ["VN-LinEx", "Volatility-Normalized Linear-Exponential Loss"],
            ["CVaR", "Conditional Value at Risk (Expected Shortfall)"],
            ["CAGR", "Compound Annual Growth Rate"],
            ["MDD", "Maximum Drawdown"],
            ["SHAP", "SHapley Additive exPlanations"],
            ["VIX", "CBOE Volatility Index"],
            ["INDIAVIX", "India VIX (NSE Volatility Index)"],
            ["GVZ", "CBOE Gold ETF Volatility Index"],
            ["OOS", "Out-Of-Sample (test period)"],
            ["K-S", "Kolmogorov-Smirnov Statistical Test"],
            ["DM", "Diebold-Mariano Forecast Accuracy Test"],
            ["SMA", "Simple Moving Average"],
            ["OHLCV", "Open, High, Low, Close, Volume"],
            ["MSE", "Mean Squared Error"],
            ["RMSE", "Root Mean Squared Error"],
            ["bps", "Basis Points (1 bps = 0.01%)"],
            ["RSI", "Relative Strength Index"],
            ["ATR", "Average True Range"],
            ["CORS", "Cross-Origin Resource Sharing"],
          ].map(([abbr, full]) => (
            <div key={abbr} className="flex gap-2">
              <span className="font-mono text-emerald-400 w-20 flex-shrink-0 font-semibold">{abbr}</span>
              <span>{full}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
