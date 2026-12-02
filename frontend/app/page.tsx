"use client";

import React, { useEffect, useState } from "react";
import Header from "@/components/Header";
import DisclaimerBar from "@/components/DisclaimerBar";
import OverviewTab from "@/components/tabs/OverviewTab";
import SimulatorTab from "@/components/tabs/SimulatorTab";
import PortfolioTab from "@/components/tabs/PortfolioTab";
import ComparisonTab from "@/components/tabs/ComparisonTab";
import ExplainabilityTab from "@/components/tabs/ExplainabilityTab";
import GuideTab from "@/components/tabs/GuideTab";
import { fetchMarkets, onColdStartChange } from "@/lib/api";
import type { LamValue, MarketMeta, TabId } from "@/lib/types";

const TABS: { id: TabId; label: string }[] = [
  { id: "overview", label: "Overview & Risk Shield" },
  { id: "simulator", label: "Portfolio Crash Simulator" },
  { id: "portfolio", label: "Portfolio Mixer" },
  { id: "comparison", label: "Model Comparison" },
  { id: "explainability", label: "Why This Signal?" },
  { id: "guide", label: "User Guide & Full Forms" },
];

const DEFAULT_MARKETS: MarketMeta[] = [
  { ticker: "^NSEI", market: "NIFTY50", display_name: "NIFTY 50 (India)", region: "India", currency: "INR", currency_symbol: "₹", default_capital: 100000 },
  { ticker: "^NSEBANK", market: "BANKNIFTY", display_name: "Bank Nifty (India)", region: "India", currency: "INR", currency_symbol: "₹", default_capital: 100000 },
  { ticker: "^GSPC", market: "SP500", display_name: "S&P 500 (US)", region: "US", currency: "USD", currency_symbol: "$", default_capital: 10000 },
  { ticker: "QQQ", market: "QQQ", display_name: "NASDAQ-100 Tech (US)", region: "US", currency: "USD", currency_symbol: "$", default_capital: 10000 },
  { ticker: "GLD", market: "GLD", display_name: "Gold ETF (Safe Haven)", region: "US", currency: "USD", currency_symbol: "$", default_capital: 10000 },
];

export default function Page() {
  const [markets, setMarkets] = useState<MarketMeta[]>(DEFAULT_MARKETS);
  const [selectedTicker, setSelectedTicker] = useState<string>("^NSEI");
  const [selectedLam, setSelectedLam] = useState<LamValue>(0.5);
  const [isQuantMode, setIsQuantMode] = useState(false);
  const [activeTab, setActiveTab] = useState<TabId>("overview");
  const [driftStatus, setDriftStatus] = useState<string | undefined>(undefined);
  const [apiLatencyMs, setApiLatencyMs] = useState<number | undefined>(undefined);
  const [isWakingUp, setIsWakingUp] = useState(false);

  useEffect(() => {
    const unsubscribe = onColdStartChange(setIsWakingUp);
    fetchMarkets()
      .then((r) => {
        if (r.markets && r.markets.length > 0) setMarkets(r.markets);
      })
      .catch(() => {
        /* keep fallback defaults when offline */
      });
    return unsubscribe;
  }, []);

  const selectedMarket = markets.find((m) => m.ticker === selectedTicker) ?? markets[0];

  return (
    <div className="min-h-screen bg-[#0B0F19] text-slate-100">
      {/* Unified sticky top shell — prevents header/tab overlap at any viewport width */}
      <div className="sticky top-0 z-50 bg-[#0B0F19]/95 backdrop-blur">
        <Header
          markets={markets}
          selectedTicker={selectedTicker}
          onTickerChange={setSelectedTicker}
          selectedLam={selectedLam}
          onLamChange={setSelectedLam}
          isQuantMode={isQuantMode}
          onModeToggle={() => setIsQuantMode((v) => !v)}
          driftStatus={driftStatus}
          apiLatencyMs={apiLatencyMs}
        />
        <DisclaimerBar />
        <nav
          aria-label="Primary sections"
          className="border-b border-slate-800 bg-[#0B0F19]"
        >
          <div className="max-w-7xl mx-auto px-4 flex gap-1 overflow-x-auto scrollbar-hide">
            {TABS.map(({ id, label }) => {
              const active = activeTab === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setActiveTab(id)}
                  className={`px-4 py-3 text-sm font-medium whitespace-nowrap border-b-2 transition-all cursor-pointer focus:outline-none focus-visible:text-white ${
                    active
                      ? "border-emerald-500 text-emerald-400 font-semibold"
                      : "border-transparent text-slate-400 hover:text-slate-100"
                  }`}
                >
                  {label}
                </button>
              );
            })}
          </div>
        </nav>
      </div>

      {/* Tab content */}
      <main className="max-w-7xl mx-auto px-4 py-6">
        {isWakingUp && (
          <div
            role="status"
            className="mb-4 flex items-center gap-3 rounded-xl border border-amber-500/40 bg-amber-950/30 px-4 py-3 text-sm text-amber-200"
          >
            <span className="h-2.5 w-2.5 shrink-0 rounded-full bg-amber-400 animate-ping" />
            <span>
              Waking up cloud analytics engine (first load takes ~30–60s on free tier)...
            </span>
          </div>
        )}
        {activeTab === "overview" && (
          <OverviewTab
            ticker={selectedTicker}
            lam={selectedLam}
            isQuantMode={isQuantMode}
            onDriftUpdate={setDriftStatus}
            onLatencyUpdate={setApiLatencyMs}
          />
        )}
        {activeTab === "simulator" && (
          <SimulatorTab
            key={selectedTicker}
            ticker={selectedTicker}
            lam={selectedLam}
            defaultCapital={selectedMarket.default_capital}
            currencySymbol={selectedMarket.currency_symbol}
          />
        )}
        {activeTab === "portfolio" && <PortfolioTab lam={selectedLam} />}
        {activeTab === "comparison" && (
          <ComparisonTab
            ticker={selectedTicker}
            lam={selectedLam}
            isQuantMode={isQuantMode}
          />
        )}
        {activeTab === "explainability" && (
          <ExplainabilityTab
            ticker={selectedTicker}
            lam={selectedLam}
            isQuantMode={isQuantMode}
          />
        )}
        {activeTab === "guide" && <GuideTab />}
      </main>
    </div>
  );
}
