// Utility helpers

/** Null-safe number formatter; never throws on undefined, null, NaN, or Infinity. */
export function safeFixed(
  value: unknown,
  digits = 2,
  fallback = "N/A"
): string {
  if (typeof value === "number" && Number.isFinite(value)) {
    return value.toFixed(digits);
  }
  return fallback;
}

/** Format a decimal as a percentage string, e.g. 0.1306 → "+13.06%" (or "13.06%" if signed=false) */
export function fmtPct(val: number, decimals = 2, signed = true): string {
  if (!Number.isFinite(val)) return "N/A";
  const pct = val * 100;
  const sign = signed && pct > 0 ? "+" : "";
  return `${sign}${pct.toFixed(decimals)}%`;
}

/** Format a number that is already in percent units, e.g. -25.96 → "-25.96%" */
export function fmtPctRaw(val: number, decimals = 2, signed = true): string {
  if (!Number.isFinite(val)) return "N/A";
  const sign = signed && val > 0 ? "+" : "";
  return `${sign}${val.toFixed(decimals)}%`;
}

/** Format absolute currency with locale-appropriate grouping (en-IN for ₹, en-US for $) */
export function fmtCurrency(
  amount: number,
  symbol: string,
  decimals = 0
): string {
  if (!Number.isFinite(amount)) return "N/A";
  const locale = symbol === "₹" ? "en-IN" : "en-US";
  const abs = Math.abs(amount);
  const formatted = abs.toLocaleString(locale, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
  return `${symbol}${formatted}`;
}

/** Format signed currency value, e.g. +₹42,100 or -$1,200 */
export function fmtSignedCurrency(
  amount: number,
  symbol: string,
  decimals = 0
): string {
  if (!Number.isFinite(amount)) return "N/A";
  const sign = amount > 0 ? "+" : amount < 0 ? "-" : "";
  return `${sign}${fmtCurrency(Math.abs(amount), symbol, decimals)}`;
}

/** Format a ratio like Sharpe / Sortino */
export function fmtRatio(val: number | null | undefined, decimals = 3): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "N/A";
  return val.toFixed(decimals);
}

/** Map danger_score (0-100) to Tailwind colour class */
export function dangerColor(score: number): string {
  if (score < 35) return "text-emerald-400";
  if (score < 65) return "text-amber-400";
  return "text-rose-400";
}

/** Map danger_score to border/background accent */
export function dangerBg(score: number): string {
  if (score < 35) return "border-emerald-500/40 bg-emerald-950/20";
  if (score < 65) return "border-amber-500/40 bg-amber-950/20";
  return "border-rose-500/40 bg-rose-950/20";
}

/** Colour for signal badge */
export function signalColor(signalShort: string): string {
  if (signalShort === "Full Allocation" || signalShort === "Invested") {
    return "text-emerald-400";
  }
  if (signalShort === "Scaled Exposure") return "text-sky-400";
  if (signalShort === "Defensive") return "text-amber-400";
  return "text-rose-400";
}

export function signalBg(signalShort: string): string {
  if (signalShort === "Full Allocation" || signalShort === "Invested") {
    return "border-emerald-500/40 bg-emerald-950/25";
  }
  if (signalShort === "Scaled Exposure") {
    return "border-sky-500/40 bg-sky-950/25";
  }
  if (signalShort === "Defensive") {
    return "border-amber-500/40 bg-amber-950/25";
  }
  return "border-rose-500/40 bg-rose-950/25";
}

export function signalBadgeClasses(signalShort: string): string {
  if (signalShort === "Full Allocation" || signalShort === "Invested") {
    return "border-emerald-500/40 bg-emerald-950/50 text-emerald-400";
  }
  if (signalShort === "Scaled Exposure") {
    return "border-sky-500/40 bg-sky-950/50 text-sky-300";
  }
  if (signalShort === "Defensive") {
    return "border-amber-500/40 bg-amber-950/50 text-amber-300";
  }
  return "border-rose-500/40 bg-rose-950/50 text-rose-300";
}

/** Drift status label */
export function driftLabel(status: string): string {
  if (status === "normal" || status === "OK") return "Normal";
  if (status === "watch" || status === "WARNING") return "Watch";
  if (status === "retrain_recommended" || status === "CRITICAL") return "Retrain Recommended";
  return status;
}

/** Drift status colour */
export function driftColor(status: string): string {
  if (status === "normal" || status === "OK") return "text-emerald-400";
  if (status === "watch" || status === "WARNING") return "text-amber-400";
  return "text-rose-400";
}

/** Drift badge classes */
export function driftBadgeClasses(status: string): string {
  if (status === "normal" || status === "OK") {
    return "bg-emerald-950/60 text-emerald-300 border-emerald-500/40";
  }
  if (status === "watch" || status === "WARNING") {
    return "bg-amber-950/60 text-amber-300 border-amber-500/40";
  }
  return "bg-rose-950/60 text-rose-300 border-rose-500/40";
}

/** Convert SHAP value to bar colour */
export function shapColor(val: number): string {
  return val >= 0 ? "#34d399" : "#fb7185";
}

/** Volatility — elevated volatility is BAD (amber/rose); calm volatility is emerald. */
export function volColor(vol: number): string {
  if (vol >= 0.3) return "text-rose-400";
  if (vol >= 0.2) return "text-amber-400";
  return "text-emerald-400";
}

/** VIX level — high VIX is danger */
export function vixColor(vix: number): string {
  if (vix > 30) return "text-rose-400";
  if (vix > 20) return "text-amber-400";
  return "text-emerald-400";
}
