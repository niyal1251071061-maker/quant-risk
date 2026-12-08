import { jsPDF } from "jspdf";
import autoTable from "jspdf-autotable";
import { driftLabel, safeFixed } from "@/lib/utils";
import type { LamValue, NewsHeadlineItem, NewsRiskResponse, PredictResponse } from "@/lib/types";

export interface RiskBriefPdfInput {
  predict: PredictResponse;
  newsRisk?: NewsRiskResponse | null;
  lam: LamValue;
}

interface JsPdfWithAutoTable extends jsPDF {
  lastAutoTable?: {
    finalY: number;
  };
}

function toAscii(value: unknown): string {
  const raw = String(value ?? "");
  return raw
    .replaceAll("₹", "INR ")
    .replaceAll("λ", "lambda")
    .replaceAll("—", "-")
    .replaceAll("–", "-")
    .replaceAll("→", "->")
    .replaceAll("≥", ">=")
    .replaceAll("≤", "<=")
    .replaceAll("•", "*")
    .replaceAll("“", '"')
    .replaceAll("”", '"')
    .replaceAll("‘", "'")
    .replaceAll("’", "'")
    .replace(/[^\x20-\x7E]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function toFileSlug(value: string): string {
  const cleaned = toAscii(value).replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "");
  return cleaned || "REPORT";
}

function truncateText(text: string, maxLen: number): string {
  const clean = toAscii(text);
  if (clean.length <= maxLen) return clean;
  return `${clean.slice(0, Math.max(0, maxLen - 3))}...`;
}

function extractBriefBullets(raw: unknown): string[] {
  if (Array.isArray(raw)) {
    const cleaned = raw.map((item) => toAscii(item)).filter(Boolean).slice(0, 4);
    if (cleaned.length > 0) return cleaned;
  } else if (typeof raw === "string") {
    const cleanText = toAscii(raw);
    if (cleanText.length > 0) {
      const sentences = cleanText
        .split(/(?<=[.!?])\s+(?=[A-Z0-9])/)
        .map((s) => s.trim())
        .filter(Boolean)
        .slice(0, 4);
      if (sentences.length > 0) return sentences;
    }
  }
  return ["No automated summary available for this snapshot."];
}

export function downloadRiskBriefPdf({ predict, newsRisk, lam }: RiskBriefPdfInput): string {
  const doc = new jsPDF({
    orientation: "portrait",
    unit: "mm",
    format: "a4",
  }) as JsPdfWithAutoTable;

  const pageWidth = doc.internal.pageSize.getWidth();
  const pageHeight = doc.internal.pageSize.getHeight();
  const margin = 12;
  const contentWidth = pageWidth - margin * 2;

  const activeLam = predict.lam ?? lam;
  const quantDanger = predict.quant_danger_score ?? predict.danger_score;
  const newsAdj = newsRisk?.news_risk_adjustment ?? predict.news_risk_adjustment ?? 0;
  const combinedDanger = predict.combined_danger_score ?? predict.danger_score;
  const newsSign = newsAdj > 0 ? "+" : "";

  // Executive header banner
  doc.setFillColor(15, 23, 42);
  doc.rect(0, 0, pageWidth, 25, "F");

  doc.setTextColor(255, 255, 255);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(14);
  doc.text("QuantRisk Analytical Risk Brief", margin, 10);

  doc.setFont("helvetica", "normal");
  doc.setFontSize(8.5);
  doc.setTextColor(203, 213, 225);
  const subtitle = `${toAscii(predict.display_name || predict.market)} (${toAscii(predict.ticker)}) | Shield lambda = ${safeFixed(activeLam, 2)} | Data as of: ${toAscii(predict.as_of_date)}`;
  doc.text(truncateText(subtitle, 110), margin, 16);

  doc.setFontSize(7.5);
  doc.setTextColor(251, 191, 36);
  doc.text("Analytical Decision-Support Tool Only - Non-Advisory (Zero PII)", margin, 21.5);

  let y = 30;

  // Section 1: Core KPI Summary Table
  doc.setTextColor(15, 23, 42);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(10);
  doc.text("Core Quantitative & Regime Summary", margin, y);
  y += 2;

  const volPct =
    typeof predict.volatility_14d === "number" && Number.isFinite(predict.volatility_14d)
      ? predict.volatility_14d * 100
      : null;

  const signalAscii = toAscii(predict.signal);
  const signalAllocationText = signalAscii.includes("%")
    ? signalAscii
    : `${signalAscii} (${safeFixed(predict.recommended_allocation_pct, 1)}%)`;

  autoTable(doc, {
    startY: y,
    margin: { left: margin, right: margin },
    theme: "grid",
    styles: {
      fontSize: 7.5,
      cellPadding: 1.6,
      textColor: [30, 41, 59],
      lineColor: [226, 232, 240],
    },
    headStyles: {
      fillColor: [30, 41, 59],
      textColor: [255, 255, 255],
      fontStyle: "bold",
    },
    head: [["Risk Metric", "Current Value", "Market Context", "Current Value"]],
    body: [
      [
        "Quant Danger Score",
        `${safeFixed(quantDanger, 0)} / 100`,
        "Signal & Target Allocation",
        signalAllocationText,
      ],
      [
        "News Risk Adjustment",
        `${newsSign}${safeFixed(newsAdj, 1)} pts`,
        "14d Vol & Regime",
        `${safeFixed(volPct, 2)}% (${toAscii(predict.volatility_regime)})`,
      ],
      [
        "Combined Danger Score",
        `${safeFixed(combinedDanger, 0)} / 100 (${toAscii(predict.danger_label)})`,
        "VIX Close",
        safeFixed(predict.vix_close, 2, "N/A"),
      ],
      [
        "Pred Ret vs Threshold",
        `${safeFixed(predict.predicted_return * 100, 2)}% / ${safeFixed(predict.calibrated_threshold * 100, 2)}%`,
        "Drift Status",
        `${toAscii(driftLabel(predict.drift?.status ?? "unknown"))} (KS p=${safeFixed(predict.drift?.ks_p_value, 3)})`,
      ],
    ],
  });

  y = (doc.lastAutoTable?.finalY ?? y + 28) + 5;

  // Section 2: Plain-English Risk Brief
  doc.setTextColor(15, 23, 42);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(10);
  doc.text("Plain-English Risk Brief", margin, y);
  y += 4;

  doc.setFont("helvetica", "normal");
  doc.setFontSize(8);
  doc.setTextColor(51, 65, 85);

  const bullets = extractBriefBullets(predict.plain_english_brief);

  for (const bullet of bullets) {
    const wrapped = doc.splitTextToSize(`* ${toAscii(bullet)}`, contentWidth);
    doc.text(wrapped, margin, y);
    y += wrapped.length * 3.6 + 1;
  }

  y += 2;

  // Section 3: Top 5 SHAP Feature Drivers
  doc.setTextColor(15, 23, 42);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(10);
  doc.text("Top 5 Model Feature Drivers (SHAP Attribution)", margin, y);
  y += 2;

  const shapRows = (predict.top_shap_drivers ?? []).slice(0, 5).map((driver) => [
    truncateText(driver.human_label, 42),
    toAscii(driver.feature),
    safeFixed(driver.shap_value, 4),
    safeFixed(driver.feature_value, 3),
  ]);

  autoTable(doc, {
    startY: y,
    margin: { left: margin, right: margin },
    theme: "striped",
    styles: {
      fontSize: 7.3,
      cellPadding: 1.5,
      textColor: [30, 41, 59],
    },
    headStyles: {
      fillColor: [51, 65, 85],
      textColor: [255, 255, 255],
      fontStyle: "bold",
    },
    head: [["Human Driver", "Feature", "SHAP Value", "Feature Value"]],
    body:
      shapRows.length > 0
        ? shapRows
        : [["Unavailable", "-", "N/A", "N/A"]],
  });

  y = (doc.lastAutoTable?.finalY ?? y + 32) + 5;

  // Section 4: Live News & Global Macro Spillover Summary
  doc.setTextColor(15, 23, 42);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(10);
  const newsStatus = newsRisk?.source_status ? toAscii(newsRisk.source_status) : "unavailable";
  doc.text(`Live News & Macro Spillover Summary (Feed: ${newsStatus})`, margin, y);
  y += 2;

  const combinedHeadlines: NewsHeadlineItem[] = [
    ...(newsRisk?.direct_headlines ?? []).slice(0, 3),
    ...(newsRisk?.indirect_headlines ?? []).slice(0, 3),
  ];

  const newsRows = combinedHeadlines.map((item) => [
    item.bucket === "direct" ? "Direct" : "Macro",
    truncateText(item.source || "RSS", 18),
    truncateText(item.title, 66),
    `${toAscii(item.sentiment).toUpperCase()} (${safeFixed(item.polarity_score, 2)})`,
  ]);

  autoTable(doc, {
    startY: y,
    margin: { left: margin, right: margin },
    theme: "grid",
    styles: {
      fontSize: 7.1,
      cellPadding: 1.4,
      textColor: [30, 41, 59],
      lineColor: [226, 232, 240],
    },
    headStyles: {
      fillColor: [15, 118, 110],
      textColor: [255, 255, 255],
      fontStyle: "bold",
    },
    columnStyles: {
      0: { cellWidth: 16 },
      1: { cellWidth: 26 },
      2: { cellWidth: 106 },
      3: { cellWidth: 34 },
    },
    head: [["Scope", "Source", "Headline", "Impact"]],
    body:
      newsRows.length > 0
        ? newsRows
        : [["Info", "RSS", "Live headlines unavailable; quant model metrics above remain valid.", "NEUTRAL"]],
  });

  // Footer note pinned at bottom of page 1
  doc.setDrawColor(203, 213, 225);
  doc.line(margin, pageHeight - 13, pageWidth - margin, pageHeight - 13);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(6.8);
  doc.setTextColor(100, 116, 139);
  doc.text(
    "Walk-Forward Verified (2019-2026 OOS, 10 bps cost) | Zero-PII Client Export | Educational risk research only - NOT financial advice.",
    margin,
    pageHeight - 8.5
  );

  const filename = `QuantRisk_Brief_${toFileSlug(predict.market || "MARKET")}_${toFileSlug(
    predict.as_of_date || "latest"
  )}.pdf`;
  doc.save(filename);
  return filename;
}
