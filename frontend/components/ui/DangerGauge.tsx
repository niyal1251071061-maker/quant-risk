"use client";

import React from "react";

interface DangerGaugeProps {
  score: number; // 0-100
  label: string;
}

/**
 * SVG semicircular danger gauge.
 * 0-34  → Emerald (Calm)
 * 35-64 → Amber   (Caution)
 * 65-100→ Rose    (High Danger)
 */
export default function DangerGauge({ score, label }: DangerGaugeProps) {
  const clampedScore = Math.max(0, Math.min(100, Number.isFinite(score) ? score : 0));

  const r = 74;
  const cx = 100;
  const cy = 94;
  const startAngle = Math.PI;
  const endAngle = 0;

  const trackStart = polarToXY(cx, cy, r, startAngle);
  const trackEnd = polarToXY(cx, cy, r, endAngle);

  const fillAngle = Math.PI - (clampedScore / 100) * Math.PI;
  const fillEnd = polarToXY(cx, cy, r, fillAngle);

  const color =
    clampedScore < 35 ? "#34d399" : clampedScore < 65 ? "#fbbf24" : "#fb7185";

  return (
    <div className="flex flex-col items-center select-none">
      <svg width="200" height="122" viewBox="0 0 200 122" role="img" aria-label={`Market danger score ${clampedScore} out of 100: ${label}`}>
        {/* Track */}
        <path
          d={`M ${trackStart.x} ${trackStart.y} A ${r} ${r} 0 0 1 ${trackEnd.x} ${trackEnd.y}`}
          fill="none"
          stroke="#1f2937"
          strokeWidth="14"
          strokeLinecap="round"
        />
        {/* Zone hint bands */}
        <path
          d={`M ${polarToXY(cx, cy, r, Math.PI).x} ${polarToXY(cx, cy, r, Math.PI).y} A ${r} ${r} 0 0 1 ${polarToXY(cx, cy, r, Math.PI * 0.65).x} ${polarToXY(cx, cy, r, Math.PI * 0.65).y}`}
          fill="none"
          stroke="#34d399"
          strokeWidth="4"
          strokeLinecap="round"
          opacity="0.25"
        />
        <path
          d={`M ${polarToXY(cx, cy, r, Math.PI * 0.65).x} ${polarToXY(cx, cy, r, Math.PI * 0.65).y} A ${r} ${r} 0 0 1 ${polarToXY(cx, cy, r, Math.PI * 0.35).x} ${polarToXY(cx, cy, r, Math.PI * 0.35).y}`}
          fill="none"
          stroke="#fbbf24"
          strokeWidth="4"
          strokeLinecap="round"
          opacity="0.25"
        />
        <path
          d={`M ${polarToXY(cx, cy, r, Math.PI * 0.35).x} ${polarToXY(cx, cy, r, Math.PI * 0.35).y} A ${r} ${r} 0 0 1 ${polarToXY(cx, cy, r, 0).x} ${polarToXY(cx, cy, r, 0).y}`}
          fill="none"
          stroke="#fb7185"
          strokeWidth="4"
          strokeLinecap="round"
          opacity="0.25"
        />
        {/* Active fill arc */}
        {clampedScore > 0 && (
          <path
            d={`M ${trackStart.x} ${trackStart.y} A ${r} ${r} 0 0 1 ${fillEnd.x} ${fillEnd.y}`}
            fill="none"
            stroke={color}
            strokeWidth="14"
            strokeLinecap="round"
          />
        )}
        {/* Indicator dot */}
        <circle cx={fillEnd.x} cy={fillEnd.y} r="6.5" fill={color} stroke="#0B0F19" strokeWidth="2" />

        {/* Score readout */}
        <text
          x={cx}
          y={cy - 10}
          textAnchor="middle"
          dominantBaseline="middle"
          fill={color}
          fontSize="30"
          fontWeight="800"
          fontFamily="system-ui, sans-serif"
        >
          {clampedScore}
        </text>
        <text
          x={cx}
          y={cy + 14}
          textAnchor="middle"
          fill="#94a3b8"
          fontSize="11"
          fontWeight="600"
          fontFamily="system-ui, sans-serif"
        >
          / 100
        </text>

        {/* Crisp 0 and 100 labels */}
        <text x="18" y={cy + 20} textAnchor="middle" fill="#94a3b8" fontSize="11" fontWeight="600">
          0
        </text>
        <text x="182" y={cy + 20} textAnchor="middle" fill="#94a3b8" fontSize="11" fontWeight="600">
          100
        </text>
      </svg>
      <span
        className="text-sm font-bold tracking-wide px-3 py-0.5 rounded-full border"
        style={{
          color,
          borderColor: `${color}55`,
          backgroundColor: `${color}15`,
        }}
      >
        {label}
      </span>
    </div>
  );
}

function polarToXY(
  cx: number,
  cy: number,
  r: number,
  angle: number
): { x: number; y: number } {
  return {
    x: cx + r * Math.cos(angle),
    y: cy - r * Math.sin(angle),
  };
}
