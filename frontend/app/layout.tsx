import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "QuantRisk — Walk-Forward Market Risk Analytics",
  description:
    "Educational walk-forward quantitative risk analytics across NIFTY 50, Bank Nifty, S&P 500, NASDAQ-100, and Gold ETF. Research only — not financial advice.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark">
      <body className="font-sans bg-[#0B0F19] text-slate-100 antialiased min-h-screen">
        {children}
      </body>
    </html>
  );
}
