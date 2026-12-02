// API client — all calls go to NEXT_PUBLIC_API_URL (default: http://127.0.0.1:8000)

import type {
  BenchmarksResponse,
  HealthResponse,
  LamValue,
  MarketsResponse,
  ModelFeedbackResponse,
  NewsRiskResponse,
  PredictResponse,
  RiskBaselinesResponse,
  ScenariosResponse,
  SimPreset,
  SimulateResponse,
} from "./types";

const BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

async function get<T>(path: string, timeoutMs = 10_000): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${BASE}${path}`, {
      next: { revalidate: 0 }, // always fresh — data is real-time
      signal: controller.signal,
    });
    if (!res.ok) {
      const text = await res.text();
      throw new Error(`API ${path} → ${res.status}: ${text}`);
    }
    return (await res.json()) as T;
  } catch (err) {
    if (err instanceof Error && err.name === "AbortError") {
      throw new Error(`API ${path} timed out after ${timeoutMs / 1000}s`);
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

export async function fetchMarkets(): Promise<MarketsResponse> {
  return get<MarketsResponse>("/markets");
}

export async function fetchPredict(
  ticker: string,
  lam: LamValue
): Promise<PredictResponse> {
  return get<PredictResponse>(
    `/predict?ticker=${encodeURIComponent(ticker)}&lam=${lam}`
  );
}

export async function fetchSimulate(
  ticker: string,
  lam: LamValue,
  capital: number,
  preset: SimPreset
): Promise<SimulateResponse> {
  return get<SimulateResponse>(
    `/simulate?ticker=${encodeURIComponent(ticker)}&lam=${lam}&capital=${capital}&preset=${preset}`
  );
}

export async function fetchBenchmarks(
  ticker: string,
  lam: LamValue = 0.5
): Promise<BenchmarksResponse> {
  return get<BenchmarksResponse>(
    `/metrics/benchmarks?ticker=${encodeURIComponent(ticker)}&lam=${lam}`
  );
}

export async function fetchScenarios(
  ticker: string,
  lam: LamValue,
  capital: number
): Promise<ScenariosResponse> {
  return get<ScenariosResponse>(
    `/scenarios?ticker=${encodeURIComponent(ticker)}&lam=${lam}&capital=${capital}`
  );
}

export async function fetchHealth(): Promise<HealthResponse> {
  return get<HealthResponse>("/health");
}

export async function fetchRiskBaselines(
  ticker: string
): Promise<RiskBaselinesResponse> {
  return get<RiskBaselinesResponse>(
    `/metrics/risk-baselines?ticker=${encodeURIComponent(ticker)}`
  );
}

export async function fetchModelFeedback(
  ticker: string,
  lam: LamValue = 0.5
): Promise<ModelFeedbackResponse> {
  return get<ModelFeedbackResponse>(
    `/model-feedback?ticker=${encodeURIComponent(ticker)}&lam=${lam}`
  );
}

export async function fetchNewsRisk(
  ticker: string
): Promise<NewsRiskResponse> {
  return get<NewsRiskResponse>(
    `/news-risk?ticker=${encodeURIComponent(ticker)}`
  );
}
