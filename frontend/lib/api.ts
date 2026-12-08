// API client — all calls go to NEXT_PUBLIC_API_URL (default: http://127.0.0.1:8000)

import type {
  BenchmarksResponse,
  HealthResponse,
  LamValue,
  MarketsResponse,
  ModelFeedbackResponse,
  NewsRiskResponse,
  PortfolioCorrelationResponse,
  PortfolioMixRequest,
  PortfolioMixResponse,
  PredictResponse,
  RiskBaselinesResponse,
  ScenariosResponse,
  SimPreset,
  SimulateResponse,
} from "./types";

const BASE = (process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");

let hasConnectedOnce = false;
let activeInitialRequests = 0;
let isWaking = false;
let lastClientRttMs: number | null = null;
let coldStartTimer: ReturnType<typeof setTimeout> | null = null;
const wakeListeners = new Set<(waking: boolean) => void>();

export function getLastClientRttMs(): number | null {
  return lastClientRttMs;
}

function setWakingState(next: boolean): void {
  if (isWaking === next) return;
  isWaking = next;
  for (const listener of wakeListeners) {
    listener(next);
  }
}

function beginInitialTrack(): void {
  if (hasConnectedOnce) return;
  activeInitialRequests += 1;
  if (coldStartTimer === null) {
    coldStartTimer = setTimeout(() => {
      if (!hasConnectedOnce && activeInitialRequests > 0) {
        setWakingState(true);
      }
    }, 3_000);
  }
}

function endInitialTrack(succeeded: boolean): void {
  if (succeeded) {
    hasConnectedOnce = true;
  }
  activeInitialRequests = Math.max(0, activeInitialRequests - 1);
  if (succeeded || activeInitialRequests === 0) {
    if (coldStartTimer !== null) {
      clearTimeout(coldStartTimer);
      coldStartTimer = null;
    }
    setWakingState(false);
  }
}

export function onColdStartChange(listener: (waking: boolean) => void): () => void {
  wakeListeners.add(listener);
  listener(isWaking);
  return () => {
    wakeListeners.delete(listener);
  };
}

function isTransientStatus(status: number): boolean {
  return status === 502 || status === 503 || status === 504;
}

function isRetryableError(err: unknown): boolean {
  if (!(err instanceof Error)) return false;
  return err.name === "AbortError" || err instanceof TypeError;
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function request<T>(
  path: string,
  init: RequestInit,
  baseTimeoutMs = 10_000
): Promise<T> {
  const maxAttempts = hasConnectedOnce ? 2 : 3;
  const attemptTimeoutMs = hasConnectedOnce ? baseTimeoutMs : Math.max(baseTimeoutMs, 20_000);
  beginInitialTrack();
  let succeeded = false;

  try {
    let lastError: Error = new Error(`API ${path} failed`);
    for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), attemptTimeoutMs);
      const tStart = performance.now();
      try {
        const res = await fetch(`${BASE}${path}`, {
          ...init,
          signal: controller.signal,
        });
        if (!res.ok) {
          const text = await res.text();
          const err = new Error(`API ${path} → ${res.status}: ${text}`);
          if (isTransientStatus(res.status) && attempt < maxAttempts) {
            lastError = err;
            if (!hasConnectedOnce) setWakingState(true);
            await delay(1_500 * attempt);
            continue;
          }
          throw err;
        }
        lastClientRttMs = Math.max(0.1, performance.now() - tStart);
        succeeded = true;
        return (await res.json()) as T;
      } catch (err) {
        if (err instanceof Error && err.name === "AbortError") {
          lastError = new Error(`API ${path} timed out after ${attemptTimeoutMs / 1000}s`);
        } else if (err instanceof Error) {
          lastError = err;
        } else {
          lastError = new Error(String(err));
        }

        if (isRetryableError(err) && attempt < maxAttempts) {
          if (!hasConnectedOnce) setWakingState(true);
          await delay(1_500 * attempt);
          continue;
        }
        throw lastError;
      } finally {
        clearTimeout(timer);
      }
    }
    throw lastError;
  } finally {
    endInitialTrack(succeeded);
  }
}

async function get<T>(path: string, timeoutMs = 10_000): Promise<T> {
  return request<T>(path, { next: { revalidate: 0 } }, timeoutMs);
}

async function post<T>(path: string, body: unknown, timeoutMs = 10_000): Promise<T> {
  return request<T>(
    path,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
    timeoutMs
  );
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

export async function fetchPortfolioMix(
  req: PortfolioMixRequest
): Promise<PortfolioMixResponse> {
  return post<PortfolioMixResponse>("/portfolio/mix", req);
}

export async function fetchPortfolioCorrelation(): Promise<PortfolioCorrelationResponse> {
  return get<PortfolioCorrelationResponse>("/portfolio/correlation");
}
