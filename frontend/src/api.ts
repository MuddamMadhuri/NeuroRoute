import type {
  BenchmarkRunResponse,
  HealthResponse,
  InferRequestPayload,
  InferResponse,
  TelemetrySummary,
} from "./types";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });

  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      if (errBody?.detail) {
        detail = typeof errBody.detail === "string" ? errBody.detail : JSON.stringify(errBody.detail);
      }
    } catch {
      // ignore json parse failure
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/v1/health");
}

export function fetchTelemetrySummary(): Promise<TelemetrySummary> {
  return requestJson<TelemetrySummary>("/v1/telemetry/summary");
}

export function runInfer(payload: InferRequestPayload): Promise<InferResponse> {
  return requestJson<InferResponse>("/v1/infer", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runBenchmark(
  limit: number,
  confidenceThreshold: number
): Promise<BenchmarkRunResponse> {
  return requestJson<BenchmarkRunResponse>(`/v1/benchmark/run?limit=${limit}`, {
    method: "POST",
    body: JSON.stringify({ limit, confidence_threshold: confidenceThreshold }),
  });
}
