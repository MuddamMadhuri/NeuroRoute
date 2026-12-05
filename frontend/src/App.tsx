import React, { useCallback, useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  Activity01Icon,
  ChartHistogramIcon,
  CpuIcon,
  Delete02Icon,
  Home01Icon,
  ImageAdd01Icon,
  PlayIcon,
  RefreshIcon,
  Shield01Icon,
  SparklesIcon,
} from "@hugeicons/core-free-icons";
import { fetchHealth, fetchTelemetrySummary, runBenchmark, runInfer } from "./api";
import Aurora from "./Aurora";
import { BenchmarkCharts } from "./components/BenchmarkCharts";
import { ExecutionGraph } from "./components/ExecutionGraph";
import { HomePage } from "./components/HomePage";
import { TelemetryBar } from "./components/TelemetryBar";
import type {
  BenchmarkRunResponse,
  HealthResponse,
  InferResponse,
  TelemetrySummary,
} from "./types";

type ActiveTab = "home" | "infer" | "benchmark";

function preprocessLatexDelimiters(text: string): string {
  return text
    .replace(/(?<!\\)\$(\d)/g, (_match, digit: string) => `\\$${digit}`)
    .replace(/\\\[([\s\S]*?)\\\]/g, (_match, expr: string) => `\n$$\n${expr.trim()}\n$$\n`)
    .replace(/\\\(([\s\S]*?)\\\)/g, (_match, expr: string) => `$${expr.trim()}$`);
}

const SAMPLE_QUERIES = [
  {
    label: "Easy (Tier 1)",
    query: "What is the capital of France?",
  },
  {
    label: "RAG + Math (Tier 2)",
    query:
      "According to the NeuroRoute architecture docs, what is the default confidence threshold, and calculate 12500 * (1 + 0.065)**8?",
  },
  {
    label: "High-Stakes (Tier 3)",
    query:
      "Analyze the enterprise financial compliance policy and design a SOX audit pipeline with deterministic math verification and cross-model sign-off.",
  },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("home");

  // Header state
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [summary, setSummary] = useState<TelemetrySummary | null>(null);

  // Tab 1: Live Inference state
  const [query, setQuery] = useState<string>("");
  const [imageBase64, setImageBase64] = useState<string | null>(null);
  const [imageMimeType, setImageMimeType] = useState<string | null>(null);
  const [imageName, setImageName] = useState<string | null>(null);
  const [imageReading, setImageReading] = useState<boolean>(false);
  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(0.78);
  const [maxBudget, setMaxBudget] = useState<string>("");
  const [forceBaseline, setForceBaseline] = useState<boolean>(false);
  const [inferLoading, setInferLoading] = useState<boolean>(false);
  const [inferError, setInferError] = useState<string | null>(null);
  const [inferResult, setInferResult] = useState<InferResponse | null>(null);

  // Tab 2: Benchmark state
  const [benchLimit, setBenchLimit] = useState<10 | 50>(10);
  const [benchLoading, setBenchLoading] = useState<boolean>(false);
  const [benchError, setBenchError] = useState<string | null>(null);
  const [benchResult, setBenchResult] = useState<BenchmarkRunResponse | null>(null);

  const refreshHeaderStats = useCallback(async () => {
    try {
      const [h, s] = await Promise.all([fetchHealth(), fetchTelemetrySummary()]);
      setHealth(h);
      setSummary(s);
    } catch {
      // Backend might still be starting
    }
  }, []);

  useEffect(() => {
    void refreshHeaderStats();
  }, [refreshHeaderStats]);

  const handleImageUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setImageReading(true);
    setInferError(null);
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        const match = reader.result.match(/^data:([^;]+);base64,(.*)$/);
        if (match) {
          setImageMimeType(match[1] || file.type || "image/png");
          setImageBase64(match[2]);
        } else {
          const commaIdx = reader.result.indexOf(",");
          setImageMimeType(file.type || "image/png");
          setImageBase64(commaIdx >= 0 ? reader.result.slice(commaIdx + 1) : reader.result);
        }
        setImageName(file.name);
      }
      setImageReading(false);
    };
    reader.onerror = () => {
      setImageReading(false);
      setInferError("Failed to read the selected image file.");
    };
    reader.readAsDataURL(file);
    e.target.value = "";
  };

  const handleInferSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim() || imageReading) return;
    setInferLoading(true);
    setInferError(null);
    try {
      const parsedBudget = maxBudget.trim() ? Number(maxBudget) : null;
      const res = await runInfer({
        query: query.trim(),
        image_base64: imageBase64,
        image_mime_type: imageBase64 ? imageMimeType : null,
        max_budget_usd:
          parsedBudget !== null && !Number.isNaN(parsedBudget) ? parsedBudget : null,
        confidence_threshold: confidenceThreshold,
        force_baseline: forceBaseline,
      });
      setInferResult(res);
      void refreshHeaderStats();
    } catch (err) {
      setInferError(err instanceof Error ? err.message : "Inference request failed.");
    } finally {
      setInferLoading(false);
    }
  };

  const handleRunBenchmark = async (limit: 10 | 50) => {
    setBenchLimit(limit);
    setBenchLoading(true);
    setBenchError(null);
    try {
      const res = await runBenchmark(limit, confidenceThreshold);
      setBenchResult(res);
      void refreshHeaderStats();
    } catch (err) {
      setBenchError(err instanceof Error ? err.message : "Benchmark run failed.");
    } finally {
      setBenchLoading(false);
    }
  };

  return (
    <div className="relative min-h-screen bg-[#070b14] text-slate-100">
      {/* Global Aurora WebGL2 Background */}
      <div className="pointer-events-none fixed inset-0 z-0">
        <Aurora
          colorStops={["#06b6d4", "#3b82f6", "#8b5cf6"]}
          amplitude={1}
          blend={0.5}
          height={0.48}
          speed={0.85}
          glow={0.6}
          opacity={0.55}
          dpr={1.5}
        />
      </div>

      {/* Top Navigation & Cumulative Telemetry Header */}
      <header className="sticky top-0 z-50 border-b border-slate-800 bg-[#090d16]">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-cyan-500/30 bg-slate-900 shadow-lg shadow-cyan-500/15">
              <img src="/neuroroute-logo.svg" className="w-6 h-6" alt="NeuroRoute" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-white sm:text-lg">
                NeuroRoute
              </h1>
              <p className="text-xs text-slate-400">
                Self-Optimizing AI Inference Architecture
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            {summary && (
              <>
                <div className="rounded-lg border border-slate-800 bg-[#0b1120] px-2.5 py-1.5 font-mono transition-colors hover:border-cyan-500/50">
                  <span className="text-slate-400">Requests: </span>
                  <span className="font-semibold text-slate-100">{summary.total_requests}</span>
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#0b1120] px-2.5 py-1.5 font-mono transition-colors hover:border-cyan-500/50">
                  <span className="text-slate-400">Avg Latency: </span>
                  <span className="font-semibold text-cyan-300">
                    {summary.avg_latency_ms.toFixed(1)} ms
                  </span>
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#0b1120] px-2.5 py-1.5 font-mono transition-colors hover:border-cyan-500/50">
                  <span className="text-slate-400">Savings: </span>
                  <span className="font-semibold text-emerald-300">
                    {summary.cost_savings_pct.toFixed(1)}%
                  </span>
                </div>
              </>
            )}

            <button
              type="button"
              onClick={() => void refreshHeaderStats()}
              className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-800 bg-[#0b1120] px-2.5 py-1.5 text-xs text-slate-300 transition-colors hover:border-cyan-500/50"
              title="Refresh backend health & telemetry"
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  health?.status === "ok"
                    ? "bg-emerald-400"
                    : health
                    ? "bg-amber-400"
                    : "bg-rose-500"
                }`}
              />
              <span>
                {health
                  ? health.status === "ok"
                    ? "System Ready"
                    : "Keys Missing / Degraded"
                  : "Backend Offline"}
              </span>
              <HugeiconsIcon icon={RefreshIcon} size={12} className="text-slate-400" />
            </button>
          </div>
        </div>

        {/* Tabs */}
        <div className="mx-auto flex max-w-7xl items-center gap-2.5 px-4 pb-2.5 sm:px-6">
          <button
            type="button"
            onClick={() => setActiveTab("home")}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3.5 py-1.5 text-xs font-semibold transition-colors ${
              activeTab === "home"
                ? "border-teal-400/50 bg-teal-500/15 text-teal-300"
                : "border-slate-800 bg-[#0b1120] text-slate-400 hover:border-cyan-500/50 hover:text-slate-200"
            }`}
          >
            <HugeiconsIcon icon={Home01Icon} size={14} />
            Overview
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("infer")}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3.5 py-1.5 text-xs font-semibold transition-colors ${
              activeTab === "infer"
                ? "border-cyan-400/50 bg-cyan-500/15 text-cyan-300"
                : "border-slate-800 bg-[#0b1120] text-slate-400 hover:border-cyan-500/50 hover:text-slate-200"
            }`}
          >
            <HugeiconsIcon icon={Activity01Icon} size={14} />
            Live Inference
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("benchmark")}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3.5 py-1.5 text-xs font-semibold transition-colors ${
              activeTab === "benchmark"
                ? "border-violet-400/50 bg-violet-500/15 text-violet-300"
                : "border-slate-800 bg-[#0b1120] text-slate-400 hover:border-cyan-500/50 hover:text-slate-200"
            }`}
          >
            <HugeiconsIcon icon={ChartHistogramIcon} size={14} />
            Benchmark Mode
          </button>
        </div>
      </header>

      <main className="relative z-10 mx-auto max-w-7xl px-4 pt-8 pb-8 sm:px-6">
        {activeTab === "home" ? (
          <HomePage
            onNavigateInference={() => setActiveTab("infer")}
            onNavigateBenchmark={() => setActiveTab("benchmark")}
          />
        ) : activeTab === "infer" ? (
          <div className="space-y-6">
            {/* Query & Controls Form */}
            <form
              onSubmit={handleInferSubmit}
              className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 space-y-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <label className="text-sm font-semibold text-slate-200 flex items-center gap-2">
                  <HugeiconsIcon icon={SparklesIcon} size={16} className="text-cyan-400" />
                  Adaptive Inference Query
                </label>
                <div className="flex flex-wrap gap-1.5">
                  {SAMPLE_QUERIES.map((s) => (
                    <button
                      key={s.label}
                      type="button"
                      onClick={() => setQuery(s.query)}
                      className="rounded-md border border-slate-700 bg-slate-800/80 px-2.5 py-1 text-[11px] text-slate-300 hover:border-cyan-500/50 hover:text-cyan-200"
                    >
                      {s.label}
                    </button>
                  ))}
                </div>
              </div>

              <textarea
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                rows={3}
                placeholder="Ask anything — simple facts, RAG policy questions, math equations, or high-stakes architecture..."
                className="w-full rounded-xl border border-slate-700/80 bg-slate-950/80 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
              />

              <div className="grid grid-cols-1 gap-4 md:grid-cols-4 items-center">
                {/* Confidence Threshold Slider */}
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-slate-400">Confidence Threshold</span>
                    <span className="font-mono font-semibold text-cyan-300">
                      {confidenceThreshold.toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.5}
                    max={0.95}
                    step={0.01}
                    value={confidenceThreshold}
                    onChange={(e) => setConfidenceThreshold(Number(e.target.value))}
                    className="w-full accent-cyan-400"
                  />
                </div>

                {/* Max Budget */}
                <div>
                  <label className="block text-xs text-slate-400 mb-1">
                    Max Budget (USD, optional)
                  </label>
                  <input
                    type="number"
                    step="0.001"
                    min="0"
                    placeholder="e.g. 0.05"
                    value={maxBudget}
                    onChange={(e) => setMaxBudget(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950/80 px-2.5 py-1.5 text-xs font-mono text-slate-100 focus:border-cyan-500 focus:outline-none"
                  />
                </div>

                {/* Optional Image Upload */}
                <div className="flex items-center gap-2">
                  <label className="flex cursor-pointer items-center gap-2 rounded-lg border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs text-slate-200 hover:border-cyan-500/50">
                    <HugeiconsIcon icon={ImageAdd01Icon} size={16} className="text-cyan-400" />
                    <span className="truncate max-w-[130px]">
                      {imageReading ? "Reading..." : imageName ? imageName : "Attach Image"}
                    </span>
                    <input
                      type="file"
                      accept="image/*"
                      onChange={handleImageUpload}
                      className="hidden"
                    />
                  </label>
                  {imageBase64 && (
                    <>
                      <img
                        src={`data:${imageMimeType ?? "image/png"};base64,${imageBase64}`}
                        alt={imageName ?? "Attached preview"}
                        className="h-7 w-7 rounded border border-cyan-500/40 object-cover"
                      />
                      <button
                        type="button"
                        onClick={() => {
                          setImageBase64(null);
                          setImageMimeType(null);
                          setImageName(null);
                        }}
                        className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-1.5 text-rose-300 hover:bg-rose-500/20"
                        title="Remove image"
                      >
                        <HugeiconsIcon icon={Delete02Icon} size={14} />
                      </button>
                    </>
                  )}
                </div>

                {/* Force Baseline + Submit */}
                <div className="flex items-center justify-between gap-3 md:justify-end">
                  <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-300">
                    <input
                      type="checkbox"
                      checked={forceBaseline}
                      onChange={(e) => setForceBaseline(e.target.checked)}
                      className="h-4 w-4 rounded border-slate-600 bg-slate-900 accent-violet-500"
                    />
                    <span>Force Baseline</span>
                  </label>

                  <button
                    type="submit"
                    disabled={inferLoading || imageReading || !query.trim()}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 px-4 py-2 text-xs font-semibold text-white shadow-[0_0_20px_rgba(6,182,212,0.4)] transition-all hover:from-cyan-400 hover:to-blue-500 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    <HugeiconsIcon icon={PlayIcon} size={14} />
                    {inferLoading ? "Routing..." : "Execute"}
                  </button>
                </div>
              </div>
            </form>

            {inferError && (
              <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
                <span className="font-semibold">Execution Error: </span>
                {inferError}
              </div>
            )}

            {/* Dynamic React Flow DAG */}
            <ExecutionGraph graph={inferResult?.execution_graph ?? null} isLoading={inferLoading} />

            {/* Telemetry Bar + Generated Answer */}
            {inferResult && (
              <div className="space-y-4">
                <TelemetryBar
                  decision={inferResult.routing_decision}
                  metrics={inferResult.metrics}
                  threshold={confidenceThreshold}
                />

                <div className="rounded-2xl border border-slate-800 bg-[#0b1120] p-5">
                  <div className="mb-2 flex items-center justify-between">
                    <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                      <HugeiconsIcon icon={Shield01Icon} size={16} className="text-emerald-400" />
                      <span>Model Output</span>
                    </div>
                    <span className="font-mono text-[11px] text-slate-500">
                      req: {inferResult.request_id}
                    </span>
                  </div>
                  <div className="text-sm leading-relaxed text-slate-100 space-y-2.5">
                    <ReactMarkdown
                      remarkPlugins={[remarkGfm, remarkMath]}
                      rehypePlugins={[rehypeKatex]}
                      components={{
                        h1: ({ children }) => (
                          <h1 className="text-lg font-bold text-white mt-3 mb-1">{children}</h1>
                        ),
                        h2: ({ children }) => (
                          <h2 className="text-base font-semibold text-cyan-200 mt-3 mb-1">
                            {children}
                          </h2>
                        ),
                        h3: ({ children }) => (
                          <h3 className="text-sm font-semibold text-slate-100 mt-2 mb-1">
                            {children}
                          </h3>
                        ),
                        p: ({ children }) => <p className="leading-relaxed text-slate-200">{children}</p>,
                        strong: ({ children }) => (
                          <strong className="font-semibold text-white">{children}</strong>
                        ),
                        ul: ({ children }) => (
                          <ul className="list-disc pl-5 space-y-1 text-slate-200">{children}</ul>
                        ),
                        ol: ({ children }) => (
                          <ol className="list-decimal pl-5 space-y-1 text-slate-200">{children}</ol>
                        ),
                        li: ({ children }) => <li className="leading-relaxed">{children}</li>,
                        blockquote: ({ children }) => (
                          <blockquote className="border-l-2 border-cyan-500/60 pl-3 italic text-slate-300">
                            {children}
                          </blockquote>
                        ),
                        code: ({ className, children, ...props }) => {
                          const isBlock = Boolean(className);
                          return isBlock ? (
                            <code
                              className="block overflow-x-auto rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-xs text-cyan-200"
                              {...props}
                            >
                              {children}
                            </code>
                          ) : (
                            <code
                              className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-xs text-cyan-300"
                              {...props}
                            >
                              {children}
                            </code>
                          );
                        },
                        table: ({ children }) => (
                          <div className="overflow-x-auto">
                            <table className="w-full border-collapse border border-slate-800 text-xs">
                              {children}
                            </table>
                          </div>
                        ),
                        th: ({ children }) => (
                          <th className="border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-left font-semibold text-slate-200">
                            {children}
                          </th>
                        ),
                        td: ({ children }) => (
                          <td className="border border-slate-800 px-2.5 py-1.5 text-slate-300">
                            {children}
                          </td>
                        ),
                      }}
                    >
                      {preprocessLatexDelimiters(inferResult.answer)}
                    </ReactMarkdown>
                  </div>
                </div>
              </div>
            )}
          </div>
        ) : (
          /* Tab 2: Benchmark Mode */
          <div className="space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
              <div>
                <h2 className="text-base font-semibold text-white flex items-center gap-2">
                  <HugeiconsIcon icon={CpuIcon} size={16} className="text-violet-400" />
                  NeuroRoute vs. Fixed Tier-3 Baseline Benchmark
                </h2>
                <p className="mt-1 text-xs text-slate-400">
                  Evaluates mixed queries from <code className="text-cyan-300">benchmark_50.json</code>{" "}
                  measuring real wall-clock latency, token cost savings, and escalation rate.
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-3">
                <button
                  type="button"
                  disabled={benchLoading}
                  onClick={() => void handleRunBenchmark(10)}
                  className="rounded-xl border border-cyan-500/40 bg-[#0b1828] px-4 py-2 text-xs font-semibold text-cyan-200 transition-colors hover:border-cyan-400 hover:bg-cyan-950/50 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {benchLoading && benchLimit === 10 ? "Running 10..." : "Quick Run (10 Queries)"}
                </button>
                <button
                  type="button"
                  disabled={benchLoading}
                  onClick={() => void handleRunBenchmark(50)}
                  className="rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 px-4 py-2 text-xs font-semibold text-white shadow-[0_0_20px_rgba(6,182,212,0.35)] transition-all hover:from-cyan-400 hover:to-blue-500 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {benchLoading && benchLimit === 50 ? "Running 50..." : "Full Run (50 Queries)"}
                </button>
              </div>
            </div>

            {benchError && (
              <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
                <span className="font-semibold">Benchmark Error: </span>
                {benchError}
              </div>
            )}

            {benchResult ? (
              <BenchmarkCharts result={benchResult} />
            ) : (
              <div className="flex h-64 items-center justify-center rounded-2xl border border-dashed border-slate-800 bg-slate-900/30 text-sm text-slate-500">
                {benchLoading
                  ? `Running ${benchLimit}-query NeuroRoute vs. Baseline benchmark...`
                  : "Click Quick Run (10 Queries) or Full Run (50 Queries) to generate benchmark charts."}
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
