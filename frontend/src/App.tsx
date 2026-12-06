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
  Home01Icon,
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
import StarBorder from "./StarBorder";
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

  const handleInferSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    setInferLoading(true);
    setInferError(null);
    try {
      const parsedBudget = maxBudget.trim() ? Number(maxBudget) : null;
      const res = await runInfer({
        query: query.trim(),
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
          <StarBorder
            onClick={() => setActiveTab("home")}
            color="#2dd4bf"
            trailColor="#22d3ee"
            backgroundColor={activeTab === "home" ? "rgba(20, 184, 166, 0.16)" : "#0b1120"}
            borderColor={
              activeTab === "home" ? "rgba(45, 212, 191, 0.45)" : "rgba(30, 41, 59, 0.9)"
            }
            textColor={activeTab === "home" ? "#5eead4" : "#94a3b8"}
            duration={4}
            direction="clockwise"
            stars={1}
            trailLength={0.3}
            thickness={1}
            radius={9}
            glow={0.6}
            hover="lap"
            sparkle={false}
            clickPulse
            theme="dark"
            className="text-xs font-semibold"
            style={{ padding: "0.4rem 0.85rem" }}
          >
            <HugeiconsIcon icon={Home01Icon} size={14} />
            Overview
          </StarBorder>
          <StarBorder
            onClick={() => setActiveTab("infer")}
            color="#22d3ee"
            trailColor="#38bdf8"
            backgroundColor={activeTab === "infer" ? "rgba(6, 182, 212, 0.16)" : "#0b1120"}
            borderColor={
              activeTab === "infer" ? "rgba(34, 211, 238, 0.45)" : "rgba(30, 41, 59, 0.9)"
            }
            textColor={activeTab === "infer" ? "#67e8f9" : "#94a3b8"}
            duration={4}
            direction="clockwise"
            stars={1}
            trailLength={0.3}
            thickness={1}
            radius={9}
            glow={0.6}
            hover="lap"
            sparkle={false}
            clickPulse
            theme="dark"
            className="text-xs font-semibold"
            style={{ padding: "0.4rem 0.85rem" }}
          >
            <HugeiconsIcon icon={Activity01Icon} size={14} />
            Live Inference
          </StarBorder>
          <StarBorder
            onClick={() => setActiveTab("benchmark")}
            color="#a78bfa"
            trailColor="#818cf8"
            backgroundColor={activeTab === "benchmark" ? "rgba(139, 92, 246, 0.16)" : "#0b1120"}
            borderColor={
              activeTab === "benchmark" ? "rgba(167, 139, 250, 0.45)" : "rgba(30, 41, 59, 0.9)"
            }
            textColor={activeTab === "benchmark" ? "#c4b5fd" : "#94a3b8"}
            duration={4}
            direction="clockwise"
            stars={1}
            trailLength={0.3}
            thickness={1}
            radius={9}
            glow={0.6}
            hover="lap"
            sparkle={false}
            clickPulse
            theme="dark"
            className="text-xs font-semibold"
            style={{ padding: "0.4rem 0.85rem" }}
          >
            <HugeiconsIcon icon={ChartHistogramIcon} size={14} />
            Benchmark Mode
          </StarBorder>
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

              <div className="grid grid-cols-1 gap-4 md:grid-cols-3 items-center">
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

                  <StarBorder
                    type="submit"
                    disabled={inferLoading || !query.trim()}
                    color="#22d3ee"
                    trailColor="#60a5fa"
                    backgroundColor="#0c1b2e"
                    borderColor="rgba(34, 211, 238, 0.35)"
                    duration={4}
                    direction="clockwise"
                    stars={1}
                    trailLength={0.3}
                    thickness={1}
                    radius={12}
                    glow={0.6}
                    hover="lap"
                    sparkle={false}
                    clickPulse
                    theme="dark"
                    className="text-xs font-semibold"
                    style={{ padding: "0.55rem 1.15rem" }}
                  >
                    <HugeiconsIcon icon={PlayIcon} size={14} />
                    {inferLoading ? "Routing..." : "Execute"}
                  </StarBorder>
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
                <StarBorder
                  disabled={benchLoading}
                  onClick={() => void handleRunBenchmark(10)}
                  color="#22d3ee"
                  trailColor="#38bdf8"
                  backgroundColor="#0b1828"
                  borderColor="rgba(34, 211, 238, 0.35)"
                  textColor="#a5f3fc"
                  duration={4}
                  direction="clockwise"
                  stars={1}
                  trailLength={0.3}
                  thickness={1}
                  radius={12}
                  glow={0.6}
                  hover="lap"
                  sparkle={false}
                  clickPulse
                  theme="dark"
                  className="text-xs font-semibold"
                  style={{ padding: "0.55rem 1rem" }}
                >
                  {benchLoading && benchLimit === 10 ? "Running 10..." : "Quick Run (10 Queries)"}
                </StarBorder>
                <StarBorder
                  disabled={benchLoading}
                  onClick={() => void handleRunBenchmark(50)}
                  color="#a78bfa"
                  trailColor="#818cf8"
                  backgroundColor="#1c1538"
                  borderColor="rgba(167, 139, 250, 0.4)"
                  textColor="#ffffff"
                  duration={4}
                  direction="clockwise"
                  stars={1}
                  trailLength={0.3}
                  thickness={1}
                  radius={12}
                  glow={0.6}
                  hover="lap"
                  sparkle={false}
                  clickPulse
                  theme="dark"
                  className="text-xs font-semibold"
                  style={{ padding: "0.55rem 1rem" }}
                >
                  {benchLoading && benchLimit === 50 ? "Running 50..." : "Full Run (50 Queries)"}
                </StarBorder>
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
