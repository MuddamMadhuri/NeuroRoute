import React from "react";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  ArrowRight01Icon,
  ChartHistogramIcon,
  CpuIcon,
  FlashIcon,
  Shield01Icon,
} from "@hugeicons/core-free-icons";
import GradientText from "../GradientText";
import StarBorder from "../StarBorder";

interface HomePageProps {
  onNavigateInference: () => void;
  onNavigateBenchmark: () => void;
}

export const HomePage: React.FC<HomePageProps> = ({
  onNavigateInference,
  onNavigateBenchmark,
}) => {
  return (
    <div className="rounded-3xl border border-slate-800/80 bg-[#090d16]/75 overflow-hidden shadow-2xl">
      {/* Hero Section over Global Aurora Background */}
      <section className="relative w-full min-h-[520px] flex items-center justify-center overflow-hidden">
        {/* Layer 1: Pure-CSS Subtle Tech Grid (lets Aurora shine through) */}
        <div
          className="pointer-events-none absolute inset-0 z-0"
          style={{
            backgroundImage:
              "linear-gradient(to right, rgba(30, 41, 59, 0.3) 1px, transparent 1px), linear-gradient(to bottom, rgba(30, 41, 59, 0.3) 1px, transparent 1px)",
            backgroundSize: "40px 40px",
          }}
        />

        {/* Layer 2: Soft Edge Vignette */}
        <div className="absolute inset-0 z-10 pointer-events-none bg-gradient-to-b from-transparent via-transparent to-[#090d16]" />

        {/* Layer 3: Hero Text & Clickable CTAs */}
        <div className="relative z-20 px-6 py-10 text-center sm:px-10">
          <img
            src="/neuroroute-logo.svg"
            className="mx-auto mb-4 w-24 h-24 drop-shadow-[0_0_24px_rgba(6,182,212,0.75)] transition-transform duration-300 hover:scale-105"
            alt="NeuroRoute"
          />

          <div className="mx-auto inline-flex items-center gap-2 rounded-full border border-cyan-500/30 bg-[#0b1120]/90 px-3.5 py-1 text-xs font-medium text-cyan-300">
            <HugeiconsIcon icon={FlashIcon} size={14} />
            <span>Self-Optimizing AI Inference Architecture (SNH-AI-02)</span>
          </div>

          <h2 className="mx-auto mt-4 max-w-3xl text-3xl font-extrabold tracking-tight text-white drop-shadow-md sm:text-5xl">
            Dynamic DAG Routing for{" "}
            <GradientText
              colors={["#22d3ee", "#2dd4bf", "#60a5fa", "#a78bfa", "#22d3ee"]}
              animationSpeed={8}
              variant="flow"
              glow={0.4}
            >
              Fast, Low-Cost, Verified AI
            </GradientText>
          </h2>

          <p className="mx-auto mt-4 max-w-2xl text-sm leading-relaxed text-slate-300 sm:text-base drop-shadow">
            Route every prompt to the optimal model, tool, or RAG pipeline in under 35ms—escalating
            only when confidence drops.
          </p>

          <div className="mt-7 flex flex-wrap items-center justify-center gap-4">
            <StarBorder
              onClick={onNavigateInference}
              color="#22d3ee"
              trailColor="#38bdf8"
              backgroundColor="#0c1b2e"
              borderColor="rgba(34, 211, 238, 0.25)"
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
              className="pointer-events-auto text-sm font-semibold"
              style={{ padding: "0.7rem 1.35rem" }}
            >
              <span>Launch Live Inference</span>
              <HugeiconsIcon icon={ArrowRight01Icon} size={16} />
            </StarBorder>
            <StarBorder
              onClick={onNavigateBenchmark}
              color="#a78bfa"
              trailColor="#818cf8"
              backgroundColor="#0b1120"
              borderColor="rgba(148, 163, 184, 0.25)"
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
              className="pointer-events-auto text-sm font-semibold"
              style={{ padding: "0.7rem 1.35rem" }}
            >
              <HugeiconsIcon icon={ChartHistogramIcon} size={16} className="text-violet-400" />
              <span>View Benchmark Suite</span>
            </StarBorder>
          </div>
        </div>
      </section>

      {/* Core Capabilities & 3-Tier Architecture Strip */}
      <section className="border-t border-slate-800/70 bg-[#090d16] px-6 py-6 sm:px-10 space-y-6">
        <div className="mx-auto grid max-w-4xl grid-cols-1 gap-3 text-left sm:grid-cols-3">
          <div className="rounded-xl border border-slate-800 bg-[#0b1120] p-4 transition-colors hover:border-cyan-500/50">
            <div className="flex items-center gap-2 text-xs font-semibold text-cyan-300">
              <HugeiconsIcon icon={FlashIcon} size={16} />
              <span>Local MiniLM Routing</span>
            </div>
            <p className="mt-1 text-xs text-slate-400">
              Zero LLM overhead during routing using TorchScript-optimized embeddings.
            </p>
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#0b1120] p-4 transition-colors hover:border-cyan-500/50">
            <div className="flex items-center gap-2 text-xs font-semibold text-emerald-300">
              <HugeiconsIcon icon={CpuIcon} size={16} />
              <span>FAISS RAG + SymPy</span>
            </div>
            <p className="mt-1 text-xs text-slate-400">
              Selective tool nodes inject grounded policy docs and exact math verification.
            </p>
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#0b1120] p-4 transition-colors hover:border-cyan-500/50">
            <div className="flex items-center gap-2 text-xs font-semibold text-amber-300">
              <HugeiconsIcon icon={Shield01Icon} size={16} />
              <span>Auto-Escalation Loop</span>
            </div>
            <p className="mt-1 text-xs text-slate-400">
              Objective groundedness, math, refusal, and cross-model verification checks.
            </p>
          </div>
        </div>

        {/* 3-Tier Adaptive Runtime Cards */}
        <div className="mx-auto max-w-4xl">
          <div className="mb-2.5 text-center text-[11px] font-semibold uppercase tracking-wider text-slate-500">
            3-Tier Runtime Architecture
          </div>
          <div className="grid grid-cols-1 gap-3 text-left sm:grid-cols-3">
            <div className="rounded-xl border border-slate-800 bg-slate-900/95 p-4 transition-colors hover:border-cyan-500/50">
              <div className="text-[11px] font-mono uppercase text-emerald-400">Tier 1 · Fast Path</div>
              <div className="mt-1 text-sm font-semibold text-white">Low-Latency Open-Weight</div>
              <p className="mt-1 text-xs text-slate-400">
                Sub-second responses for straightforward queries at minimal token cost.
              </p>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/95 p-4 transition-colors hover:border-cyan-500/50">
              <div className="text-[11px] font-mono uppercase text-cyan-400">Tier 2 · Tool &amp; RAG</div>
              <div className="mt-1 text-sm font-semibold text-white">Grounded Reasoning</div>
              <p className="mt-1 text-xs text-slate-400">
                Pairs Flash inference with FAISS document retrieval and exact SymPy math.
              </p>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/95 p-4 transition-colors hover:border-cyan-500/50">
              <div className="text-[11px] font-mono uppercase text-violet-400">Tier 3 · Deep Verify</div>
              <div className="mt-1 text-sm font-semibold text-white">Frontier + Cross-Check</div>
              <p className="mt-1 text-xs text-slate-400">
                High-stakes reasoning backed by an independent cross-model verification pass.
              </p>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
};

export default HomePage;
