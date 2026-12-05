import React from "react";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  Alert02Icon,
  CheckmarkCircle02Icon,
  Clock01Icon,
  Coins01Icon,
  CpuIcon,
  FlashIcon,
} from "@hugeicons/core-free-icons";
import type { InferMetrics, RoutingDecision, TierName } from "../types";

interface TelemetryBarProps {
  decision: RoutingDecision;
  metrics: InferMetrics;
  threshold: number;
}

const TIER_BADGE: Record<TierName, { label: string; classes: string }> = {
  tier_1_fast: {
    label: "Tier 1 · Fast Path",
    classes: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
  },
  tier_2_tool: {
    label: "Tier 2 · Tool & RAG",
    classes: "bg-cyan-500/15 text-cyan-300 border-cyan-500/40",
  },
  tier_3_deep: {
    label: "Tier 3 · Deep + Verifier",
    classes: "bg-violet-500/15 text-violet-300 border-violet-500/40",
  },
};

export const TelemetryBar: React.FC<TelemetryBarProps> = ({ decision, metrics, threshold }) => {
  const initialBadge = TIER_BADGE[decision.initial_tier];
  const finalBadge = TIER_BADGE[decision.final_tier];
  const routerFast = metrics.router_latency_ms < 30;
  const confPct = (metrics.confidence_score * 100).toFixed(1);
  const confOk = metrics.confidence_score >= threshold;
  const savingsPct =
    metrics.baseline_estimated_cost_usd > 0
      ? ((metrics.cost_savings_usd / metrics.baseline_estimated_cost_usd) * 100).toFixed(1)
      : "0.0";

  return (
    <div className="space-y-3 rounded-2xl border border-slate-800 bg-[#0b1120] p-4">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/95 p-3 transition-colors hover:border-cyan-500/50">
          <div className="flex items-center gap-1.5 text-xs text-slate-400">
            <HugeiconsIcon icon={Clock01Icon} size={14} className="text-cyan-400" />
            <span>Total Latency</span>
          </div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="text-lg font-bold font-mono text-slate-100">
              {metrics.total_latency_ms.toFixed(1)} ms
            </span>
          </div>
          <div className="mt-1 flex items-center gap-1 text-[11px]">
            <HugeiconsIcon
              icon={FlashIcon}
              size={12}
              className={routerFast ? "text-emerald-400" : "text-amber-400"}
            />
            <span className={routerFast ? "text-emerald-300" : "text-amber-300"}>
              Router: {metrics.router_latency_ms.toFixed(2)} ms
            </span>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/95 p-3 transition-colors hover:border-cyan-500/50">
          <div className="flex items-center gap-1.5 text-xs text-slate-400">
            <HugeiconsIcon icon={Coins01Icon} size={14} className="text-emerald-400" />
            <span>Execution Cost</span>
          </div>
          <div className="mt-1 text-lg font-bold font-mono text-slate-100">
            ${metrics.total_cost_usd.toFixed(6)}
          </div>
          <div className="mt-1 text-[11px] text-emerald-300">
            Saved ${metrics.cost_savings_usd.toFixed(6)} ({savingsPct}% vs T3)
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/95 p-3 transition-colors hover:border-cyan-500/50">
          <div className="flex items-center gap-1.5 text-xs text-slate-400">
            <HugeiconsIcon
              icon={CheckmarkCircle02Icon}
              size={14}
              className={confOk ? "text-emerald-400" : "text-amber-400"}
            />
            <span>Confidence</span>
          </div>
          <div className="mt-1 text-lg font-bold font-mono text-slate-100">{confPct}%</div>
          <div className="mt-1 text-[11px] text-slate-400">
            Threshold {(threshold * 100).toFixed(0)}% · Complexity {decision.complexity_score.toFixed(2)}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/95 p-3 transition-colors hover:border-cyan-500/50">
          <div className="flex items-center gap-1.5 text-xs text-slate-400">
            <HugeiconsIcon icon={CpuIcon} size={14} className="text-violet-400" />
            <span>Tokens Used</span>
          </div>
          <div className="mt-1 text-lg font-bold font-mono text-slate-100">
            {metrics.input_tokens + metrics.output_tokens}
          </div>
          <div className="mt-1 text-[11px] text-slate-400 font-mono">
            {metrics.input_tokens} in / {metrics.output_tokens} out
          </div>
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <span className={`rounded-full border px-2.5 py-1 font-medium ${initialBadge.classes}`}>
            Initial: {initialBadge.label}
          </span>
          {metrics.escalated && (
            <>
              <span className="text-amber-400 font-bold">→ Escalated →</span>
              <span className={`rounded-full border px-2.5 py-1 font-medium ${finalBadge.classes}`}>
                Final: {finalBadge.label}
              </span>
            </>
          )}
          {!metrics.escalated && (
            <span className="rounded-full border border-slate-700 bg-slate-800/80 px-2.5 py-1 text-slate-300">
              No Escalation
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {decision.heuristics_triggered.map((h) => (
            <span
              key={h}
              className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-slate-300"
            >
              {h}
            </span>
          ))}
        </div>
      </div>

      {metrics.escalation_reasons.length > 0 && (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200 flex items-start gap-2">
          <HugeiconsIcon icon={Alert02Icon} size={16} className="text-amber-400 shrink-0 mt-0.5" />
          <div className="space-y-0.5">
            <div className="font-semibold text-amber-300">
              Automatic Escalation Triggered ({metrics.escalation_count}x)
            </div>
            {metrics.escalation_reasons.map((r, idx) => (
              <div key={idx} className="font-mono text-[11px]">
                {r}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
