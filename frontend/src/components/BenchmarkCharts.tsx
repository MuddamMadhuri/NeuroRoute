import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { BenchmarkRunResponse } from "../types";

interface BenchmarkChartsProps {
  result: BenchmarkRunResponse;
}

const TIER_COLORS: Record<string, string> = {
  tier_1_fast: "#10b981",
  tier_2_tool: "#06b6d4",
  tier_3_deep: "#8b5cf6",
};

const TIER_LABELS: Record<string, string> = {
  tier_1_fast: "Tier 1 (Fast)",
  tier_2_tool: "Tier 2 (Tool/RAG)",
  tier_3_deep: "Tier 3 (Deep)",
};

export const BenchmarkCharts: React.FC<BenchmarkChartsProps> = ({ result }) => {
  const latencyData = [
    {
      name: "Avg Latency (ms)",
      NeuroRoute: result.neuroroute_avg_latency_ms,
      "Fixed Tier-3 Baseline": result.baseline_avg_latency_ms,
    },
  ];

  const costData = [
    {
      name: "Total Cost ($)",
      NeuroRoute: Number(result.neuroroute_total_cost_usd.toFixed(6)),
      "Fixed Tier-3 Baseline": Number(result.baseline_total_cost_usd.toFixed(6)),
    },
  ];

  const tierPieData = Object.entries(result.tier_distribution)
    .filter(([, count]) => count > 0)
    .map(([tier, count]) => ({
      name: TIER_LABELS[tier] ?? tier,
      tierKey: tier,
      value: count,
    }));

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="text-xs text-slate-400">Queries Evaluated</div>
          <div className="mt-1 text-2xl font-bold font-mono text-slate-100">
            {result.queries_evaluated}
          </div>
        </div>
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-4">
          <div className="text-xs text-emerald-300">Cost Reduction</div>
          <div className="mt-1 text-2xl font-bold font-mono text-emerald-300">
            {result.cost_reduction_pct.toFixed(1)}%
          </div>
        </div>
        <div className="rounded-xl border border-cyan-500/30 bg-cyan-500/10 p-4">
          <div className="text-xs text-cyan-300">Latency Reduction</div>
          <div className="mt-1 text-2xl font-bold font-mono text-cyan-300">
            {result.latency_reduction_pct.toFixed(1)}%
          </div>
        </div>
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-4">
          <div className="text-xs text-amber-300">Escalation Rate</div>
          <div className="mt-1 text-2xl font-bold font-mono text-amber-300">
            {result.escalation_rate_pct.toFixed(1)}%
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <h3 className="mb-3 text-sm font-semibold text-slate-200">
            Latency: NeuroRoute vs. Baseline (ms)
          </h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={latencyData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
                <YAxis stroke="#94a3b8" fontSize={12} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    borderRadius: "8px",
                    color: "#f1f5f9",
                  }}
                />
                <Legend />
                <Bar dataKey="NeuroRoute" fill="#06b6d4" radius={[6, 6, 0, 0]} />
                <Bar dataKey="Fixed Tier-3 Baseline" fill="#64748b" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <h3 className="mb-3 text-sm font-semibold text-slate-200">
            Total Cost: NeuroRoute vs. Baseline ($)
          </h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={costData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
                <YAxis stroke="#94a3b8" fontSize={12} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    borderRadius: "8px",
                    color: "#f1f5f9",
                  }}
                />
                <Legend />
                <Bar dataKey="NeuroRoute" fill="#10b981" radius={[6, 6, 0, 0]} />
                <Bar dataKey="Fixed Tier-3 Baseline" fill="#8b5cf6" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <h3 className="mb-3 text-sm font-semibold text-slate-200">Tier Distribution</h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={tierPieData}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  innerRadius={52}
                  outerRadius={82}
                  paddingAngle={4}
                >
                  {tierPieData.map((entry) => (
                    <Cell
                      key={entry.tierKey}
                      fill={TIER_COLORS[entry.tierKey] ?? "#38bdf8"}
                    />
                  ))}
                </Pie>
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    borderRadius: "8px",
                    color: "#f1f5f9",
                  }}
                />
                <Legend />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 overflow-hidden">
        <div className="border-b border-slate-800 px-4 py-3 text-sm font-semibold text-slate-200">
          Per-Query Benchmark Breakdown
        </div>
        <div className="max-h-72 overflow-y-auto">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 bg-slate-950 text-slate-400">
              <tr>
                <th className="px-4 py-2.5">ID</th>
                <th className="px-4 py-2.5">Difficulty</th>
                <th className="px-4 py-2.5">Query</th>
                <th className="px-4 py-2.5">Final Tier</th>
                <th className="px-4 py-2.5">NR Latency</th>
                <th className="px-4 py-2.5">Base Latency</th>
                <th className="px-4 py-2.5">NR Cost</th>
                <th className="px-4 py-2.5">Base Cost</th>
                <th className="px-4 py-2.5">Conf</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {result.items.map((item) => (
                <tr key={item.id} className="hover:bg-slate-800/30">
                  <td className="px-4 py-2 font-mono text-slate-300">{item.id}</td>
                  <td className="px-4 py-2 capitalize text-slate-300">{item.difficulty}</td>
                  <td className="px-4 py-2 max-w-xs truncate text-slate-200" title={item.query}>
                    {item.query}
                  </td>
                  <td className="px-4 py-2 font-mono text-cyan-300">
                    {item.neuroroute_tier}
                    {item.escalated ? " ↑" : ""}
                  </td>
                  <td className="px-4 py-2 font-mono text-slate-200">
                    {item.neuroroute_latency_ms.toFixed(1)} ms
                  </td>
                  <td className="px-4 py-2 font-mono text-slate-400">
                    {item.baseline_latency_ms.toFixed(1)} ms
                  </td>
                  <td className="px-4 py-2 font-mono text-emerald-300">
                    ${item.neuroroute_cost_usd.toFixed(6)}
                  </td>
                  <td className="px-4 py-2 font-mono text-slate-400">
                    ${item.baseline_cost_usd.toFixed(6)}
                  </td>
                  <td className="px-4 py-2 font-mono text-indigo-300">
                    {(item.neuroroute_confidence * 100).toFixed(0)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
