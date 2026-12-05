import React, { useMemo } from "react";
import ReactFlow, {
  Background,
  Controls,
  Edge,
  Handle,
  MarkerType,
  Node,
  NodeProps,
  Position,
} from "reactflow";
import "reactflow/dist/style.css";
import type { ExecutionGraphPayload, GraphNodeData, NodeStatus } from "../types";

interface ExecutionGraphProps {
  graph: ExecutionGraphPayload | null;
  isLoading?: boolean;
}

const STATUS_STYLES: Record<NodeStatus, { border: string; bg: string; badge: string; text: string }> = {
  completed: {
    border: "border-emerald-500/80 shadow-[0_0_18px_rgba(16,185,129,0.20)]",
    bg: "bg-slate-900/95",
    badge: "bg-emerald-500/20 text-emerald-300 border-emerald-500/40",
    text: "completed",
  },
  escalated: {
    border: "border-amber-400 shadow-[0_0_20px_rgba(245,158,11,0.32)]",
    bg: "bg-amber-950/30",
    badge: "bg-amber-500/20 text-amber-300 border-amber-500/50",
    text: "escalated",
  },
  running: {
    border: "border-cyan-400 animate-pulse shadow-[0_0_18px_rgba(34,211,238,0.28)]",
    bg: "bg-slate-900",
    badge: "bg-cyan-500/20 text-cyan-300 border-cyan-500/40",
    text: "running",
  },
  failed: {
    border: "border-rose-500 shadow-[0_0_16px_rgba(244,63,94,0.25)]",
    bg: "bg-rose-950/30",
    badge: "bg-rose-500/20 text-rose-300 border-rose-500/40",
    text: "failed",
  },
  skipped: {
    border: "border-slate-700",
    bg: "bg-slate-900/60",
    badge: "bg-slate-700/40 text-slate-400 border-slate-600",
    text: "skipped",
  },
  pending: {
    border: "border-slate-700",
    bg: "bg-slate-900/80",
    badge: "bg-slate-800 text-slate-400 border-slate-700",
    text: "pending",
  },
};

function DagNodeCard({ data }: NodeProps<GraphNodeData>) {
  const isCacheHit = data.kind === "semantic_cache_hit";
  const baseStyle = STATUS_STYLES[data.status] ?? STATUS_STYLES.pending;
  const style = isCacheHit
    ? {
        border:
          "border-cyan-400/90 shadow-[0_0_24px_rgba(34,211,238,0.34)] ring-1 ring-emerald-400/40",
        bg: "bg-gradient-to-br from-cyan-950/85 via-slate-900 to-emerald-950/75",
        badge:
          "bg-gradient-to-r from-cyan-500/25 to-emerald-500/25 text-cyan-200 border-cyan-400/50",
        text: "CACHE HIT",
      }
    : baseStyle;
  const score =
    typeof data.metadata?.score === "number" ? (data.metadata.score as number) : undefined;
  const complexity =
    typeof data.metadata?.complexity_score === "number"
      ? (data.metadata.complexity_score as number)
      : undefined;
  const similarity =
    typeof data.metadata?.similarity === "number"
      ? (data.metadata.similarity as number)
      : undefined;
  const fallbackUsed = data.metadata?.fallback_used === true;

  return (
    <div
      className={`min-w-[175px] max-w-[225px] rounded-xl border px-3 py-2.5 transition-all ${style.border} ${style.bg}`}
    >
      <Handle type="target" position={Position.Left} className="!bg-cyan-400 !w-2 !h-2" />
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-semibold text-slate-100 truncate">{data.label}</span>
        <span className={`text-[10px] font-medium px-1.5 py-0.5 rounded border ${style.badge}`}>
          {style.text}
        </span>
      </div>

      {data.model && (
        <div className="mt-1 text-[11px] font-mono text-cyan-300 truncate">{data.model}</div>
      )}

      <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-[10px] text-slate-300">
        {data.latency_ms > 0 && (
          <span className="rounded bg-slate-800/90 px-1.5 py-0.5 font-mono text-slate-200">
            {data.latency_ms.toFixed(1)} ms
          </span>
        )}
        {(data.cost_usd > 0 || isCacheHit) && (
          <span className="rounded bg-slate-800/90 px-1.5 py-0.5 font-mono text-emerald-300">
            ${data.cost_usd.toFixed(isCacheHit ? 2 : 6)}
          </span>
        )}
        {similarity !== undefined && (
          <span className="rounded bg-cyan-500/15 border border-cyan-500/30 px-1.5 py-0.5 font-mono text-cyan-200">
            sim {(similarity * 100).toFixed(1)}%
          </span>
        )}
        {fallbackUsed && (
          <span className="rounded bg-amber-500/20 border border-amber-500/40 px-1.5 py-0.5 font-mono text-amber-200">
            fallback
          </span>
        )}
        {score !== undefined && (
          <span className="rounded bg-slate-800/90 px-1.5 py-0.5 font-mono text-indigo-300">
            conf {(score * 100).toFixed(0)}%
          </span>
        )}
        {complexity !== undefined && (
          <span className="rounded bg-slate-800/90 px-1.5 py-0.5 font-mono text-amber-300">
            c={complexity.toFixed(2)}
          </span>
        )}
      </div>

      {(data.input_tokens > 0 || data.output_tokens > 0) && (
        <div className="mt-1 text-[10px] text-slate-400 font-mono">
          {data.input_tokens} in / {data.output_tokens} out
        </div>
      )}
      <Handle type="source" position={Position.Right} className="!bg-cyan-400 !w-2 !h-2" />
    </div>
  );
}

const nodeTypes = { dagNode: DagNodeCard };

function computeLayeredLayout(graph: ExecutionGraphPayload): {
  nodes: Node<GraphNodeData>[];
  edges: Edge[];
} {
  // Compute topological depth (longest path from roots) for clean left-to-right DAG layout
  const inDegree = new Map<string, number>();
  const children = new Map<string, string[]>();
  const depth = new Map<string, number>();

  for (const n of graph.nodes) {
    inDegree.set(n.id, 0);
    children.set(n.id, []);
    depth.set(n.id, 0);
  }
  for (const e of graph.edges) {
    children.get(e.source)?.push(e.target);
    inDegree.set(e.target, (inDegree.get(e.target) ?? 0) + 1);
  }

  const queue: string[] = [];
  for (const [id, deg] of inDegree.entries()) {
    if (deg === 0) queue.push(id);
  }

  while (queue.length > 0) {
    const curr = queue.shift()!;
    const currDepth = depth.get(curr) ?? 0;
    for (const next of children.get(curr) ?? []) {
      depth.set(next, Math.max(depth.get(next) ?? 0, currDepth + 1));
      const nextDeg = (inDegree.get(next) ?? 1) - 1;
      inDegree.set(next, nextDeg);
      if (nextDeg === 0) queue.push(next);
    }
  }

  const columns = new Map<number, GraphNodeData[]>();
  for (const n of graph.nodes) {
    const d = depth.get(n.id) ?? 0;
    const list = columns.get(d) ?? [];
    list.push(n);
    columns.set(d, list);
  }

  const xGap = 250;
  const yGap = 115;

  const rfNodes: Node<GraphNodeData>[] = [];
  for (const [colIdx, colNodes] of columns.entries()) {
    const totalHeight = (colNodes.length - 1) * yGap;
    colNodes.forEach((nodeData, rowIdx) => {
      rfNodes.push({
        id: nodeData.id,
        type: "dagNode",
        position: {
          x: colIdx * xGap + 24,
          y: rowIdx * yGap - totalHeight / 2 + 130,
        },
        data: nodeData,
      });
    });
  }

  const rfEdges: Edge[] = graph.edges.map((e) => ({
    id: e.id,
    source: e.source,
    target: e.target,
    label: e.label ?? undefined,
    animated: true,
    markerEnd: {
      type: MarkerType.ArrowClosed,
      color: e.escalated ? "#f59e0b" : "#38bdf8",
    },
    style: {
      stroke: e.escalated ? "#f59e0b" : "#38bdf8",
      strokeWidth: e.escalated ? 2.4 : 1.8,
      strokeDasharray: e.escalated ? "6 3" : undefined,
    },
    labelStyle: {
      fill: e.escalated ? "#fcd34d" : "#94a3b8",
      fontSize: 10,
      fontWeight: 600,
    },
    labelBgStyle: {
      fill: "#0d1322",
      fillOpacity: 0.85,
    },
  }));

  return { nodes: rfNodes, edges: rfEdges };
}

export const ExecutionGraph: React.FC<ExecutionGraphProps> = ({ graph, isLoading }) => {
  const { nodes, edges } = useMemo(() => {
    if (!graph || graph.nodes.length === 0) {
      return { nodes: [], edges: [] };
    }
    return computeLayeredLayout(graph);
  }, [graph]);

  return (
    <div className="relative h-[340px] w-full rounded-2xl border border-slate-800 bg-[#0a101f] overflow-hidden">
      <div className="absolute left-4 top-3 z-10 flex items-center gap-3 pointer-events-none">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          Dynamic Execution DAG
        </span>
        {isLoading && (
          <span className="rounded-full bg-cyan-500/20 border border-cyan-500/40 px-2 py-0.5 text-[11px] text-cyan-300 animate-pulse">
            Executing pathway...
          </span>
        )}
      </div>

      {nodes.length === 0 ? (
        <div className="flex h-full items-center justify-center text-sm text-slate-500">
          Submit a query to visualize the dynamic computational DAG in real time.
        </div>
      ) : (
        <ReactFlow
          key={nodes.map((n) => n.id).join("|")}
          nodes={nodes}
          edges={edges}
          nodeTypes={nodeTypes}
          fitView
          fitViewOptions={{ padding: 0.25 }}
          zoomOnScroll={false}
          preventScrolling={false}
          proOptions={{ hideAttribution: true }}
        >
          <Background color="#1e293b" gap={20} size={1} />
          <Controls showInteractive={false} />
        </ReactFlow>
      )}
    </div>
  );
};
