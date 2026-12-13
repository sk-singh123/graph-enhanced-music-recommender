"use client";
import dynamic from "next/dynamic";
import { useEffect, useRef, useState } from "react";
import { api, type GraphResponse } from "@/lib/api";

const ForceGraph2D = dynamic(() => import("react-force-graph-2d"), { ssr: false });
const COLORS = { song: "#7555c5", artist: "#e8875d", tag: "#2fae95" } as const;

export function GraphPanel({ trackId, onClose }: { trackId: string; onClose: () => void }) {
  const [graph, setGraph] = useState<GraphResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const ref = useRef<any>(null);
  useEffect(() => {
    api.graph(trackId).then(setGraph).catch((e) => setError((e as Error).message));
  }, [trackId]);
  return (
    <div className="fixed inset-0 z-40 flex items-center justify-center bg-ink/60 p-4" onClick={onClose}>
      <div className="w-full max-w-3xl rounded-2xl bg-white p-4 shadow-2xl" onClick={(e) => e.stopPropagation()}>
        <div className="mb-2 flex items-center justify-between">
          <h3 className="font-semibold">Connections</h3>
          <button onClick={onClose} className="rounded-lg px-3 py-1 text-sm hover:bg-slate-100">Close</button>
        </div>
        <p className="mb-2 text-xs text-muted">
          <span style={{ color: COLORS.song }}>● songs</span> joined by shared listeners · <span style={{ color: COLORS.artist }}>● artist</span> ·{" "}
          <span style={{ color: COLORS.tag }}>● tags</span>. At most 40 nodes.
        </p>
        {error && <p className="text-rose-600">{error}</p>}
        {graph && (
          <ForceGraph2D
            ref={ref}
            width={720}
            height={440}
            graphData={{
              nodes: graph.nodes.map((n) => ({ ...n })),
              links: graph.edges.map((e) => ({ source: e.source, target: e.target, kind: e.kind, weight: e.weight })),
            }}
            nodeLabel={(n) => (n as { label: string }).label}
            nodeColor={(n) => COLORS[(n as { kind: keyof typeof COLORS }).kind]}
            nodeRelSize={3.5}
            linkWidth={(l) => 0.5 + 3 * ((l as { weight: number }).weight ?? 0)}
            linkColor={() => "#cbd5e1"}
            cooldownTicks={80}
            onEngineStop={() => ref.current?.zoomToFit(400, 30)}
            nodeCanvasObjectMode={() => "after"}
            nodeCanvasObject={(node, ctx, scale) => {
              const n = node as { x: number; y: number; label: string; id: string };
              const text = n.label.length > 28 ? n.label.slice(0, 27) + "…" : n.label;
              ctx.font = `${(n.id === trackId ? 13 : 10) / scale}px sans-serif`;
              ctx.fillStyle = "#334155";
              ctx.textAlign = "center";
              ctx.fillText(text, n.x, n.y + 11 / scale);
            }}
          />
        )}
      </div>
    </div>
  );
}
