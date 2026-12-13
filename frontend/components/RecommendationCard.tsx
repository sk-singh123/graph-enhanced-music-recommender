"use client";
import { useState } from "react";
import type { RecommendationItem } from "@/lib/api";

const LABELS: Record<string, string> = {
  content: "Sound & tags",
  listening: "Shared listeners",
  graph: "Song graph",
  popularity: "Popularity",
  als: "ALS model",
  ease: "EASE model",
  ltr: "Learned ranker",
  semantic: "Text match",
};

export function RecommendationCard({
  item,
  onLike,
  onSkip,
  onExplore,
}: {
  item: RecommendationItem;
  onLike: () => void;
  onSkip: () => void;
  onExplore?: () => void;
}) {
  const [why, setWhy] = useState(false);
  const { song } = item;
  const signals = Object.entries(item.signals);
  const max = Math.max(...signals.map(([, v]) => Math.abs(v)), 1e-9);
  return (
    <article className="rounded-2xl border border-slate-100 bg-white p-5 shadow-sm">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-semibold text-violet-500">#{item.rank}</p>
          <h3 className="text-lg font-semibold leading-snug">{song.name}</h3>
          <p className="text-muted">{song.artist}</p>
        </div>
        <div className="flex shrink-0 gap-2">
          <button onClick={onLike} className="rounded-xl bg-emerald-50 px-3 py-2 text-sm text-emerald-700 hover:bg-emerald-100" title="More like this">♥ More</button>
          <button onClick={onSkip} className="rounded-xl bg-slate-100 px-3 py-2 text-sm text-slate-600 hover:bg-slate-200" title="Skip this song">Skip</button>
        </div>
      </div>
      {song.preview_url ? (
        <audio controls preload="none" src={song.preview_url} className="mt-3 h-9 w-full" />
      ) : (
        <p className="mt-3 text-xs text-muted">Preview unavailable for this song.</p>
      )}
      <div className="mt-3 flex flex-wrap items-center gap-2 text-sm">
        {song.spotify_url && (
          <a href={song.spotify_url} target="_blank" rel="noreferrer" className="rounded-lg bg-[#1db954]/10 px-2.5 py-1 text-[#127a37]">Open in Spotify</a>
        )}
        {song.tags.slice(0, 3).map((t) => (
          <span key={t} className="rounded-lg bg-slate-100 px-2 py-1 text-xs text-slate-600">{t}</span>
        ))}
        <button onClick={() => setWhy(!why)} className="ml-auto text-violet-600 hover:underline">{why ? "Hide" : "Why this song?"}</button>
        {onExplore && <button onClick={onExplore} className="text-violet-600 hover:underline">Connections</button>}
      </div>
      {why && (
        <div className="mt-3 rounded-xl bg-violet-50/60 p-3 text-sm">
          <p className="mb-2">{item.explanation}</p>
          {signals.map(([name, value]) => (
            <div key={name} className="mb-1 flex items-center gap-2">
              <span className="w-32 shrink-0 text-xs text-muted">{LABELS[name] ?? name}</span>
              <div className="h-2 flex-1 rounded bg-white">
                <div className="h-2 rounded bg-violet-400" style={{ width: `${Math.max(3, (Math.abs(value) / max) * 100)}%` }} />
              </div>
              <span className="w-14 text-right font-mono text-xs">{value.toFixed(3)}</span>
            </div>
          ))}
          {Object.keys(item.weights).length > 0 && (
            <p className="mt-2 text-xs text-muted">
              Weights: {Object.entries(item.weights).map(([k, v]) => `${LABELS[k] ?? k} ${v.toFixed(2)}`).join(" · ")}
            </p>
          )}
        </div>
      )}
    </article>
  );
}
