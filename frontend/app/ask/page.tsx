"use client";
import { useState } from "react";
import { RecommendationCard } from "@/components/RecommendationCard";
import { api, ApiError, type NaturalPlaylistResponse } from "@/lib/api";

const EXAMPLES = ["sad acoustic songs for a rainy evening", "upbeat 80s pop for a 30 minute run", "calm instrumental jazz to focus"];

export default function Ask() {
  const [prompt, setPrompt] = useState("");
  const [result, setResult] = useState<NaturalPlaylistResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function run(text: string) {
    setPrompt(text);
    setLoading(true);
    setError(null);
    try {
      setResult(await api.natural(text));
    } catch (e) {
      setError((e as ApiError).message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <>
      <section className="mb-6 rounded-3xl bg-gradient-to-br from-ink to-plum px-8 py-10 text-white">
        <p className="text-xs font-bold tracking-[0.2em] text-mint">SONORA / DESCRIBE</p>
        <h1 className="mt-3 text-4xl font-bold tracking-tight">Describe the playlist you want.</h1>
        <p className="mt-3 max-w-xl text-slate-300">
          Your words become a structured request (mood, energy, length, example songs). The real ranker then picks songs that exist in the catalogue.
        </p>
      </section>
      <form onSubmit={(e) => { e.preventDefault(); if (prompt.trim()) run(prompt); }} className="flex gap-3">
        <input value={prompt} onChange={(e) => setPrompt(e.target.value)} maxLength={300}
          className="flex-1 rounded-2xl border border-slate-200 bg-white px-5 py-4 text-lg shadow-sm outline-none focus:border-violet-400"
          placeholder="e.g. sad acoustic songs for a rainy evening" />
        <button disabled={loading} className="rounded-2xl bg-violet-600 px-6 font-semibold text-white disabled:opacity-50">{loading ? "Thinking…" : "Build"}</button>
      </form>
      <div className="mt-3 flex flex-wrap gap-2">
        {EXAMPLES.map((x) => <button key={x} onClick={() => run(x)} className="rounded-full bg-white px-3 py-1.5 text-sm text-violet-700 shadow-sm hover:bg-violet-50">{x}</button>)}
      </div>
      {error && <p className="mt-4 rounded-xl bg-rose-50 p-3 text-sm text-rose-700">{error}</p>}
      {result && (
        <div className="mt-6 rounded-2xl bg-white p-4 text-sm shadow-sm">
          <p className="text-muted">Understood as <span className="font-mono text-xs">({result.parser})</span>:</p>
          <pre className="mt-2 overflow-x-auto rounded-xl bg-slate-50 p-3 text-xs">{JSON.stringify(result.interpreted, null, 2)}</pre>
          {result.notes.map((n) => <p key={n} className="mt-2 text-amber-700">{n}</p>)}
        </div>
      )}
      <section className="mt-6 grid gap-4 md:grid-cols-2">
        {result?.items.map((item) => (
          <RecommendationCard key={item.song.track_id} item={item} onLike={() => api.feedback("like", item.song.track_id)}
            onSkip={() => api.feedback("skip", item.song.track_id)} onExplore={() => undefined} />
        ))}
      </section>
    </>
  );
}
