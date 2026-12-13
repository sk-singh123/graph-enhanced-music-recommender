"use client";
import { useEffect, useState } from "react";
import { GraphPanel } from "@/components/GraphPanel";
import { RecommendationCard } from "@/components/RecommendationCard";
import { SearchBox } from "@/components/SearchBox";
import { api, ApiError, type RecommendationResponse, type Song, type StrategyInfo } from "@/lib/api";

type Activity = "Any" | "Calm" | "Workout" | "Upbeat";

export default function Discover() {
  const [seeds, setSeeds] = useState<Song[]>([]);
  const [liked, setLiked] = useState<string[]>([]);
  const [skipped, setSkipped] = useState<string[]>([]);
  const [strategies, setStrategies] = useState<StrategyInfo[]>([]);
  const [strategy, setStrategy] = useState("hybrid");
  const [variety, setVariety] = useState(0.3);
  const [perArtist, setPerArtist] = useState(0);
  const [activity, setActivity] = useState<Activity>("Any");
  const [minutes, setMinutes] = useState(0);
  const [result, setResult] = useState<RecommendationResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [explore, setExplore] = useState<string | null>(null);
  const [offline, setOffline] = useState<string | null>(null);

  useEffect(() => {
    api.strategies().then((s) => { setStrategies(s); setOffline(null); }).catch((e) => { setStrategies([]); setOffline((e as Error).message); });
  }, []);

  const request = () => ({
    seeds: seeds.map((s) => s.track_id),
    liked,
    skipped,
    strategy,
    variety,
    max_per_artist: perArtist,
    activity,
    time_limit_min: minutes,
    count: 10,
  });

  async function recommend() {
    if (!seeds.length) return;
    setLoading(true);
    setError(null);
    try {
      setResult(await api.recommend(request()));
    } catch (e) {
      const err = e as ApiError;
      setError(`${err.message}${err.requestId ? ` (request ${err.requestId})` : ""}`);
    } finally {
      setLoading(false);
    }
  }

  async function exportCsv() {
    const blob = await api.playlistCsv(request());
    const url = URL.createObjectURL(blob);
    const a = Object.assign(document.createElement("a"), { href: url, download: "sonora-playlist.csv" });
    a.click();
    URL.revokeObjectURL(url);
  }

  const description = strategies.find((s) => s.name === strategy)?.description;

  return (
    <>
      <section className="mb-8 rounded-3xl bg-gradient-to-br from-ink to-plum px-8 py-10 text-white">
        <p className="text-xs font-bold tracking-[0.2em] text-mint">SONORA / DISCOVER</p>
        <h1 className="mt-3 text-4xl font-bold leading-tight tracking-tight">Start with a song you love.</h1>
        <p className="mt-3 max-w-xl text-lg text-slate-300">
          Pick up to five favourites. Every suggestion shows the evidence behind it, and you can steer variety, mood and length.
        </p>
      </section>

      {offline && (
        <p className="mb-4 rounded-xl bg-rose-50 p-3 text-sm text-rose-700">
          {offline} Start it in another terminal, then refresh this page.
        </p>
      )}

      <SearchBox disabled={seeds.length >= 5} onPick={(song) => !seeds.some((s) => s.track_id === song.track_id) && setSeeds([...seeds, song])} />

      {seeds.length > 0 && (
        <div className="mt-4 flex flex-wrap gap-2">
          {seeds.map((s) => (
            <span key={s.track_id} className="flex items-center gap-2 rounded-full bg-violet-100 px-3 py-1.5 text-sm text-violet-900">
              {s.name} · {s.artist}
              <button aria-label={`Remove ${s.name}`} onClick={() => setSeeds(seeds.filter((x) => x.track_id !== s.track_id))}>×</button>
            </span>
          ))}
        </div>
      )}

      <section className="mt-6 grid gap-5 rounded-2xl border border-slate-100 bg-white p-5 shadow-sm sm:grid-cols-2 lg:grid-cols-5">
        <label className="text-sm lg:col-span-2">
          <span className="text-muted">Method</span>
          <select className="mt-1 w-full rounded-xl border border-slate-200 px-3 py-2" value={strategy} onChange={(e) => setStrategy(e.target.value)}>
            {(strategies.length ? strategies : [{ name: "hybrid", description: "" }]).map((s) => (
              <option key={s.name} value={s.name}>{s.name}</option>
            ))}
          </select>
          {description && <span className="mt-1 block text-xs text-muted">{description}</span>}
        </label>
        <label className="text-sm">
          <span className="text-muted">Variety {variety.toFixed(1)}</span>
          <input type="range" min={0} max={1} step={0.1} value={variety} onChange={(e) => setVariety(+e.target.value)} className="mt-3 w-full" />
        </label>
        <label className="text-sm">
          <span className="text-muted">Mood</span>
          <select className="mt-1 w-full rounded-xl border border-slate-200 px-3 py-2" value={activity} onChange={(e) => setActivity(e.target.value as Activity)}>
            {["Any", "Calm", "Workout", "Upbeat"].map((a) => <option key={a}>{a}</option>)}
          </select>
        </label>
        <div className="grid grid-cols-2 gap-3 text-sm">
          <label>
            <span className="text-muted">Per artist</span>
            <input type="number" min={0} max={10} value={perArtist} onChange={(e) => setPerArtist(+e.target.value)} className="mt-1 w-full rounded-xl border border-slate-200 px-2 py-2" />
          </label>
          <label>
            <span className="text-muted">Minutes</span>
            <input type="number" min={0} max={600} value={minutes} onChange={(e) => setMinutes(+e.target.value)} className="mt-1 w-full rounded-xl border border-slate-200 px-2 py-2" />
          </label>
        </div>
      </section>

      <div className="mt-5 flex flex-wrap items-center gap-3">
        <button disabled={!seeds.length || loading} onClick={recommend}
          className="rounded-xl bg-violet-600 px-6 py-3 font-semibold text-white shadow hover:bg-violet-700 disabled:opacity-50">
          {loading ? "Finding songs…" : "Get recommendations"}
        </button>
        {result && <button onClick={exportCsv} className="rounded-xl border border-slate-200 bg-white px-4 py-3 text-sm hover:bg-slate-50">Export CSV</button>}
        {(liked.length > 0 || skipped.length > 0) && (
          <button onClick={() => { setLiked([]); setSkipped([]); }} className="text-sm text-muted hover:underline">
            Clear feedback ({liked.length} liked, {skipped.length} skipped)
          </button>
        )}
        {result && <span className="ml-auto text-xs text-muted">Ranked in {result.latency_ms.toFixed(0)} ms</span>}
      </div>

      {error && <p className="mt-4 rounded-xl bg-rose-50 p-3 text-sm text-rose-700">{error}</p>}
      {result?.notes.map((n) => <p key={n} className="mt-3 text-sm text-amber-700">{n}</p>)}

      <section className="mt-6 grid gap-4 md:grid-cols-2">
        {result?.items.map((item) => (
          <RecommendationCard
            key={item.song.track_id}
            item={item}
            onExplore={() => setExplore(item.song.track_id)}
            onLike={() => { setLiked([...liked, item.song.track_id]); api.feedback("like", item.song.track_id); }}
            onSkip={() => { setSkipped([...skipped, item.song.track_id]); api.feedback("skip", item.song.track_id); }}
          />
        ))}
      </section>
      {result && (liked.length > 0 || skipped.length > 0) && (
        <p className="mt-4 text-sm text-muted">Feedback is applied the next time you press “Get recommendations”.</p>
      )}
      {explore && <GraphPanel trackId={explore} onClose={() => setExplore(null)} />}
    </>
  );
}
