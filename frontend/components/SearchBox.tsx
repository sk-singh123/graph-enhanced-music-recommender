"use client";
import { useEffect, useRef, useState } from "react";
import { api, type Song } from "@/lib/api";

export function SearchBox({ onPick, disabled }: { onPick: (song: Song) => void; disabled?: boolean }) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<Song[]>([]);
  const [fuzzy, setFuzzy] = useState(false);
  const [open, setOpen] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const controller = useRef<AbortController | null>(null);

  useEffect(() => {
    if (query.trim().length < 2) {
      setResults([]);
      return;
    }
    const timer = setTimeout(async () => {
      controller.current?.abort();
      controller.current = new AbortController();
      try {
        const data = await api.search(query, controller.current.signal);
        setResults(data.results);
        setFuzzy(data.fuzzy);
        setError(null);
        setOpen(true);
      } catch (e) {
        if ((e as Error).name !== "AbortError") setError((e as Error).message);
      }
    }, 200);
    return () => clearTimeout(timer);
  }, [query]);

  return (
    <div className="relative">
      <input
        aria-label="Search for a song"
        className="w-full rounded-2xl border border-slate-200 bg-white px-5 py-4 text-lg shadow-sm outline-none focus:border-violet-400 disabled:opacity-60"
        placeholder={disabled ? "Five songs selected" : "Search a song you love — try “Love Stroy”"}
        value={query}
        disabled={disabled}
        onChange={(e) => setQuery(e.target.value)}
        onFocus={() => results.length && setOpen(true)}
      />
      {error && <p className="mt-2 text-sm text-rose-600">{error}</p>}
      {open && results.length > 0 && (
        <ul className="absolute z-20 mt-2 w-full overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-lg">
          {fuzzy && <li className="px-5 pt-3 text-xs uppercase tracking-wide text-muted">Did you mean…</li>}
          {results.map((song) => (
            <li key={song.track_id}>
              <button
                className="flex w-full items-baseline justify-between gap-4 px-5 py-3 text-left hover:bg-violet-50"
                onClick={() => {
                  onPick(song);
                  setQuery("");
                  setOpen(false);
                }}
              >
                <span className="font-medium">{song.name}</span>
                <span className="truncate text-sm text-muted">{song.artist}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
