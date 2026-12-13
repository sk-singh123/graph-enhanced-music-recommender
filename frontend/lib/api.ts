import type { components } from "./api-types";

export type Song = components["schemas"]["Song"];
export type RecommendationItem = components["schemas"]["RecommendationItem"];
export type RecommendationRequest = components["schemas"]["RecommendationRequest"];
export type RecommendationResponse = components["schemas"]["RecommendationResponse"];
export type SearchResponse = components["schemas"]["SearchResponse"];
export type GraphResponse = components["schemas"]["GraphResponse"];
export type StrategyInfo = components["schemas"]["StrategyInfo"];

// 127.0.0.1 avoids Windows resolving "localhost" to IPv6 (::1), where the API is not listening.
export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(public status: number, public code: string, message: string, public requestId?: string) {
    super(message);
  }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, {
      ...init,
      signal: init?.signal ?? AbortSignal.timeout(15000),
      headers: { "content-type": "application/json", ...(init?.headers ?? {}) },
    });
  } catch (e) {
    if ((e as Error).name === "AbortError" && init?.signal) throw e; // superseded by a newer search
    throw new ApiError(0, "unreachable", `Cannot reach the API at ${API_URL}. Is \`uv run music serve\` running?`);
  }
  if (!response.ok) {
    let body: { error?: { code?: string; message?: string; request_id?: string } } = {};
    try {
      body = await response.json();
    } catch {
      /* non-JSON error */
    }
    throw new ApiError(response.status, body.error?.code ?? "error", body.error?.message ?? response.statusText, body.error?.request_id);
  }
  return (await response.json()) as T;
}

export const api = {
  search: (q: string, signal?: AbortSignal) =>
    call<SearchResponse>(`/v1/search?${new URLSearchParams({ q, limit: "8" })}`, { signal }),
  strategies: () => call<StrategyInfo[]>("/v1/strategies"),
  recommend: (body: Partial<RecommendationRequest> & { seeds: string[] }) =>
    call<RecommendationResponse>("/v1/recommendations", { method: "POST", body: JSON.stringify(body) }),
  graph: (id: string) => call<GraphResponse>(`/v1/songs/${encodeURIComponent(id)}/graph?limit=20`),
  playlistCsv: async (body: Partial<RecommendationRequest> & { seeds: string[] }) => {
    const response = await fetch(`${API_URL}/v1/playlist.csv`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok) throw new ApiError(response.status, "error", "Could not export the playlist");
    return response.blob();
  },
  natural: (prompt: string, count = 10) =>
    call<NaturalPlaylistResponse>("/v1/playlists/natural", { method: "POST", body: JSON.stringify({ prompt, count }) }),
  feedback: (event: "like" | "skip" | "play", trackId: string) =>
    call<{ accepted: boolean }>("/v1/feedback", {
      method: "POST",
      body: JSON.stringify({ event, track_id: trackId, session_id: sessionId() }),
    }).catch(() => ({ accepted: false })),
};

export type NaturalPlaylistResponse = {
  prompt: string;
  interpreted: Record<string, unknown>;
  parser: string;
  items: RecommendationItem[];
  notes: string[];
};

function sessionId(): string {
  if (typeof window === "undefined") return "server";
  const key = "sonora-session";
  try {
    let id = window.sessionStorage.getItem(key);
    if (!id) {
      id = crypto.randomUUID();
      window.sessionStorage.setItem(key, id);
    }
    return id;
  } catch {
    return "anonymous";
  }
}
