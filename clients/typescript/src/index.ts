import type { components } from "./api-types.js";

export type Song = components["schemas"]["Song"];
export type RecommendationItem = components["schemas"]["RecommendationItem"];
export type RecommendationRequest = components["schemas"]["RecommendationRequest"];

export class SonoraError extends Error {
  constructor(public status: number, public code: string, message: string, public requestId?: string) {
    super(`${status} ${code}: ${message}`);
  }
}

export class SonoraClient {
  private readonly base: string;
  constructor(baseUrl: string, private readonly options: { tenant?: string; apiKey?: string; fetch?: typeof fetch } = {}) {
    this.base = baseUrl.replace(/\/$/, "");
  }

  private async request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const headers: Record<string, string> = { "content-type": "application/json" };
    if (this.options.tenant) headers["x-tenant-id"] = this.options.tenant;
    if (this.options.apiKey) headers["x-api-key"] = this.options.apiKey;
    const response = await (this.options.fetch ?? fetch)(this.base + path, { ...init, headers });
    if (!response.ok) {
      const body = (await response.json().catch(() => ({}))) as { error?: { code: string; message: string; request_id?: string } };
      throw new SonoraError(response.status, body.error?.code ?? "error", body.error?.message ?? response.statusText, body.error?.request_id);
    }
    return (await response.json()) as T;
  }

  async search(q: string, artist = "", limit = 10): Promise<Song[]> {
    const params = new URLSearchParams({ q, artist, limit: String(limit) });
    return (await this.request<{ results: Song[] }>(`/v1/search?${params}`)).results;
  }

  async recommend(body: Partial<RecommendationRequest> & { seeds: string[] }): Promise<RecommendationItem[]> {
    return (await this.request<{ items: RecommendationItem[] }>("/v1/recommendations", { method: "POST", body: JSON.stringify(body) })).items;
  }

  async playlistFromText(prompt: string, count = 10): Promise<RecommendationItem[]> {
    return (await this.request<{ items: RecommendationItem[] }>("/v1/playlists/natural", { method: "POST", body: JSON.stringify({ prompt, count }) })).items;
  }

  async feedback(event: "like" | "skip" | "play" | "save", trackId: string, sessionId: string): Promise<void> {
    await this.request("/v1/feedback", { method: "POST", body: JSON.stringify({ event, track_id: trackId, session_id: sessionId }) });
  }
}
