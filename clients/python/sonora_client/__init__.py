"""Typed client for the Sonora API.

    from sonora_client import SonoraClient
    client = SonoraClient("https://your-api", tenant="demo-radio")
    song = client.search("love story", artist="taylor swift")[0]
    for item in client.recommend([song.track_id], count=5, strategy="ltr"):
        print(item.rank, item.song.name, "—", item.explanation)
"""
from __future__ import annotations

from typing import Literal

import httpx
from pydantic import BaseModel

__all__ = ['SonoraClient', 'SonoraError', 'Song', 'RecommendationItem']


class SonoraError(RuntimeError):
    def __init__(self, status: int, code: str, message: str, request_id: str | None):
        super().__init__(f'{status} {code}: {message} (request {request_id})')
        self.status, self.code, self.request_id = status, code, request_id


class Features(BaseModel):
    danceability: float | None = None
    energy: float | None = None
    acousticness: float | None = None
    valence: float | None = None
    tempo: float | None = None
    loudness: float | None = None


class Song(BaseModel):
    track_id: str
    name: str
    artist: str
    tags: list[str] = []
    genres: list[str] = []
    duration_ms: int | None = None
    spotify_url: str | None = None
    preview_url: str | None = None
    features: Features = Features()


class RecommendationItem(BaseModel):
    rank: int
    song: Song
    score: float
    signals: dict[str, float]
    explanation: str


class SonoraClient:
    def __init__(self, base_url: str, *, tenant: str | None = None, api_key: str | None = None, timeout: float = 15,
                 transport: httpx.BaseTransport | None = None):
        headers = {'user-agent': 'sonora-client/2.0'}
        if tenant: headers['x-tenant-id'] = tenant
        if api_key: headers['x-api-key'] = api_key
        self._http = httpx.Client(base_url=base_url.rstrip('/'), headers=headers, timeout=timeout, transport=transport)

    def _request(self, method: str, path: str, **kwargs):
        response = self._http.request(method, path, **kwargs)
        if response.status_code >= 400:
            try:
                error = response.json()['error']
            except (ValueError, KeyError):
                error = {'code': 'error', 'message': response.text[:200], 'request_id': None}
            raise SonoraError(response.status_code, error.get('code', 'error'), error.get('message', ''), error.get('request_id'))
        return response

    def search(self, query: str, artist: str = '', limit: int = 10) -> list[Song]:
        data = self._request('GET', '/v1/search', params={'q': query, 'artist': artist, 'limit': limit}).json()
        return [Song.model_validate(s) for s in data['results']]

    def recommend(self, seeds: list[str], *, count: int = 10, strategy: str | None = None, variety: float | None = None,
                  activity: Literal['Any', 'Calm', 'Workout', 'Upbeat'] | None = None, skipped: list[str] | None = None,
                  time_limit_min: float | None = None) -> list[RecommendationItem]:
        body = {'seeds': seeds, 'count': count, 'strategy': strategy, 'variety': variety, 'activity': activity,
                'skipped': skipped, 'time_limit_min': time_limit_min}
        data = self._request('POST', '/v1/recommendations', json={k: v for k, v in body.items() if v is not None}).json()
        return [RecommendationItem.model_validate(i) for i in data['items']]

    def playlist_from_text(self, prompt: str, count: int = 10) -> list[RecommendationItem]:
        data = self._request('POST', '/v1/playlists/natural', json={'prompt': prompt, 'count': count}).json()
        return [RecommendationItem.model_validate(i) for i in data['items']]

    def feedback(self, event: Literal['like', 'skip', 'play', 'save'], track_id: str, session_id: str) -> None:
        self._request('POST', '/v1/feedback', json={'event': event, 'track_id': track_id, 'session_id': session_id})

    def strategies(self) -> list[str]:
        return [s['name'] for s in self._request('GET', '/v1/strategies').json()]

    def close(self) -> None:
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
