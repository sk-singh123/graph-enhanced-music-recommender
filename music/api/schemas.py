"""Request and response models for the public API (Pydantic v2)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from music.media import preview_url, spotify_link

TRACK_ID = r'^[A-Za-z0-9_\-]{1,64}$'
Activity = Literal['Any', 'Calm', 'Workout', 'Upbeat']


class Features(BaseModel):
    danceability: float | None = None
    energy: float | None = None
    acousticness: float | None = None
    valence: float | None = None
    tempo: float | None = Field(None, description='Scaled 0–1 from 0–250 BPM')
    loudness: float | None = Field(None, description='Scaled 0–1 from −60–0 dB')


class Song(BaseModel):
    track_id: str
    name: str
    artist: str
    tags: list[str] = []
    genres: list[str] = []
    duration_ms: int | None = None
    spotify_url: str | None = None
    preview_url: str | None = None
    features: Features

    @classmethod
    def from_record(cls, song: dict) -> Song:
        return cls(track_id=song['track_id'], name=song['name'], artist=song['artist'], tags=song.get('tags', []),
                   genres=song.get('genres', []), duration_ms=song.get('duration_ms'),
                   spotify_url=spotify_link(song.get('spotify_id')), preview_url=preview_url(song.get('spotify_preview_url')),
                   features=Features(**{k: song.get(k) for k in Features.model_fields}))


class SearchResponse(BaseModel):
    query: str
    fuzzy: bool = Field(description='True when no exact substring matched and spelling suggestions are shown')
    results: list[Song]


class RecommendationRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    seeds: list[str] = Field(min_length=1, max_length=20, description='Track IDs the listener likes')
    liked: list[str] = Field(default_factory=list, max_length=50)
    skipped: list[str] = Field(default_factory=list, max_length=200)
    seen: list[str] = Field(default_factory=list, max_length=500)
    count: int = Field(10, ge=1, le=50)
    strategy: str = Field('hybrid', max_length=32)
    variety: float = Field(.3, ge=0, le=1)
    balance: float = Field(.35, ge=0, le=1, description='Hybrid only: 0 = lean on listening, 1 = lean on sound')
    max_per_artist: int = Field(0, ge=0, le=10)
    activity: Activity = 'Any'
    time_limit_min: float = Field(0, ge=0, le=600)

    @field_validator('seeds', 'liked', 'skipped', 'seen')
    @classmethod
    def valid_ids(cls, values: list[str]) -> list[str]:
        import re
        for value in values:
            if not re.fullmatch(TRACK_ID, value):
                raise ValueError(f'Invalid track id: {value[:70]!r}')
        return values


class RecommendationItem(BaseModel):
    rank: int
    song: Song
    score: float
    signals: dict[str, float] = Field(description='Per-signal evidence behind the score (explainability)')
    weights: dict[str, float] = {}
    explanation: str


class RecommendationResponse(BaseModel):
    strategy: str
    request_id: str
    latency_ms: float
    items: list[RecommendationItem]
    notes: list[str] = []


class GraphNode(BaseModel):
    id: str
    label: str
    kind: Literal['song', 'artist', 'tag']


class GraphEdge(BaseModel):
    source: str
    target: str
    kind: Literal['co_listen', 'by_artist', 'tagged']
    weight: float


class GraphResponse(BaseModel):
    center: str
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class StrategyInfo(BaseModel):
    name: str
    description: str


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody
