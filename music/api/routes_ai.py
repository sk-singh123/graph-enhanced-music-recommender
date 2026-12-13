"""AI routes: semantic search and natural-language playlists."""
from __future__ import annotations

import time

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from music.api import schemas


class NaturalPlaylistRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=300)
    count: int = Field(10, ge=1, le=50)


class NaturalPlaylistResponse(BaseModel):
    prompt: str
    interpreted: dict
    parser: str
    source: str
    latency_ms: float
    items: list[schemas.RecommendationItem]
    notes: list[str] = []


class SemanticHit(BaseModel):
    song: schemas.Song
    score: float


def ensure_ai(state) -> None:
    """Create the parser/builder once per process (LLM client only if configured)."""
    if 'playlist_builder' in state.extras:
        return
    from music.ai.llm import client_from_settings
    from music.ai.playlist import LLMParser, LLMRerankStrategy, PlaylistBuilder, RuleParser
    rules = RuleParser(state.engine)
    client = client_from_settings(state.settings)
    parser = LLMParser(client, rules) if client else rules
    if client is not None:
        state.extras['llm_client'] = client
    state.extras['playlist_builder'] = PlaylistBuilder(state.engine, state.extras.get('semantic'), state.registry, parser)
    if client is not None:
        base = state.registry.strategies.get('ltr') or state.registry.get('hybrid')
        state.registry.add(LLMRerankStrategy(base, client))


def build_router(settings, limiter, music, require_admin) -> APIRouter:
    router = APIRouter(tags=['ai'])

    @router.get('/v1/search/semantic', response_model=list[SemanticHit])
    @limiter.limit(settings.rate_limit)
    def semantic_search(request: Request, q: str = Query(..., min_length=2, max_length=200), limit: int = Query(20, ge=1, le=50),
                        state=Depends(music)):
        index = state.extras.get('semantic')
        if index is None:
            raise HTTPException(503, 'Semantic index not built. Run `python -m music.ai.build_index`.')
        return [{'song': schemas.Song.from_record(state.engine.songs[k]), 'score': round(s, 4)} for k, s, _ in index.search(q, limit)]

    @router.post('/v1/playlists/natural', response_model=NaturalPlaylistResponse)
    @limiter.limit(settings.recommend_rate_limit)
    def natural_playlist(request: Request, body: NaturalPlaylistRequest, state=Depends(music)):
        ensure_ai(state)
        builder = state.extras['playlist_builder']
        started = time.perf_counter()
        result = builder.build(body.prompt, body.count, state.listeners)
        elapsed = time.perf_counter() - started
        items = [schemas.RecommendationItem(rank=i, song=schemas.Song.from_record(r['song']), score=round(r['score'], 6),
                                            signals={k: round(float(v), 6) for k, v in r['signals'].items()},
                                            explanation=r['explanation']) for i, r in enumerate(result['items'], 1)]
        return {'prompt': body.prompt, 'interpreted': result['intent'].model_dump(exclude_none=True, exclude_defaults=True),
                'parser': getattr(builder.parser, 'name', 'rules'), 'source': result['source'],
                'latency_ms': round(elapsed * 1000, 1), 'items': items, 'notes': result['notes']}

    return router
