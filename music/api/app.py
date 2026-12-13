"""FastAPI service: search, recommendations with score breakdowns, graph, health."""
from __future__ import annotations

import hmac
import logging
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from music.api import schemas
from music.api.observability import (
    RECOMMENDATION_LATENCY,
    RECOMMENDATIONS,
    RequestContextMiddleware,
    configure_logging,
    init_tracing,
    metrics_response,
)
from music.api.state import AppState
from music.config import Settings, get_settings
from music.engine import normalized, playlist_csv
from music.serving.strategies import RankRequest

log = logging.getLogger('music.api')


def error(status: int, code: str, message: str, request: Request | None = None) -> JSONResponse:
    rid = getattr(request.state, 'request_id', None) if request else None
    return JSONResponse(status_code=status, content={'error': {'code': code, 'message': message, 'request_id': rid}})


def create_app(settings: Settings | None = None, state: AppState | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    limiter = Limiter(key_func=get_remote_address, default_limits=[settings.rate_limit], headers_enabled=False)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, 'music', None) is None:
            app.state.music = AppState.load(settings)
        yield

    app = FastAPI(title='Music Recommender API', version='2.0.0', lifespan=lifespan,
                  description='Hybrid and trained-model music recommendations with per-item explanations.',
                  responses={422: {'model': schemas.ErrorResponse}, 429: {'model': schemas.ErrorResponse}})
    app.state.music = state
    app.state.limiter = limiter
    from music.fde.tenants import TenantRegistry
    app.state.tenants = TenantRegistry.load(settings.tenants_dir)
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=['GET', 'POST'],
                       allow_headers=['content-type', 'x-api-key', 'x-tenant-id', 'x-request-id'], expose_headers=['x-request-id'])
    app.state.tracing = init_tracing(app, settings)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        codes = {400: 'bad_request', 401: 'unauthorized', 404: 'not_found', 409: 'conflict', 503: 'unavailable'}
        return error(exc.status_code, codes.get(exc.status_code, 'error'), str(exc.detail), request)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        first = exc.errors()[0] if exc.errors() else {}
        where = '.'.join(str(p) for p in first.get('loc', []) if p != 'body')
        return error(422, 'validation_error', f"{where}: {first.get('msg', 'invalid input')}", request)

    @app.exception_handler(RateLimitExceeded)
    async def rate_limited(request: Request, exc: RateLimitExceeded):
        return error(429, 'rate_limited', f'Too many requests ({exc.detail}). Please slow down.', request)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        log.exception('Unhandled error')
        return error(500, 'internal_error', 'Something went wrong. The request ID helps us find it.', request)

    def music(request: Request, x_tenant_id: str | None = Header(None)) -> AppState:
        current = request.app.state.music
        if current is None:
            raise HTTPException(503, 'The recommendation index is still loading.')
        request.state.tenant = None
        if x_tenant_id:
            tenant = request.app.state.tenants.get(x_tenant_id)
            if tenant is None:
                raise HTTPException(404, f'Unknown tenant {x_tenant_id[:48]}')
            request.state.tenant = tenant
            return request.app.state.tenants.state_for(tenant, current, settings)
        return current

    def require_admin(x_api_key: str | None = Header(None)):
        expected = settings.admin_api_key
        if not expected or not x_api_key or not hmac.compare_digest(x_api_key, expected):
            raise HTTPException(401, 'A valid X-API-Key header is required for this route.')

    # ---------------------------------------------------------------- health
    @app.get('/healthz', tags=['ops'])
    def healthz():
        return {'status': 'ok'}

    @app.get('/readyz', tags=['ops'])
    def readyz(request: Request):
        current = request.app.state.music
        if current is None:
            return error(503, 'unavailable', 'Index loading', request)
        return {'status': 'ready', 'songs': len(current.engine.songs), 'strategies': list(current.registry.strategies),
                'bundle_hash': current.manifest.get('core_hash', '')[:12], 'load_seconds': round(current.load_seconds, 2),
                'features': sorted(current.extras), 'tracing': request.app.state.tracing}

    @app.get('/metrics', tags=['ops'], include_in_schema=False)
    def metrics(request: Request):
        current = request.app.state.music
        return metrics_response(current.engine if current else None)

    # ---------------------------------------------------------------- catalog
    @app.get('/v1/search', response_model=schemas.SearchResponse, tags=['catalog'])
    @limiter.limit(settings.rate_limit)
    def search(request: Request, q: str = Query('', max_length=120), artist: str = Query('', max_length=120),
               limit: int = Query(20, ge=1, le=40), current: AppState = Depends(music)):
        if not normalized(q) and not normalized(artist):
            raise HTTPException(400, 'Type part of a song title or artist name.')
        songs, fuzzy = current.engine.search(q, artist, limit)
        return {'query': q, 'fuzzy': fuzzy, 'results': [schemas.Song.from_record(s) for s in songs]}

    @app.get('/v1/songs/{track_id}', response_model=schemas.Song, tags=['catalog'])
    def song(track_id: str, current: AppState = Depends(music)):
        record = current.engine.songs.get(track_id)
        if record is None:
            raise HTTPException(404, f'Unknown track id {track_id[:64]}')
        return schemas.Song.from_record(record)

    @app.get('/v1/songs/{track_id}/graph', response_model=schemas.GraphResponse, tags=['catalog'])
    def song_graph(track_id: str, limit: int = Query(20, ge=1, le=30), current: AppState = Depends(music)):
        engine = current.engine
        record = engine.songs.get(track_id)
        if record is None:
            raise HTTPException(404, f'Unknown track id {track_id[:64]}')
        nodes = {track_id: schemas.GraphNode(id=track_id, label=f"{record['name']} — {record['artist']}", kind='song')}
        edges = []
        for key, weight in engine.neighbors(track_id)[:limit]:
            other = engine.songs[key]
            nodes[key] = schemas.GraphNode(id=key, label=f"{other['name']} — {other['artist']}", kind='song')
            edges.append(schemas.GraphEdge(source=track_id, target=key, kind='co_listen', weight=round(weight, 4)))
        artist_id = 'artist:' + normalized(record['artist'])
        nodes[artist_id] = schemas.GraphNode(id=artist_id, label=record['artist'], kind='artist')
        edges.append(schemas.GraphEdge(source=track_id, target=artist_id, kind='by_artist', weight=1))
        for tag in record.get('tags', [])[:5]:
            tag_id = 'tag:' + tag
            nodes[tag_id] = schemas.GraphNode(id=tag_id, label=tag, kind='tag')
            edges.append(schemas.GraphEdge(source=track_id, target=tag_id, kind='tagged', weight=1))
        for key in list(nodes):
            other = engine.songs.get(key)
            if other and key != track_id and normalized(other['artist']) == normalized(record['artist']):
                edges.append(schemas.GraphEdge(source=key, target=artist_id, kind='by_artist', weight=1))
        return {'center': track_id, 'nodes': list(nodes.values())[:40], 'edges': edges}

    # ---------------------------------------------------------------- ranking
    @app.get('/v1/strategies', response_model=list[schemas.StrategyInfo], tags=['recommendations'])
    def strategies(current: AppState = Depends(music)):
        return current.registry.describe()

    def apply_tenant(body: schemas.RecommendationRequest, tenant) -> schemas.RecommendationRequest:
        """Tenant defaults fill only the fields the client did not send."""
        if tenant is None:
            return body
        updates = {}
        for field, value in (('strategy', tenant.default_strategy), ('variety', tenant.variety), ('balance', tenant.balance),
                             ('max_per_artist', tenant.max_per_artist), ('activity', tenant.default_activity)):
            if field not in body.model_fields_set:
                updates[field] = value
        body = body.model_copy(update=updates)
        if tenant.allowed_strategies and body.strategy not in tenant.allowed_strategies:
            raise HTTPException(400, f"Strategy '{body.strategy}' is not enabled for this tenant. "
                                     f"Allowed: {', '.join(tenant.allowed_strategies)}")
        return body

    def run_recommendation(body: schemas.RecommendationRequest, current: AppState, tenant=None) -> tuple[list[dict], float]:
        body = apply_tenant(body, tenant)
        blocked = set(tenant.exclude_tags) if tenant else set()
        try:
            strategy = current.registry.get(body.strategy)
        except KeyError:
            raise HTTPException(400, f"Unknown strategy '{body.strategy}'. Available: {', '.join(current.registry.strategies)}") from None
        unknown = [k for k in body.seeds + body.liked if k not in current.engine.songs]
        if unknown:
            raise HTTPException(404, f'Unknown track id {unknown[0]}. Search for the song again.')
        rank_request = RankRequest(seeds=tuple(body.seeds), liked=tuple(body.liked), disliked=tuple(body.skipped),
                                   seen=tuple(body.seen), count=body.count, variety=body.variety, balance=body.balance,
                                   max_per_artist=body.max_per_artist, activity=body.activity, target_minutes=body.time_limit_min)
        if not rank_request.basket:
            raise HTTPException(400, 'Every seed was also skipped; keep at least one song you like.')
        if blocked:  # over-fetch, then drop songs carrying tags the tenant excludes
            from dataclasses import replace
            rank_request = replace(rank_request, count=min(body.count * 3, 150), exclude_explicit_tags=tuple(blocked))
        started = time.perf_counter()
        rows = strategy.recommend(current.engine, rank_request)
        if blocked:
            rows = [r for r in rows if not blocked & set(r['song'].get('tags', []))][:body.count]
        elapsed = time.perf_counter() - started
        RECOMMENDATIONS.labels(strategy.name).inc()
        RECOMMENDATION_LATENCY.labels(strategy.name).observe(elapsed)
        return rows, elapsed

    @app.post('/v1/recommendations', response_model=schemas.RecommendationResponse, tags=['recommendations'])
    @limiter.limit(settings.recommend_rate_limit)
    def recommend(request: Request, body: schemas.RecommendationRequest, current: AppState = Depends(music)):
        tenant = getattr(request.state, 'tenant', None)
        rows, elapsed = run_recommendation(body, current, tenant)
        body = apply_tenant(body, tenant)
        notes = []
        if len(rows) < body.count:
            notes.append(f'Only {len(rows)} songs met every filter (activity, artist limit, time budget).')
        items = [schemas.RecommendationItem(rank=i, song=schemas.Song.from_record(r['song']), score=round(r['score'], 6),
                                            signals={k: round(float(v), 6) for k, v in r['signals'].items()},
                                            weights={k: round(float(v), 4) for k, v in r.get('weights', {}).items()},
                                            explanation=r['explanation']) for i, r in enumerate(rows, 1)]
        return {'strategy': body.strategy, 'request_id': request.state.request_id, 'latency_ms': round(elapsed * 1000, 2),
                'items': items, 'notes': notes}

    @app.post('/v1/playlist.csv', response_class=PlainTextResponse, tags=['recommendations'])
    @limiter.limit(settings.recommend_rate_limit)
    def playlist(request: Request, body: schemas.RecommendationRequest, current: AppState = Depends(music)):
        rows, _ = run_recommendation(body, current, getattr(request.state, 'tenant', None))
        return PlainTextResponse(playlist_csv(rows), media_type='text/csv',
                                 headers={'content-disposition': 'attachment; filename="playlist.csv"'})

    # ---------------------------------------------------------------- admin
    @app.post('/v1/admin/reload', tags=['ops'], dependencies=[Depends(require_admin)])
    def reload(request: Request):
        request.app.state.music = AppState.load(settings)
        return {'status': 'reloaded', 'songs': len(request.app.state.music.engine.songs)}

    # Optional feature routers (AI, FDE) register themselves when importable.
    for module in ('music.api.routes_ai', 'music.api.routes_fde'):
        try:
            router = __import__(module, fromlist=['build_router']).build_router(settings, limiter, music, require_admin)
            app.include_router(router)
        except ModuleNotFoundError as exc:
            if exc.name != module:
                raise
    return app


def run() -> None:  # pragma: no cover - console entry point
    import uvicorn
    uvicorn.run('music.api.app:create_app', factory=True, host='0.0.0.0', port=8000)  # noqa: S104
