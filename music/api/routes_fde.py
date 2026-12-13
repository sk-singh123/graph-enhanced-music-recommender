"""Customer-integration routes: feedback events, tenant info, embeddable widget."""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from music.api.observability import FEEDBACK
from music.fde.feedback import EventType, FeedbackStore

STATIC = Path(__file__).parent / 'static'


class FeedbackEvent(BaseModel):
    event: EventType
    track_id: str = Field(pattern=r'^[A-Za-z0-9_\-]{1,64}$')
    session_id: str = Field(pattern=r'^[A-Za-z0-9_\-]{1,64}$', description='Pseudonymous; never an email or name')
    strategy: str | None = Field(None, max_length=32)


class FeedbackBatch(BaseModel):
    events: list[FeedbackEvent] = Field(min_length=1, max_length=100)


class TenantInfo(BaseModel):
    id: str
    display_name: str
    default_strategy: str
    allowed_strategies: list[str]
    branding: dict


def build_router(settings, limiter, music, require_admin) -> APIRouter:
    router = APIRouter(tags=['integration'])
    store: dict[str, FeedbackStore] = {}

    def feedback_store() -> FeedbackStore:
        if 'db' not in store:
            store['db'] = FeedbackStore(settings.database_url)
        return store['db']

    def record(request: Request, state, events: list[FeedbackEvent], tenant_id: str):
        unknown = [e.track_id for e in events if e.track_id not in state.engine.songs]
        if unknown:
            raise HTTPException(404, f'Unknown track id {unknown[0]}')
        db = feedback_store()
        for event in events:
            db.add(tenant_id, event.session_id, event.event, event.track_id, event.strategy)
            FEEDBACK.labels(event.event, tenant_id).inc()

    @router.post('/v1/feedback', status_code=202)
    @limiter.limit(settings.rate_limit)
    def feedback(request: Request, body: FeedbackEvent, state=Depends(music), x_tenant_id: str | None = Header(None)):
        """Record one like/skip/play/save. Used by the web app and the widget."""
        record(request, state, [body], x_tenant_id or 'default')
        return {'accepted': True}

    @router.post('/v1/events', status_code=202, dependencies=[Depends(require_admin)])
    def events_webhook(request: Request, body: FeedbackBatch, state=Depends(music), x_tenant_id: str | None = Header(None)):
        """Server-to-server webhook: a customer's backend posts up to 100 events at once."""
        record(request, state, body.events, x_tenant_id or 'default')
        return {'accepted': len(body.events)}

    @router.get('/v1/admin/feedback/summary', dependencies=[Depends(require_admin)])
    def feedback_summary(x_tenant_id: str | None = Header(None)):
        return feedback_store().summary(x_tenant_id)

    @router.get('/v1/tenant', response_model=TenantInfo)
    def tenant_info(request: Request, state=Depends(music)):
        tenant = getattr(request.state, 'tenant', None)
        if tenant is None:
            return {'id': 'default', 'display_name': 'Sonora', 'default_strategy': 'hybrid',
                    'allowed_strategies': list(state.registry.strategies), 'branding': {'name': 'Sonora', 'primary_color': '#7555c5'}}
        return {'id': tenant.id, 'display_name': tenant.display_name or tenant.id, 'default_strategy': tenant.default_strategy,
                'allowed_strategies': tenant.allowed_strategies or list(state.registry.strategies),
                'branding': tenant.branding.model_dump()}

    @router.get('/widget.js', include_in_schema=False)
    def widget():
        return FileResponse(STATIC / 'widget.js', media_type='application/javascript',
                            headers={'cache-control': 'public, max-age=3600'})

    return router
