"""Structured logs, request IDs, Prometheus metrics and optional tracing/Sentry."""
from __future__ import annotations

import json
import logging
import time
import uuid
from contextvars import ContextVar

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

request_id_var: ContextVar[str | None] = ContextVar('request_id', default=None)

REGISTRY = CollectorRegistry()
HTTP_REQUESTS = Counter('http_requests_total', 'HTTP requests', ['method', 'route', 'status'], registry=REGISTRY)
HTTP_LATENCY = Histogram('http_request_duration_seconds', 'HTTP latency', ['method', 'route'], registry=REGISTRY,
                         buckets=(.005, .01, .025, .05, .075, .1, .15, .25, .5, 1, 2.5, 5))
RECOMMENDATIONS = Counter('recommendations_total', 'Recommendation lists served', ['strategy'], registry=REGISTRY)
RECOMMENDATION_LATENCY = Histogram('recommendation_duration_seconds', 'Ranking latency', ['strategy'], registry=REGISTRY,
                                   buckets=(.005, .01, .025, .05, .075, .1, .15, .25, .5, 1, 2.5))
CACHE_HITS = Gauge('evidence_cache_hits', 'Hybrid evidence cache hits since start', registry=REGISTRY)
CACHE_MISSES = Gauge('evidence_cache_misses', 'Hybrid evidence cache misses since start', registry=REGISTRY)
LLM_SPEND = Counter('llm_spend_usd_total', 'Estimated LLM spend in USD', ['provider'], registry=REGISTRY)
LLM_CALLS = Counter('llm_calls_total', 'LLM calls', ['provider', 'outcome'], registry=REGISTRY)
FEEDBACK = Counter('feedback_events_total', 'Feedback events ingested', ['event', 'tenant'], registry=REGISTRY)


class JsonFormatter(logging.Formatter):
    RESERVED = set(vars(logging.makeLogRecord({})))

    def format(self, record: logging.LogRecord) -> str:
        payload = {'ts': round(record.created, 3), 'level': record.levelname, 'logger': record.name, 'message': record.getMessage()}
        if (rid := request_id_var.get()) is not None:
            payload['request_id'] = rid
        payload.update({k: v for k, v in vars(record).items() if k not in self.RESERVED and not k.startswith('_')})
        if record.exc_info:
            payload['exception'] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = 'INFO') -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger('music')
    root.handlers = [handler]
    root.setLevel(level)
    root.propagate = False


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach a request ID, time the request and record metrics + an access log line."""

    async def dispatch(self, request: Request, call_next):
        rid = request.headers.get('x-request-id') or uuid.uuid4().hex[:16]
        token = request_id_var.set(rid)
        request.state.request_id = rid
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers['x-request-id'] = rid
            return response
        finally:
            elapsed = time.perf_counter() - started
            route = request.scope.get('route')
            path = getattr(route, 'path', 'unmatched')
            HTTP_REQUESTS.labels(request.method, path, str(status)).inc()
            HTTP_LATENCY.labels(request.method, path).observe(elapsed)
            logging.getLogger('music.access').info('request', extra={'method': request.method, 'path': path, 'status': status,
                                                                      'duration_ms': round(elapsed * 1000, 2)})
            request_id_var.reset(token)


def metrics_response(engine=None) -> Response:
    if engine is not None:
        info = engine.evidence.cache_info()
        CACHE_HITS.set(info.hits); CACHE_MISSES.set(info.misses)
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)


def init_tracing(app, settings) -> list[str]:
    """Enable Sentry and OpenTelemetry only when configured; never required."""
    enabled = []
    if settings.sentry_dsn:
        try:
            import sentry_sdk
            sentry_sdk.init(dsn=settings.sentry_dsn, traces_sample_rate=0.1, send_default_pii=False)
            enabled.append('sentry')
        except ImportError:
            logging.getLogger('music').warning('SENTRY_DSN set but sentry-sdk is not installed')
    if settings.otel_endpoint:
        try:
            from opentelemetry import trace
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
            provider = TracerProvider(resource=Resource.create({'service.name': 'music-recommender-api'}))
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.otel_endpoint)))
            trace.set_tracer_provider(provider)
            FastAPIInstrumentor.instrument_app(app)
            enabled.append('otel')
        except ImportError:
            logging.getLogger('music').warning('OTEL endpoint set but OpenTelemetry packages are not installed')
    return enabled
