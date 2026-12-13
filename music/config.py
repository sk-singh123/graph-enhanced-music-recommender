"""Runtime settings read from environment variables (12-factor style)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field


def _list(value: str | None, default: list[str]) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()] if value else default


class Settings(BaseModel):
    bundle_dir: Path = Field(default=Path('bundle'))
    tenants_dir: Path = Field(default=Path('tenants'))
    cors_origins: list[str] = Field(default_factory=lambda: ['http://localhost:3000', 'http://127.0.0.1:3000', 'http://localhost:3001', 'http://127.0.0.1:3001'])
    rate_limit: str = '120/minute'
    recommend_rate_limit: str = '60/minute'
    admin_api_key: str | None = None
    database_url: str = 'sqlite:///feedback.sqlite'
    log_level: str = 'INFO'
    # AI features: everything degrades to deterministic behaviour without a key.
    llm_provider: str = 'none'          # none | anthropic | openai | mock
    llm_model: str = ''
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_daily_budget_usd: float = 1.0
    neo4j_uri: str | None = None
    neo4j_user: str = 'neo4j'
    neo4j_password: str | None = None
    sentry_dsn: str | None = None
    otel_endpoint: str | None = None

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ.get
        return cls(
            bundle_dir=Path(env('MUSIC_BUNDLE_DIR', 'bundle')),
            tenants_dir=Path(env('MUSIC_TENANTS_DIR', 'tenants')),
            cors_origins=_list(env('MUSIC_CORS_ORIGINS'), ['http://localhost:3000', 'http://127.0.0.1:3000', 'http://localhost:3001', 'http://127.0.0.1:3001']),
            rate_limit=env('MUSIC_RATE_LIMIT', '120/minute'),
            recommend_rate_limit=env('MUSIC_RECOMMEND_RATE_LIMIT', '60/minute'),
            admin_api_key=env('MUSIC_ADMIN_API_KEY') or None,
            database_url=env('DATABASE_URL', 'sqlite:///feedback.sqlite'),
            log_level=env('MUSIC_LOG_LEVEL', 'INFO'),
            llm_provider=env('LLM_PROVIDER', 'none'),
            llm_model=env('LLM_MODEL', ''),
            llm_api_key=env('LLM_API_KEY') or None,
            llm_base_url=env('LLM_BASE_URL') or None,
            llm_daily_budget_usd=float(env('LLM_DAILY_BUDGET_USD', '1.0')),
            neo4j_uri=env('NEO4J_URI') or None,
            neo4j_user=env('NEO4J_USER', 'neo4j'),
            neo4j_password=env('NEO4J_PASSWORD') or None,
            sentry_dsn=env('SENTRY_DSN') or None,
            otel_endpoint=env('OTEL_EXPORTER_OTLP_ENDPOINT') or None,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
