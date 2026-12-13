"""Tenant configuration: one YAML file per customer in ``tenants/``.

A tenant can share the default catalogue with its own product rules, or point
at its own bundle (an isolated catalogue built with ``music onboard``).
Requests choose a tenant with the ``X-Tenant-ID`` header.
"""
from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

TENANT_ID = re.compile(r'^[a-z0-9][a-z0-9\-]{1,40}$')


class Branding(BaseModel):
    name: str = 'Sonora'
    primary_color: str = Field('#7555c5', pattern=r'^#[0-9a-fA-F]{6}$')


class TenantConfig(BaseModel):
    id: str
    display_name: str = ''
    bundle_dir: Path | None = Field(None, description='Isolated catalogue; omit to share the default bundle')
    default_strategy: str = 'hybrid'
    allowed_strategies: list[str] = Field(default_factory=list, description='Empty means all strategies')
    variety: float = Field(.3, ge=0, le=1)
    balance: float = Field(.35, ge=0, le=1)
    max_per_artist: int = Field(0, ge=0, le=10)
    default_activity: Literal['Any', 'Calm', 'Workout', 'Upbeat'] = 'Any'
    exclude_tags: list[str] = Field(default_factory=list, description='Never recommend songs with these tags')
    branding: Branding = Field(default_factory=Branding)

    @field_validator('id')
    @classmethod
    def valid_id(cls, value: str) -> str:
        if not TENANT_ID.fullmatch(value):
            raise ValueError('Tenant ids use lowercase letters, digits and hyphens (2–41 characters).')
        return value


class TenantRegistry:
    def __init__(self, configs: dict[str, TenantConfig]):
        self.configs = configs
        self.states: dict[str, object] = {}
        self.lock = threading.Lock()

    @classmethod
    def load(cls, folder: Path) -> TenantRegistry:
        configs = {}
        if Path(folder).exists():
            for path in sorted(Path(folder).glob('*.y*ml')):
                data = yaml.safe_load(path.read_text()) or {}
                data.setdefault('id', path.stem)
                config = TenantConfig(**data)
                if config.bundle_dir is not None and not config.bundle_dir.is_absolute():
                    config.bundle_dir = (Path(folder).parent / config.bundle_dir).resolve()
                configs[config.id] = config
        return cls(configs)

    def get(self, tenant_id: str) -> TenantConfig | None:
        return self.configs.get(tenant_id)

    def state_for(self, config: TenantConfig, default_state, settings):
        """Shared catalogue → default state; own bundle → a lazily loaded isolated state."""
        if config.bundle_dir is None:
            return default_state
        with self.lock:
            if config.id not in self.states:
                from music.api.state import AppState
                self.states[config.id] = AppState.load(settings.model_copy(update={'bundle_dir': config.bundle_dir}))
            return self.states[config.id]
