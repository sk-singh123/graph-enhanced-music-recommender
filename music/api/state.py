"""Process-wide serving state: one immutable engine and its strategies."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from music.config import Settings
from music.serving.fast_engine import FastHybridEngine
from music.serving.strategies import CoListenStrategy, HybridStrategy, PopularityStrategy, Registry

log = logging.getLogger('music.api')


@dataclass
class AppState:
    settings: Settings
    engine: FastHybridEngine
    registry: Registry
    manifest: dict
    listeners: np.ndarray
    started_at: float = field(default_factory=time.time)
    load_seconds: float = 0.0
    extras: dict = field(default_factory=dict)

    @classmethod
    def load(cls, settings: Settings) -> AppState:
        started = time.perf_counter()
        bundle = Path(settings.bundle_dir)
        if not (bundle / 'manifest.json').exists():
            raise FileNotFoundError(f'No serving bundle at {bundle}. Run `music bundle` (or `music onboard`) first.')
        manifest = json.loads((bundle / 'manifest.json').read_text())
        engine = FastHybridEngine(bundle)
        popularity = np.load(bundle / 'popularity.npz')
        listeners = popularity['listeners']
        registry = Registry()
        registry.add(HybridStrategy())
        registry.add(CoListenStrategy())
        registry.add(PopularityStrategy(listeners))
        state = cls(settings=settings, engine=engine, registry=registry, manifest=manifest, listeners=listeners)
        try:  # Trained models are optional; the API works without them.
            from music.models.serving import register_models
            register_models(state)
        except (FileNotFoundError, ModuleNotFoundError) as exc:
            log.info('Optional models not loaded: %s', exc)
        try:
            from music.ai.search import SemanticIndex
            state.extras['semantic'] = SemanticIndex.load(bundle, engine)
        except (FileNotFoundError, ModuleNotFoundError) as exc:
            log.info('Semantic index not loaded: %s', exc)
        from music.api.routes_ai import ensure_ai
        ensure_ai(state)  # parser + optional LLM re-rank strategy
        state.load_seconds = time.perf_counter() - started
        log.info('Serving state ready', extra={'songs': len(engine.songs), 'strategies': list(registry.strategies),
                                               'load_seconds': round(state.load_seconds, 2)})
        return state
