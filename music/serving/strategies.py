"""Pluggable ranking strategies behind one interface.

Every strategy turns a basket of seed songs into a ranked candidate list. A
shared ``select`` step then applies the same product rules to all of them:
exclusions, duplicate recordings, activity filters, per-artist limits, a time
budget and MMR variety. That keeps comparisons fair and the API uniform.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np

from music.engine import identity, matches_activity, normalized
from music.scoring import content


@dataclass(frozen=True)
class RankRequest:
    seeds: tuple[str, ...]
    liked: tuple[str, ...] = ()
    disliked: tuple[str, ...] = ()
    seen: tuple[str, ...] = ()
    count: int = 10
    variety: float = .3
    balance: float = .35
    max_per_artist: int = 0
    activity: str = 'Any'
    target_minutes: float = 0
    exclude_explicit_tags: tuple[str, ...] = field(default=())

    @property
    def basket(self) -> tuple[str, ...]:
        return tuple(sorted((set(self.seeds) | set(self.liked)) - set(self.disliked)))


Ranked = list[tuple[float, str, dict]]  # (score, track_id, signals)


def select(engine, ranked: Iterable[tuple[float, str, dict]], request: RankRequest, explain: Callable[[str, dict], str],
           pool: int = 200) -> list[dict]:
    """Apply product rules and MMR variety to any ranked candidate list."""
    basket = request.basket
    excluded = set(basket) | set(request.disliked) | set(request.seen)
    excluded_songs = [engine.songs[k] for k in excluded if k in engine.songs]
    identities = {identity(s) for s in excluded_songs}
    spotify = {s['spotify_id'] for s in excluded_songs if s.get('spotify_id')}
    blocked_tags = set(request.exclude_explicit_tags)
    candidates = []
    for score, key, signals in ranked:
        song = engine.songs.get(key)
        if song is None or key in excluded or identity(song) in identities or song.get('spotify_id') in spotify:
            continue
        if not matches_activity(song, request.activity) or (blocked_tags and blocked_tags & set(song.get('tags', []))):
            continue
        if score > 0 and math.isfinite(score):
            candidates.append((score, key, signals))
        if len(candidates) >= pool:
            break
    remaining_ms = int(request.target_minutes * 60000)
    selected: list[dict] = []
    artists: Counter = Counter()
    redundancy: dict[str, float] = {}
    top = max((c[0] for c in candidates), default=1) or 1
    while candidates and len(selected) < request.count:
        best = None
        for score, key, signals in candidates:
            song = engine.songs[key]
            if request.target_minutes and (not song.get('duration_ms') or song['duration_ms'] > remaining_ms):
                continue
            artist = normalized(song['artist'])
            if identity(song) in identities or song.get('spotify_id') in spotify or \
                    (request.max_per_artist and artists[artist] >= request.max_per_artist):
                continue
            if selected:
                redundancy[key] = max(redundancy.get(key, 0), content(song, selected[-1]['song']) or 0)
            relevance = score / top
            mmr = (1 - request.variety) * relevance - request.variety * redundancy.get(key, 0)
            choice = (mmr, score, key, signals)
            if best is None or choice[:2] > best[:2]:
                best = choice
        if best is None:
            break
        _, score, key, signals = best
        song = engine.songs[key]
        selected.append({'song': song, 'score': float(score), 'signals': signals, 'weights': {},
                         'explanation': explain(key, signals)})
        identities.add(identity(song))
        if song.get('spotify_id'):
            spotify.add(song['spotify_id'])
        artists[normalized(song['artist'])] += 1
        if request.target_minutes:
            remaining_ms -= song['duration_ms']
        candidates = [c for c in candidates if c[1] != key]
    return selected


class Strategy:
    name = 'base'
    description = ''

    def recommend(self, engine, request: RankRequest) -> list[dict]:
        raise NotImplementedError


class HybridStrategy(Strategy):
    name = 'hybrid'
    description = 'Audio + tags, co-listening and personalised PageRank, calibrated and diversified with MMR.'

    def recommend(self, engine, request):
        return engine.recommend(list(request.seeds), count=request.count, balance=request.balance, variety=request.variety,
                                max_per_artist=request.max_per_artist, liked=request.liked, disliked=request.disliked,
                                seen=request.seen, activity=request.activity, target_minutes=request.target_minutes)


class CoListenStrategy(Strategy):
    name = 'colisten'
    description = 'Item-to-item co-listening (cosine of shared listeners). The strongest simple baseline.'

    def recommend(self, engine, request):
        basket = request.basket
        totals: Counter = Counter()
        for seed in basket:
            for key, value in engine.neighbors(seed):
                totals[key] += value / len(basket)
        ranked = sorted(((v, k, {'listening': v}) for k, v in totals.items()), key=lambda r: (-r[0], r[1]))
        return select(engine, ranked, request, lambda k, s: 'Listeners of your songs also played this.')


class PopularityStrategy(Strategy):
    name = 'popularity'
    description = 'Most-listened songs in the training data; a non-personalised floor.'

    def __init__(self, listeners: np.ndarray):
        order = np.argsort(-listeners, kind='stable')
        self.ranked = [(float(listeners[i]), int(i)) for i in order[:2000] if listeners[i] > 0]

    def recommend(self, engine, request):
        ranked = [(score, engine.id_list[i], {'popularity': score}) for score, i in self.ranked]
        return select(engine, ranked, request, lambda k, s: f"Popular with {int(s['popularity']):,} training listeners.")


class ScoreVectorStrategy(Strategy):
    """Adapter for models that score every song from a seed basket (ALS, EASE, LTR...)."""

    def __init__(self, name: str, description: str, scorer: Callable[[list[int]], np.ndarray], explanation: str, depth: int = 500):
        self.name, self.description, self.scorer, self.explanation, self.depth = name, description, scorer, explanation, depth

    def recommend(self, engine, request):
        positions = [engine.index.positions[k] for k in request.basket if k in engine.index.positions]
        if not positions:
            return []
        scores = np.asarray(self.scorer(positions), dtype=float)
        scores[positions] = -np.inf
        finite = np.flatnonzero(np.isfinite(scores))
        take = min(self.depth, len(finite))
        if take == 0:
            return []
        top = finite[np.argpartition(-scores[finite], take - 1)[:take]]
        top = top[np.lexsort((top, -scores[top]))]
        low = float(np.min(scores[top]))
        # Shift so every candidate is positive; ``select`` drops non-positive scores.
        ranked = [(float(scores[i] - low + 1e-9), engine.id_list[i], {self.name: float(scores[i])}) for i in top]
        return select(engine, ranked, request, lambda k, s: self.explanation)


class Registry:
    def __init__(self):
        self.strategies: dict[str, Strategy] = {}

    def add(self, strategy: Strategy) -> None:
        self.strategies[strategy.name] = strategy

    def get(self, name: str) -> Strategy:
        if name not in self.strategies:
            raise KeyError(name)
        return self.strategies[name]

    def describe(self) -> list[dict]:
        return [{'name': s.name, 'description': s.description} for s in self.strategies.values()]
