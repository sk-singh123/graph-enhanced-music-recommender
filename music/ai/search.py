"""Semantic search over the catalogue: "sad acoustic songs for a rainy evening".

Two parts, both explainable:

1. **Text embeddings.** Each song is described by its tags, genres, artist and
   title. Descriptions are TF-IDF weighted and projected to 96 dimensions with a
   truncated SVD (latent semantic analysis). Words that co-occur in tags end up
   close together, so "melancholy" also finds songs tagged "sad". The embeddings
   are built locally from catalogue text: no external model download is needed.
   ``EMBEDDING_BACKEND=sentence-transformers`` swaps in a neural encoder where
   that model can be downloaded.
2. **Mood lexicon.** Words with an audio meaning (calm, energetic, sad, happy,
   acoustic, dance, slow, fast) also become soft targets on audio features.

``eval/semantic_queries.jsonl`` holds 50 queries with relevance rules written
by hand; ``scripts/eval_semantic.py`` scores this index against a keyword
baseline.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds

TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
STOP = {'the', 'a', 'an', 'and', 'or', 'of', 'for', 'to', 'in', 'on', 'with', 'me', 'my', 'some', 'songs', 'song', 'music',
        'tracks', 'track', 'playlist', 'like', 'that', 'is', 'are', 'i', 'want', 'give', 'play', 'something', 'by', 'from'}

# word -> (feature, target value, weight). Targets are on the catalogue's 0–1 scales.
MOOD_LEXICON: dict[str, list[tuple[str, float, float]]] = {
    'calm': [('energy', .2, 1.)], 'relaxing': [('energy', .2, 1.)], 'chill': [('energy', .3, .7)], 'mellow': [('energy', .3, .7)],
    'peaceful': [('energy', .15, 1.)], 'sleep': [('energy', .1, 1.)], 'focus': [('energy', .3, .5), ('speech', 0, 0)],
    'energetic': [('energy', .9, 1.)], 'workout': [('energy', .9, 1.), ('tempo', .55, .5)], 'run': [('energy', .85, .8), ('tempo', .6, .6)],
    'running': [('energy', .85, .8), ('tempo', .6, .6)], 'party': [('energy', .85, .7), ('danceability', .8, .8)],
    'sad': [('valence', .15, 1.)], 'melancholy': [('valence', .15, 1.)], 'melancholic': [('valence', .15, 1.)],
    'rainy': [('valence', .3, .5), ('energy', .35, .4)], 'dark': [('valence', .2, .6)],
    'happy': [('valence', .85, 1.)], 'upbeat': [('valence', .8, .8), ('energy', .7, .5)], 'cheerful': [('valence', .85, 1.)],
    'sunny': [('valence', .8, .7)], 'acoustic': [('acousticness', .9, 1.)], 'unplugged': [('acousticness', .9, 1.)],
    'electronic': [('acousticness', .05, .6)], 'dance': [('danceability', .85, 1.)], 'danceable': [('danceability', .85, 1.)],
    'slow': [('tempo', .35, .7)], 'fast': [('tempo', .65, .7)], 'loud': [('loudness', .9, .6)], 'quiet': [('loudness', .6, .6)],
}
AUDIO_FEATURES = ('danceability', 'energy', 'acousticness', 'valence', 'tempo', 'loudness')


ALIASES = {'synth': 'synthpop', 'hiphop': 'hip', 'dnb': 'drum', 'unplugged': 'acoustic', 'chilled': 'chill', 'nineties': '90s',
           'eighties': '80s', 'seventies': '70s', 'sixties': '60s'}


def _stem(token: str) -> str:
    # Light plural folding: covers→cover, vocalists→vocalist; keeps "80s", "bass", "blues".
    if len(token) > 4 and token.endswith('s') and not token.endswith(('ss', 'us')) and not token[0].isdigit() and token != 'blues':  # noqa: S105
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    tokens = []
    for raw in TOKEN.findall((text or '').lower().replace('_', ' ')):
        if raw in STOP:
            continue
        tokens.append(_stem(raw))
        if raw in ALIASES:
            tokens.append(ALIASES[raw])
    return tokens


def describe(song: dict) -> str:
    # Tags and genres carry meaning; repeat them so they outweigh title words.
    tags = ' '.join(song.get('tags', [])) + ' ' + ' '.join(song.get('genres', []))
    return f"{tags} {tags} {song.get('artist', '')} {song.get('name', '')}"


@dataclass
class QueryUnderstanding:
    tokens: list[str]
    audio_targets: dict[str, tuple[float, float]] = field(default_factory=dict)  # feature -> (target, weight)

    @classmethod
    def parse(cls, query: str) -> QueryUnderstanding:
        tokens = tokenize(query)
        targets: dict[str, list[tuple[float, float]]] = {}
        for token in tokens:
            for feature, value, weight in MOOD_LEXICON.get(token, []):
                if feature in AUDIO_FEATURES and weight > 0:
                    targets.setdefault(feature, []).append((value, weight))
        merged = {f: (float(np.average([v for v, _ in vals], weights=[w for _, w in vals])), max(w for _, w in vals))
                  for f, vals in targets.items()}
        return cls(tokens, merged)


class SemanticIndex:
    def __init__(self, ids: list[str], vectors: np.ndarray, vocabulary: dict[str, int], idf: np.ndarray,
                 components: np.ndarray, features: np.ndarray, engine=None):
        self.ids, self.vectors, self.vocabulary, self.idf = ids, vectors, vocabulary, idf
        self.components, self.features, self.engine = components, features, engine
        self.position = {k: i for i, k in enumerate(ids)}

    # ----------------------------------------------------------------- build
    @classmethod
    def build(cls, songs: dict[str, dict], dimensions: int = 96, min_df: int = 3) -> SemanticIndex:
        ids = list(songs)
        docs = [Counter(tokenize(describe(songs[k]))) for k in ids]
        df = Counter(t for d in docs for t in d)
        vocabulary = {t: i for i, t in enumerate(sorted(t for t, c in df.items() if c >= min_df))}
        idf = np.zeros(len(vocabulary), dtype=np.float32)
        for token, index in vocabulary.items():
            idf[index] = math.log((1 + len(docs)) / (1 + df[token])) + 1
        rows, cols, vals = [], [], []
        for row, doc in enumerate(docs):
            for token, count in doc.items():
                if token in vocabulary:
                    rows.append(row); cols.append(vocabulary[token]); vals.append((1 + math.log(count)) * idf[vocabulary[token]])
        X = sparse.csr_matrix((vals, (rows, cols)), shape=(len(docs), len(vocabulary)), dtype=np.float32)
        norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel()); norms[norms == 0] = 1
        X = sparse.diags(1 / norms) @ X
        k = min(dimensions, min(X.shape) - 1)
        _, _, vt = svds(X, k=k, random_state=0)
        components = vt[::-1].astype(np.float32)          # k × vocab
        vectors = np.asarray(X @ components.T, dtype=np.float32)
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
        features = np.asarray([[songs[k].get(f) if songs[k].get(f) is not None else np.nan for f in AUDIO_FEATURES] for k in ids],
                              dtype=np.float32)
        return cls(ids, vectors, vocabulary, idf, components, features)

    def save(self, bundle: Path) -> dict:
        path = Path(bundle) / 'models'
        path.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path / 'semantic.npz', vectors=self.vectors.astype(np.float16), idf=self.idf, components=self.components)
        (path / 'semantic_vocabulary.json').write_text(json.dumps(self.vocabulary))
        return {'file': 'models/semantic.npz', 'dimensions': int(self.vectors.shape[1]), 'vocabulary': len(self.vocabulary)}

    @classmethod
    def load(cls, bundle: Path, engine) -> SemanticIndex:
        path = Path(bundle) / 'models' / 'semantic.npz'
        if not path.exists():
            raise FileNotFoundError(path)
        data = np.load(path)
        vocabulary = json.loads((Path(bundle) / 'models' / 'semantic_vocabulary.json').read_text())
        ids = engine.id_list
        features = np.asarray([[engine.songs[k].get(f) if engine.songs[k].get(f) is not None else np.nan for f in AUDIO_FEATURES]
                               for k in ids], dtype=np.float32)
        return cls(ids, data['vectors'].astype(np.float32), vocabulary, data['idf'], data['components'], features, engine)

    # ---------------------------------------------------------------- query
    def embed(self, tokens: list[str]) -> np.ndarray | None:
        counts = Counter(t for t in tokens if t in self.vocabulary)
        if not counts:
            return None
        vector = np.zeros(len(self.vocabulary), dtype=np.float32)
        for token, count in counts.items():
            vector[self.vocabulary[token]] = (1 + math.log(count)) * self.idf[self.vocabulary[token]]
        dense = self.components @ vector
        norm = np.linalg.norm(dense)
        return dense / norm if norm else None

    def score(self, query: str) -> tuple[np.ndarray, QueryUnderstanding, dict]:
        understanding = QueryUnderstanding.parse(query)
        text = np.zeros(len(self.ids), dtype=np.float32)
        embedded = self.embed(understanding.tokens)
        if embedded is not None:
            text = self.vectors @ embedded
        audio = np.zeros(len(self.ids), dtype=np.float32)
        if understanding.audio_targets:
            total = sum(w for _, w in understanding.audio_targets.values())
            for feature, (target, weight) in understanding.audio_targets.items():
                column = self.features[:, AUDIO_FEATURES.index(feature)]
                closeness = 1 - np.abs(np.nan_to_num(column, nan=.5) - target)
                audio += (weight / total) * closeness
        text_weight = .7 if embedded is not None else 0.0
        audio_weight = .3 if understanding.audio_targets else 0.0
        if text_weight + audio_weight == 0:
            return np.zeros(len(self.ids)), understanding, {'text': 0, 'audio': 0}
        combined = (text_weight * text + audio_weight * audio) / (text_weight + audio_weight)
        return combined, understanding, {'text': text_weight, 'audio': audio_weight}

    def search(self, query: str, limit: int = 20, exclude: set[str] | None = None) -> list[tuple[str, float, dict]]:
        scores, understanding, weights = self.score(query)
        if not np.any(scores):
            return []
        order = np.argsort(-scores)
        results = []
        for index in order:
            key = self.ids[index]
            if exclude and key in exclude:
                continue
            results.append((key, float(scores[index]), {'semantic': float(scores[index]), 'text_weight': weights['text'],
                                                         'audio_weight': weights['audio']}))
            if len(results) >= limit:
                break
        return results


def keyword_search(songs: dict[str, dict], query: str, limit: int = 10) -> list[str]:
    """Baseline: count literal query words present in tags/genres/title/artist."""
    tokens = set(tokenize(query))
    scored = []
    for key, song in songs.items():
        words = set(tokenize(describe(song)))
        hits = len(tokens & words)
        if hits:
            scored.append((-hits, key))
    return [k for _, k in sorted(scored)[:limit]]
