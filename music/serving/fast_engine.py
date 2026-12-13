"""In-memory hybrid engine with the same ranking as ``music.engine``.

``FastHybridEngine`` subclasses the original engine and inherits its
``recommend`` (calibration, adaptive weights, filters, MMR) unchanged. It only
replaces the two measured hot spots:

1. Per-request SQLite window queries for neighbour edges → precomputed CSR rows
   that are already sorted, so "top 30 per source" is an array slice.
2. A Python loop computing tag Jaccard over 50k songs per seed → one sparse
   matrix-vector product.

``tests/test_fast_engine.py`` checks that both engines return the same songs in
the same order.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import sparse

from music.data import FEATURES
from music.engine import RecommendationEngine, normalized, percentile_scores, personalized_pagerank
from music.serving.bundle import load_neighbors, load_songs


class FastContentIndex:
    """Vectorised audio + tag similarity with the original arithmetic."""

    def __init__(self, songs):
        songs = list(songs)
        self.ids = np.asarray([s['track_id'] for s in songs])
        self.positions = {key: i for i, key in enumerate(self.ids.tolist())}
        self.values = np.asarray([[s.get(k) if s.get(k) is not None else np.nan for k in FEATURES] for s in songs],
                                 dtype=float).reshape((-1, len(FEATURES)))
        self.finite = np.isfinite(self.values)
        self.finite_count = self.finite.sum(axis=1)
        self.values_filled = np.nan_to_num(self.values)
        vocabulary: dict[str, int] = {}
        rows, cols = [], []
        for i, song in enumerate(songs):
            for tag in set(song.get('tags', [])):
                rows.append(i); cols.append(vocabulary.setdefault(tag, len(vocabulary)))
        self.vocabulary = vocabulary
        self.tag_matrix = sparse.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)),
                                            shape=(len(songs), max(len(vocabulary), 1)))
        self.tag_sizes = np.asarray(self.tag_matrix.sum(axis=1)).ravel().astype(np.int64)

    def scores(self, seed):
        values = np.asarray([seed.get(k) if seed.get(k) is not None else np.nan for k in FEATURES])
        seed_finite = np.isfinite(values)
        if seed_finite.all():  # common case: reuse the precomputed mask
            shared, count = self.finite, self.finite_count
        else:
            shared = self.finite & seed_finite
            count = shared.sum(axis=1)
        squared = np.where(shared, self.values_filled - np.nan_to_num(values), 0) ** 2
        audio = 1 - np.sqrt(squared.sum(axis=1) / np.maximum(count, 1))
        numerator = np.where(count > 0, .8 * audio, 0)
        denominator = np.where(count > 0, .8, 0)
        tags = set(seed.get('tags', []))
        if tags:
            columns = [self.vocabulary[t] for t in tags if t in self.vocabulary]
            seed_vector = np.zeros(self.tag_matrix.shape[1], dtype=np.int32)
            seed_vector[columns] = 1
            intersection = self.tag_matrix @ seed_vector
            union = self.tag_sizes + len(tags) - intersection
            present = self.tag_sizes > 0
            overlap = np.divide(intersection, union, out=np.zeros(len(self.ids)), where=present)
            numerator = numerator + .2 * overlap
            denominator = denominator + .2 * present
        return np.divide(numerator, denominator, out=np.full(len(self.ids), np.nan), where=denominator > 0)


class FastHybridEngine(RecommendationEngine):
    """Serves the hybrid ranker from a bundle directory, fully in memory."""

    def __init__(self, bundle):
        self.path = Path(bundle)
        self.songs = load_songs(bundle)
        self.index = FastContentIndex(self.songs.values())
        self.search_entries = [(song, normalized(song['name']), normalized(song['artist'])) for song in self.songs.values()]
        self.indptr, self.targets, self.neighbor_scores = load_neighbors(bundle)
        self.id_list = self.index.ids.tolist()

    def search(self, title='', artist='', limit=40):
        """Exact substring first; otherwise typo-tolerant suggestions (rapidfuzz, C speed)."""
        from rapidfuzz import fuzz, process
        title, artist = normalized(title), normalized(artist)
        direct = [song for song, name, performer in self.search_entries if title in name and artist in performer]
        if direct:
            return sorted(direct, key=lambda s: (s['name'], s['artist'], s['track_id']))[:limit], False
        if not hasattr(self, '_names'):
            self._names = [name for _, name, _ in self.search_entries]
            self._artists = [performer for _, _, performer in self.search_entries]
        if title:
            hits = process.extract(title, self._names, scorer=fuzz.ratio, score_cutoff=60, limit=None)
            pool = [(score / 100, index) for _, score, index in hits]
        else:
            pool = [(1.0, i) for i in range(len(self._names))]
        ranked = []
        for title_score, index in pool:
            artist_score = fuzz.ratio(artist, self._artists[index]) / 100 if artist else 1
            if artist_score >= .6:
                ranked.append((title_score + artist_score, self.search_entries[index][0]['track_id']))
        return [self.songs[key] for _, key in sorted(ranked, key=lambda r: (-r[0], r[1]))[:limit]], True

    def similarity_many(self, reference, keys):
        """Vectorised ``scoring.content`` with identical arithmetic (see test)."""
        if not keys:
            return {}
        index = self.index
        positions = np.fromiter((index.positions[k] for k in keys), dtype=np.int64, count=len(keys))
        values = index.values[positions]
        ref = np.asarray([reference.get(k) if reference.get(k) is not None else np.nan for k in FEATURES])
        common = np.isfinite(values) & np.isfinite(ref)
        count = common.sum(axis=1)
        squared = np.where(common, (values - ref) ** 2, 0.0).sum(axis=1)
        has_audio = count > 0
        audio = np.where(has_audio, 1 - np.sqrt(squared / np.maximum(count, 1)), 0.0)
        ref_tags = set(reference.get('tags', []))
        sizes = index.tag_sizes[positions]
        has_tags = (sizes > 0) & bool(ref_tags)
        if ref_tags:
            vector = np.zeros(index.tag_matrix.shape[1], dtype=np.int32)
            vector[[index.vocabulary[t] for t in ref_tags if t in index.vocabulary]] = 1
            intersection = index.tag_matrix[positions] @ vector
            tags = np.divide(intersection, sizes + len(ref_tags) - intersection, out=np.zeros(len(keys)), where=has_tags)
        else:
            tags = np.zeros(len(keys))
        both = has_audio & has_tags
        result = np.where(both, (audio * .8 + tags * .2) / 1.0,
                          np.where(has_audio, audio * .8 / .8, np.where(has_tags, tags * .2 / .2, np.nan)))
        return {key: (None if np.isnan(value) else float(value)) for key, value in zip(keys, result.tolist())}

    # --- neighbour access -------------------------------------------------
    def neighbor_slice(self, key):
        position = self.index.positions.get(key)
        if position is None:
            return self.targets[:0], self.neighbor_scores[:0]
        start, end = self.indptr[position], self.indptr[position + 1]
        return self.targets[start:end], self.neighbor_scores[start:end]

    @lru_cache(maxsize=4096)
    def neighbors(self, seed):
        targets, scores = self.neighbor_slice(seed)
        return tuple(zip([self.id_list[t] for t in targets.tolist()], scores.tolist()))

    # --- evidence (same maths as the base class, no SQL) ------------------
    @lru_cache(maxsize=256)
    def evidence(self, seeds):
        n = len(self.songs)
        means, counts = np.zeros(n), np.zeros(n)
        listener = np.zeros(n)
        touched = np.zeros(n, dtype=bool)
        supported = 0
        for seed in seeds:
            scores = self.sound_scores(seed)
            valid = np.isfinite(scores)
            means += np.where(valid, scores, 0)
            counts += valid
            targets, values = self.neighbor_slice(seed)
            supported += bool(len(targets))
            listener[targets] += values / len(seeds)
            touched[targets] = True
        means = np.divide(means, counts, out=np.zeros(len(means)), where=counts > 0)
        take = min(400, len(means))
        threshold = np.partition(means, len(means) - take)[len(means) - take] if take else 0
        candidates = sorted((self.id_list[i] for i in np.flatnonzero(means >= threshold)),
                            key=lambda k: (-means[self.index.positions[k]], k))[:take]
        touched_positions = np.flatnonzero(touched)
        listener_top = sorted((self.id_list[i] for i in touched_positions),
                              key=lambda k: (-listener[self.index.positions[k]], k))[:400]
        nodes = sorted((set(candidates) | set(listener_top) | set(seeds)) & self.songs.keys())
        # Vectorised gather of each node's top-30 neighbours that are also nodes,
        # in the same order the per-node loop produced.
        node_positions = np.fromiter((self.index.positions[k] for k in nodes), dtype=np.int64, count=len(nodes))
        member = np.zeros(n, dtype=bool); member[node_positions] = True
        starts = self.indptr[node_positions]
        lengths = np.minimum(self.indptr[node_positions + 1] - starts, 30)
        owner = np.repeat(np.arange(len(nodes)), lengths)
        offsets = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
        flat = np.repeat(starts, lengths) + offsets
        targets_all = self.targets[flat]
        keep = member[targets_all]
        edges = list(zip([nodes[i] for i in owner[keep].tolist()], [self.id_list[t] for t in targets_all[keep].tolist()],
                         self.neighbor_scores[flat][keep].tolist()))
        groups: dict = {}
        for key in nodes:
            song = self.songs[key]
            labels = [('artist', normalized(song['artist']))] + [('tag', t) for t in song.get('tags', [])]
            for label in labels:
                if label[1]:
                    groups.setdefault(label, []).append(key)
        for members in groups.values():
            for i, key in enumerate(members):
                for offset in range(1, min(len(members), 6)):
                    target = members[(i + offset) % len(members)]
                    edges.extend([(key, target, .05), (target, key, .05)])
        graph = personalized_pagerank(nodes, edges, seeds)
        sound = {key: float(means[self.index.positions[key]]) for key in nodes}
        listeners = {key: float(listener[self.index.positions[key]]) for key in nodes}
        keep = set(nodes) - set(seeds)
        calibrated = [percentile_scores({k: values[k] for k in keep}) for values in (sound, listeners, graph)]
        return calibrated, supported / len(seeds)

    # --- simple co-listening baseline (same as scoring.recommend 'listening') ----
    def colisten(self, seeds, count=10, exclude=()):
        seeds = sorted(set(seeds))
        scores = Counter()
        for seed in seeds:
            for key, value in self.neighbors(seed):
                scores[key] += value
        excluded = set(seeds) | set(exclude)
        seen_spotify = {self.songs[s]['spotify_id'] for s in seeds if s in self.songs and self.songs[s].get('spotify_id')}
        ranked = sorted(((max(0, min(1, v / len(seeds))), k) for k, v in scores.items() if k not in excluded),
                        key=lambda row: (-row[0], row[1]))
        results = []
        for score, key in ranked:
            if score <= 0:
                continue
            song = self.songs[key]
            spotify_id = song.get('spotify_id')
            if spotify_id and spotify_id in seen_spotify:
                continue
            if spotify_id:
                seen_spotify.add(spotify_id)
            results.append({'song': song, 'score': score, 'signals': {'listening': score},
                            'explanation': 'Suggested because of shared listeners in the training records.'})
            if len(results) >= count:
                break
        return results
