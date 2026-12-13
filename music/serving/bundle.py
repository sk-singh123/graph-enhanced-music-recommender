"""Compact, versioned serving bundle.

The 612 MB SQLite catalog is convenient for exploration but too large and too
slow for a free-tier web service. A bundle is a directory with:

- ``songs.jsonl.gz``   cleaned song records, identical to the catalog's JSON bodies
- ``neighbors.npz``    co-listening neighbours as CSR arrays over song positions,
                       each row sorted by (score desc, target id asc) — the same
                       order the SQL window query used, so "top 30" is a slice
- ``popularity.npz``   listener counts aligned to song positions
- ``manifest.json``    sizes, training fingerprint and a content hash

Model files (ALS factors, text embeddings) are added by their own builders and
listed in the manifest.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sqlite3
import time
from pathlib import Path

import numpy as np

BUNDLE_VERSION = 1


def _hash_files(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.name.encode())
        with path.open('rb') as stream:
            while chunk := stream.read(1 << 20):
                digest.update(chunk)
    return digest.hexdigest()


def build_bundle(catalog_path: str | Path, destination: str | Path) -> dict:
    """Export the serving catalog into a compact in-memory-friendly bundle."""
    started = time.perf_counter()
    catalog_path, destination = Path(catalog_path), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(f'file:{catalog_path.resolve().as_posix()}?mode=ro', uri=True)
    try:
        rows = db.execute('SELECT id, body FROM songs ORDER BY id').fetchall()
        ids = [row[0] for row in rows]
        position = {key: i for i, key in enumerate(ids)}
        with gzip.open(destination / 'songs.jsonl.gz', 'wt', encoding='utf-8', compresslevel=6) as stream:
            for _, body in rows:
                stream.write(body + '\n')
        # Neighbour rows: sort once here so serving never re-ranks.
        sources, targets, scores = [], [], []
        query = 'SELECT source, target, score FROM neighbors ORDER BY source, score DESC, target'
        for source, target, score in db.execute(query):
            if source in position and target in position:
                sources.append(position[source]); targets.append(position[target]); scores.append(score)
        sources_a = np.asarray(sources, dtype=np.int64)
        indptr = np.zeros(len(ids) + 1, dtype=np.int64)
        np.add.at(indptr, sources_a + 1, 1)
        indptr = np.cumsum(indptr)
        np.savez_compressed(destination / 'neighbors.npz', indptr=indptr,
                            targets=np.asarray(targets, dtype=np.int32), scores=np.asarray(scores, dtype=np.float64))
        listeners = np.zeros(len(ids), dtype=np.int64)
        plays = np.zeros(len(ids), dtype=np.float64)
        for key, count, total in db.execute('SELECT id, listeners, total_plays FROM popularity'):
            if key in position:
                listeners[position[key]] = count; plays[position[key]] = total or 0
        np.savez_compressed(destination / 'popularity.npz', listeners=listeners, total_plays=plays)
        fingerprint = db.execute("SELECT value FROM metadata WHERE key='training_fingerprint'").fetchone()
    finally:
        db.close()
    files = [destination / name for name in ('songs.jsonl.gz', 'neighbors.npz', 'popularity.npz')]
    manifest = {
        'bundle_version': BUNDLE_VERSION,
        'songs': len(ids),
        'neighbor_rows': len(targets),
        'training_fingerprint': fingerprint[0] if fingerprint else None,
        'core_hash': _hash_files(files),
        'files': {path.name: path.stat().st_size for path in files},
        'models': {},
        'build_seconds': round(time.perf_counter() - started, 2),
    }
    update_manifest(destination, manifest)
    return manifest


def update_manifest(destination: str | Path, changes: dict) -> dict:
    path = Path(destination) / 'manifest.json'
    manifest = json.loads(path.read_text()) if path.exists() else {}
    for key, value in changes.items():
        if key == 'models' and isinstance(value, dict):
            manifest.setdefault('models', {}).update(value)
        else:
            manifest[key] = value
    manifest['total_bytes'] = sum(p.stat().st_size for p in Path(destination).rglob('*') if p.is_file() and p.name != 'manifest.json')
    path.write_text(json.dumps(manifest, indent=2))
    return manifest


def load_songs(bundle: str | Path) -> dict[str, dict]:
    songs: dict[str, dict] = {}
    with gzip.open(Path(bundle) / 'songs.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            song = json.loads(line)
            songs[song['track_id']] = song
    return songs


def load_neighbors(bundle: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(Path(bundle) / 'neighbors.npz')
    return data['indptr'], data['targets'], data['scores']
