"""Onboard a customer's catalogue (and optional listening data) into a serving bundle.

    music onboard --catalog songs.csv --interactions plays.csv --out tenants/acme-bundle --tenant acme

Catalogue CSV columns (header names are case-insensitive):

==============  ========  ==================================================
column          required  meaning
==============  ========  ==================================================
track_id        yes       unique id, letters/digits/_/- (max 64)
name            yes       song title
artist          yes       performer
tags            no        comma- or semicolon-separated descriptors
genre           no        comma-separated genres
duration_ms     no        length in milliseconds
danceability,   no        0–1 audio features (values outside the range are
energy,                   treated as missing)
acousticness,
valence
tempo           no        beats per minute (0–250)
loudness        no        decibels (−60–0)
spotify_id      no        22-character Spotify track id (enables links)
preview_url     no        https preview audio URL
==============  ========  ==================================================

Interactions CSV: ``user_id, track_id[, plays]`` (plays defaults to 1).
Without interactions the tenant gets sound/tag/semantic recommendations only.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse

from music.data import FEATURES, clean_song, number

ID = re.compile(r'^[A-Za-z0-9_\-]{1,64}$')
REQUIRED = ('track_id', 'name', 'artist')


class OnboardingError(ValueError):
    pass


def _read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        sample = stream.read(4096); stream.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=',;\t') if sample else csv.excel
        reader = csv.DictReader(stream, dialect=dialect)
        columns = [c.strip().lower() for c in (reader.fieldnames or [])]
        rows = [{(k or '').strip().lower(): (v or '').strip() for k, v in row.items()} for row in reader]
    return columns, rows


def validate_catalog(path: Path) -> tuple[list[dict], dict]:
    columns, rows = _read_csv(path)
    missing = [c for c in REQUIRED if c not in columns]
    if missing:
        raise OnboardingError(f"The catalogue is missing required column(s): {', '.join(missing)}. Found: {', '.join(columns) or 'none'}.")
    issues: dict[str, dict] = defaultdict(lambda: {'count': 0, 'examples': []})

    def note(kind, example):
        issues[kind]['count'] += 1
        if len(issues[kind]['examples']) < 3:
            issues[kind]['examples'].append(example)

    songs, seen = [], set()
    for line, row in enumerate(rows, start=2):
        track_id = row.get('track_id', '')
        if not ID.fullmatch(track_id):
            note('invalid_track_id', f'line {line}: {track_id[:40]!r}'); continue
        if track_id in seen:
            note('duplicate_track_id', f'line {line}: {track_id}'); continue
        seen.add(track_id)
        if not row.get('name') or not row.get('artist'):
            note('missing_name_or_artist', f'line {line}: {track_id}')
        raw = {**row, 'spotify_preview_url': row.get('preview_url') or row.get('spotify_preview_url', ''),
               'tags': row.get('tags', '').replace(';', ',')}
        for feature, (low, high) in FEATURES.items():
            value = number(row.get(feature))
            if row.get(feature) and (value is None or not low <= value <= high):
                note(f'out_of_range_{feature}', f'line {line}: {row.get(feature)}')
        song = clean_song(raw)
        if not song['tags'] and not song['genres']:
            note('no_tags_or_genre', f'line {line}: {track_id}')
        if song['spotify_id'] and not re.fullmatch(r'[A-Za-z0-9]{22}', song['spotify_id']):
            note('invalid_spotify_id', f"line {line}: {song['spotify_id'][:30]}"); song['spotify_id'] = ''
        songs.append(song)
    if not songs:
        raise OnboardingError('No valid songs were found in the catalogue.')
    return songs, {'rows': len(rows), 'accepted': len(songs), 'columns': columns, 'issues': dict(issues)}


def validate_interactions(path: Path, known: set[str]) -> tuple[dict[tuple[str, str], float], dict]:
    columns, rows = _read_csv(path)
    missing = [c for c in ('user_id', 'track_id') if c not in columns]
    if missing:
        raise OnboardingError(f"The interactions file is missing column(s): {', '.join(missing)}.")
    pairs: dict[tuple[str, str], float] = {}
    problems = Counter()
    for row in rows:
        user, track = row.get('user_id', ''), row.get('track_id', '')
        plays = number(row.get('plays') or row.get('playcount') or '1')
        if not user:
            problems['missing_user_id'] += 1; continue
        if track not in known:
            problems['unknown_track_id'] += 1; continue
        if plays is None or plays <= 0:
            problems['invalid_plays'] += 1; continue
        key = (user, track)
        if key in pairs:
            problems['duplicate_pairs_merged'] += 1
        pairs[key] = max(pairs.get(key, 0), plays)  # same rule as the main pipeline
    users = Counter(u for u, _ in pairs)
    return pairs, {'rows': len(rows), 'accepted_pairs': len(pairs), 'users': len(users),
                   'single_song_users': sum(c == 1 for c in users.values()), 'issues': dict(problems)}


def co_listening(pairs: dict[tuple[str, str], float], ids: list[str], keep: int = 200) -> list[tuple[str, str, float]]:
    """Cosine similarity of binary listener sets — the pipeline's neighbour formula."""
    position = {k: i for i, k in enumerate(ids)}
    users = {u: i for i, u in enumerate(sorted({u for u, _ in pairs}))}
    rows = [users[u] for u, _ in pairs]; cols = [position[t] for _, t in pairs]
    X = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(users), len(ids)))
    support = np.asarray(X.sum(axis=0)).ravel()
    shared = (X.T @ X).tocsr()
    shared.setdiag(0); shared.eliminate_zeros()
    result = []
    for i in range(shared.shape[0]):
        start, end = shared.indptr[i], shared.indptr[i + 1]
        targets, counts = shared.indices[start:end], shared.data[start:end]
        scores = counts / np.sqrt(support[i] * support[targets])
        order = np.lexsort((np.asarray(ids)[targets], -scores))[:keep]
        result.extend((ids[i], ids[targets[j]], float(scores[j])) for j in order)
    return result


def write_catalog(destination: Path, songs: list[dict], neighbors, listeners: Counter, plays: Counter, fingerprint: str) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / 'catalog.sqlite'
    path.unlink(missing_ok=True)
    db = sqlite3.connect(path)
    db.executescript('CREATE TABLE songs(id TEXT PRIMARY KEY,name TEXT,artist TEXT,body TEXT);'
                     'CREATE TABLE neighbors(source TEXT,target TEXT,score REAL,PRIMARY KEY(source,target));'
                     'CREATE TABLE popularity(id TEXT PRIMARY KEY,listeners INTEGER,total_plays REAL);'
                     'CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);')
    with db:
        db.execute('INSERT INTO metadata VALUES (?,?)', ('training_fingerprint', fingerprint))
        db.executemany('INSERT INTO songs VALUES (?,?,?,?)', [(s['track_id'], s['name'], s['artist'], json.dumps(s)) for s in songs])
        db.executemany('INSERT INTO neighbors VALUES (?,?,?)', neighbors)
        db.executemany('INSERT INTO popularity VALUES (?,?,?)', [(k, listeners[k], plays[k]) for k in listeners])
    db.close()
    return path


def onboard(catalog: Path, interactions: Path | None, out: Path, tenant: str | None = None, tenants_dir: Path = Path('tenants'),
            train_models: bool = True) -> dict:
    from music.ai.search import SemanticIndex
    from music.serving.bundle import build_bundle, load_songs, update_manifest

    started = time.perf_counter()
    out = Path(out)
    songs, catalog_report = validate_catalog(catalog)
    known = {s['track_id'] for s in songs}
    pairs, interaction_report = ({}, None)
    if interactions:
        pairs, interaction_report = validate_interactions(interactions, known)
    ids = sorted(known)
    neighbors = co_listening(pairs, ids) if pairs else []
    listeners = Counter(t for _, t in pairs)
    plays: Counter = Counter()
    for (_, track), count in pairs.items():
        plays[track] += count
    fingerprint = hashlib.sha256(Path(interactions).read_bytes()).hexdigest() if interactions else 'no-interactions'
    sqlite_path = write_catalog(out / '_build', songs, neighbors, listeners, plays, fingerprint)
    build_bundle(sqlite_path, out)
    SemanticIndex.build(load_songs(out), dimensions=min(96, max(8, len(songs) // 10)), min_df=2 if len(songs) > 200 else 1).save(out)
    models = ['semantic']
    skipped_note = None
    if train_models and len(pairs) >= 1000 and len(listeners) >= 50:
        try:
            import implicit  # noqa: F401 - training dependency
        except ImportError:
            train_models = False
            skipped_note = "ALS was not trained: install the training extra (pip install '.[onboarding]')."
    if train_models and len(pairs) >= 1000 and len(listeners) >= 50:
        from music.models.cf import ALSModel
        users = {u: i for i, u in enumerate(sorted({u for u, _ in pairs}))}
        position = {k: i for i, k in enumerate(ids)}
        matrix = sparse.csr_matrix((np.log1p([v for v in pairs.values()]).astype(np.float32),
                                    ([users[u] for u, _ in pairs], [position[t] for _, t in pairs])), shape=(len(users), len(ids)))
        ALSModel.fit(matrix, factors=32, regularization=1.0, alpha=10, iterations=10).save(out / 'models' / 'als.npz')
        models.append('als')
    (out / '_build' / 'catalog.sqlite').unlink(missing_ok=True)
    (out / '_build').rmdir()
    with_history = len(listeners)
    report = {
        'catalog': catalog_report, 'interactions': interaction_report, 'bundle': str(out), 'models': models,
        'songs_with_listening_history': with_history, 'neighbor_rows': len(neighbors), 'seconds': round(time.perf_counter() - started, 1),
        'ready': True, 'summary': summarise(catalog_report, interaction_report, with_history, models) + ([skipped_note] if skipped_note else []),
    }
    update_manifest(out, {'onboarding': {k: report[k] for k in ('songs_with_listening_history', 'neighbor_rows', 'models')},
                          'models': {m: {'file': f'models/{m}.npz'} for m in models}})
    (out / 'onboarding_report.json').write_text(json.dumps(report, indent=2))
    if tenant:
        Path(tenants_dir).mkdir(parents=True, exist_ok=True)
        # Relative paths are resolved from the project root (the parent of tenants/).
        (Path(tenants_dir) / f'{tenant}.yaml').write_text(
            f'id: {tenant}\ndisplay_name: {tenant}\nbundle_dir: {out.as_posix()}\n'
            f"default_strategy: {'als' if 'als' in models else 'hybrid'}\nvariety: 0.3\n")
        report['tenant_config'] = str(Path(tenants_dir) / f'{tenant}.yaml')
    return report


def summarise(catalog: dict, interactions: dict | None, with_history: int, models: list[str]) -> list[str]:
    lines = [f"Accepted {catalog['accepted']:,} of {catalog['rows']:,} catalogue rows."]
    labels = {'invalid_track_id': 'rows had an invalid track_id and were skipped',
              'duplicate_track_id': 'rows repeated an earlier track_id and were skipped',
              'missing_name_or_artist': 'songs had no title or artist (shown as “Untitled song”/“Unknown artist”)',
              'no_tags_or_genre': 'songs have no tags or genre, so text search cannot find them by style',
              'invalid_spotify_id': 'Spotify ids were malformed and removed (no Spotify link for those songs)'}
    for kind, info in catalog['issues'].items():
        if kind.startswith('out_of_range_'):
            lines.append(f"{info['count']} {kind.removeprefix('out_of_range_')} values were outside the valid range and treated as missing.")
        else:
            lines.append(f"{info['count']} {labels.get(kind, kind)}.")
    if interactions is None:
        lines.append('No listening data supplied: recommendations will use sound, tags and text only (no co-listening or trained models).')
    else:
        share = with_history / max(catalog['accepted'], 1)
        lines.append(f"{interactions['accepted_pairs']:,} listening pairs from {interactions['users']:,} listeners; "
                     f"{share:.0%} of songs have listening history.")
        for kind, count in interactions['issues'].items():
            lines.append(f'{count:,} interaction rows: {kind.replace("_", " ")}.')
        if share < .5:
            lines.append('Under half of the songs have listening history; expect weaker personalisation for the rest.')
    lines.append(f"Models built: {', '.join(models)}.")
    return lines
