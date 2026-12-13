"""Shared fixtures: a small synthetic catalog, its SQLite form and its bundle."""
import json
import random
import sqlite3

import pytest

from music.serving.bundle import build_bundle

TAGS = ['pop', 'rock', 'indie', 'jazz', 'acoustic', 'sad', 'happy', 'chill', 'dance', 'metal']


def synthetic_songs(n=60, seed=3):
    rng = random.Random(seed)
    songs = []
    for i in range(n):
        tags = sorted(rng.sample(TAGS, rng.randint(0, 3)))
        songs.append({
            'track_id': f'T{i:04d}', 'spotify_id': f'{i:022d}'.replace('0', 'a')[:22] if i % 3 else '',
            'name': 'Love Story' if i == 0 else f'Song {i}', 'artist': 'Taylor Swift' if i < 6 else f'Artist {i % 17}',
            'spotify_preview_url': 'https://p.scdn.co/mp3-preview/x' if i % 2 else '',
            'tags': tags, 'genres': ['pop'] if 'pop' in tags else [],
            'duration_ms': None if i % 11 == 0 else rng.randint(120_000, 330_000),
            **{k: (None if (i + j) % 13 == 0 else round(rng.random(), 3))
               for j, k in enumerate(['danceability', 'energy', 'acousticness', 'valence', 'tempo', 'loudness'])},
        })
    return songs


def write_catalog(path, songs, seed=5):
    rng = random.Random(seed)
    db = sqlite3.connect(path)
    db.executescript('CREATE TABLE songs(id TEXT PRIMARY KEY,name TEXT,artist TEXT,body TEXT);'
                     'CREATE TABLE neighbors(source TEXT,target TEXT,score REAL,PRIMARY KEY(source,target));'
                     'CREATE TABLE popularity(id TEXT PRIMARY KEY,listeners INTEGER,total_plays REAL);'
                     'CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);')
    db.execute("INSERT INTO metadata VALUES ('training_fingerprint','synthetic')")
    ids = [s['track_id'] for s in songs]
    for song in songs:
        db.execute('INSERT INTO songs VALUES (?,?,?,?)', (song['track_id'], song['name'], song['artist'], json.dumps(song)))
    for source in ids[:45]:  # the last songs have no listening history (cold start)
        for target in rng.sample(ids, 12):
            if target != source:
                db.execute('INSERT OR IGNORE INTO neighbors VALUES (?,?,?)', (source, target, round(rng.random(), 4)))
    for i, key in enumerate(ids[:45]):
        db.execute('INSERT INTO popularity VALUES (?,?,?)', (key, 100 - i, float(300 - i)))
    db.commit(); db.close()


@pytest.fixture(scope='session')
def catalog_path(tmp_path_factory):
    path = tmp_path_factory.mktemp('catalog') / 'catalog.sqlite'
    write_catalog(path, synthetic_songs())
    return path


@pytest.fixture(scope='session')
def bundle_dir(catalog_path, tmp_path_factory):
    destination = tmp_path_factory.mktemp('bundle')
    build_bundle(catalog_path, destination)
    return destination
