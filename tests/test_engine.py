import csv
import io
import json
import sqlite3

import numpy as np
import pytest

from music.engine import (
    RecommendationEngine,
    get_engine,
    matches_activity,
    percentile_scores,
    personalized_pagerank,
    playlist_csv,
)


@pytest.fixture
def engine(tmp_path):
    path = tmp_path / 'catalog.sqlite'
    db = sqlite3.connect(path)
    db.executescript('CREATE TABLE songs(id TEXT,name TEXT,artist TEXT,body TEXT);'
                     'CREATE TABLE neighbors(source TEXT,target TEXT,score REAL);')
    for i in range(12):
        song = {'track_id': str(i), 'name': 'Love Story' if i == 0 else f'Song {i}',
                'artist': 'Taylor Swift' if i < 5 else f'Artist {i}', 'energy': i/12,
                'valence': i/12, 'tags': ['pop'] if i < 5 else ['rock']}
        db.execute('INSERT INTO songs VALUES (?,?,?,?)', (str(i), song['name'], song['artist'], json.dumps(song)))
    db.executemany('INSERT INTO neighbors VALUES (?,?,?)', [('0', str(i), 1/i) for i in range(1, 8)])
    db.commit()
    db.close()
    return RecommendationEngine(path)


def test_pagerank_matches_dense_reference_and_preserves_mass():
    nodes = ['a', 'b', 'c']
    edges = [('a', 'b', 2), ('a', 'c', 1), ('b', 'a', 1)]
    rank = personalized_pagerank(nodes, edges, ['a'])
    transition = np.array([[0, 2/3, 1/3], [1, 0, 0], [1, 0, 0]])
    expected = np.linalg.solve(np.eye(3)-.85*transition.T, .15*np.array([1., 0, 0]))
    assert np.allclose(list(rank.values()), expected, atol=1e-8)
    assert sum(rank.values()) == pytest.approx(1)
    assert rank['b'] > rank['c']
    assert personalized_pagerank(['a'], [], ['a']) == {'a': 1}


def test_calibration_preserves_absence_and_ties():
    assert percentile_scores({'a': 0, 'b': .01, 'c': .01, 'd': .5}) == {'a': 0, 'b': 2/3, 'c': 2/3, 'd': 1}


def test_feedback_filters_and_artist_limit(engine):
    result = engine.recommend(['0'], count=10, liked=['1'], disliked=['2'], seen=['3'], max_per_artist=2)
    assert not {'0', '1', '2', '3'} & {r['song']['track_id'] for r in result}
    assert sum(r['song']['artist'] == 'Taylor Swift' for r in result) <= 2
    calm = engine.recommend(['0'], activity='Calm')
    assert calm and all(r['song']['energy'] <= .4 for r in calm)
    assert all(r['song']['energy'] >= .7 for r in engine.recommend(['0'], activity='Workout'))
    # One caller's dislikes must not alter another caller's cached evidence.
    assert engine.recommend(['0']) == engine.recommend(['0'])
    assert any(r['song']['track_id'] == '2' for r in engine.recommend(['0']))


def test_missing_history_changes_weights_and_fuzzy_search(engine):
    result = engine.recommend(['11'])
    assert result[0]['weights']['listening'] == 0
    assert result[0]['weights']['content'] == .8
    matches, fuzzy = engine.search('Love Stroy', 'Taylor Swft')
    assert fuzzy and matches[0]['track_id'] == '0'
    with pytest.raises(ValueError):
        engine.recommend(['unknown'])
    with pytest.raises(ValueError):
        matches_activity({}, 'unknown')


def test_variety_changes_redundant_list(engine):
    familiar = engine.recommend(['0'], count=4, balance=1, variety=0)
    varied = engine.recommend(['0'], count=4, balance=1, variety=.8)
    from music.scoring import content
    def similarity(rows):
        return np.mean([content(a['song'], b['song']) for i, a in enumerate(rows) for b in rows[i+1:]])
    assert similarity(varied) < similarity(familiar)


def test_export_escapes_spreadsheet_formula():
    result = [{'song': {'name': '=HYPERLINK("bad")', 'artist': '+123'}}]
    cells = list(csv.reader(io.StringIO(playlist_csv(result))))[1]
    assert cells[1].startswith("'=") and cells[2].startswith("'+")


def test_engine_is_reused_and_file_version_invalidates(engine):
    first = get_engine(engine.path)
    assert first is get_engine(engine.path)
    import os
    stat = engine.path.stat()
    os.utime(engine.path, ns=(stat.st_atime_ns, stat.st_mtime_ns+1_000_000))
    assert first is not get_engine(engine.path)


def test_duplicate_recordings_and_seed_aliases_are_excluded(engine):
    # Cover a duplicate under another catalog ID, not just a repeated result ID.
    engine.songs['1']['spotify_id'] = 'same-recording'
    engine.songs['2']['spotify_id'] = 'same-recording'
    engine.songs['3']['name'] = engine.songs['4']['name']
    result = engine.recommend(['0'], count=20)
    ids = {r['song']['track_id'] for r in result}
    assert len(ids & {'1', '2'}) == 1
    assert len(ids & {'3', '4'}) == 1
    excluded = engine.recommend(['1'], count=20)
    assert not {'1', '2'} & {r['song']['track_id'] for r in excluded}


def test_duration_limit_skips_unknown_and_never_overruns(engine):
    for song in engine.songs.values():
        song['duration_ms'] = 180000
    engine.songs['1']['duration_ms'] = None
    result = engine.recommend(['0'], count=200, target_minutes=10)
    assert len(result) == 3
    assert sum(row['song']['duration_ms'] for row in result) == 540000
    assert '1' not in {row['song']['track_id'] for row in result}
    assert engine.recommend(['0'], target_minutes=2) == []
    with pytest.raises(ValueError):
        engine.recommend(['0'], target_minutes=-1)


def test_duration_cleaning_keeps_milliseconds_and_rejects_invalid_values():
    from music.data import clean_song
    assert clean_song({'duration_ms': '181500'})['duration_ms'] == 181500
    for value in ['nan', '-2', '0', '', None]:
        assert clean_song({'duration_ms': value})['duration_ms'] is None
