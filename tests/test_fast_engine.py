"""The in-memory engine must rank exactly like the original SQLite engine."""
import random

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from music.engine import RecommendationEngine, identity, personalized_pagerank
from music.serving.bundle import load_neighbors
from music.serving.fast_engine import FastContentIndex, FastHybridEngine
from music.serving.strategies import CoListenStrategy, PopularityStrategy, RankRequest


@pytest.fixture(scope='module')
def engines(catalog_path, bundle_dir):
    return RecommendationEngine(catalog_path), FastHybridEngine(bundle_dir)


def test_bundle_rows_are_sorted_for_slicing(bundle_dir):
    indptr, targets, scores = load_neighbors(bundle_dir)
    for row in range(len(indptr) - 1):
        values = scores[indptr[row]:indptr[row + 1]]
        assert np.all(values[:-1] >= values[1:])


def test_content_scores_identical(engines):
    old, new = engines
    for key in list(old.songs)[:20]:
        assert np.allclose(old.index.scores(old.songs[key]), new.index.scores(new.songs[key]), equal_nan=True)


def test_rankings_identical_across_options(engines):
    old, new = engines
    rng = random.Random(11)
    keys = list(old.songs)
    options = [{}, {'variety': 0}, {'variety': .9, 'max_per_artist': 1}, {'activity': 'Upbeat'}, {'target_minutes': 12},
               {'balance': 1}, {'adaptive': False}]
    for _ in range(25):
        seeds = rng.sample(keys, rng.choice([1, 2, 5]))
        for kwargs in options:
            a, b = old.recommend(seeds, **kwargs), new.recommend(seeds, **kwargs)
            assert [r['song']['track_id'] for r in a] == [r['song']['track_id'] for r in b]
            assert np.allclose([r['score'] for r in a], [r['score'] for r in b])


def test_unknown_tags_count_in_union():
    index = FastContentIndex([{'track_id': 'a', 'tags': ['x']}, {'track_id': 'b', 'tags': ['x', 'y']}])
    scores = index.scores({'track_id': 'q', 'tags': ['x', 'never-seen']})
    assert scores[0] == pytest.approx(1 / 2) and scores[1] == pytest.approx(1 / 3)


def test_fuzzy_search_suggests_the_intended_song(engines):
    _, new = engines
    results, fuzzy = new.search('Love Stroy')
    assert fuzzy and results[0]['name'] == 'Love Story'
    exact, fuzzy = new.search('love story', 'taylor')
    assert not fuzzy and exact[0]['track_id'] == 'T0000'


# ------------------------------------------------------------ property tests
graphs = st.integers(2, 12).flatmap(lambda n: st.tuples(
    st.just(n), st.lists(st.tuples(st.integers(0, n - 1), st.integers(0, n - 1), st.floats(.01, 5)), max_size=40),
    st.sets(st.integers(0, n - 1), min_size=1, max_size=3)))


@given(graphs)
@settings(max_examples=150, deadline=None)
def test_pagerank_is_a_probability_distribution(case):
    n, edges, seeds = case
    nodes = [f'n{i}' for i in range(n)]
    rank = personalized_pagerank(nodes, [(f'n{a}', f'n{b}', w) for a, b, w in edges], [f'n{s}' for s in seeds])
    values = np.array(list(rank.values()))
    assert np.all(values >= -1e-12)
    assert values.sum() == pytest.approx(1, abs=1e-6)


@given(seeds=st.lists(st.integers(0, 59), min_size=1, max_size=4, unique=True), variety=st.floats(0, 1),
       cap=st.integers(0, 3), count=st.integers(1, 15), activity=st.sampled_from(['Any', 'Calm', 'Workout', 'Upbeat']),
       minutes=st.sampled_from([0, 8, 20]))
@settings(max_examples=60, deadline=None)
def test_selection_invariants(engines, seeds, variety, cap, count, activity, minutes):
    _, engine = engines
    keys = [f'T{i:04d}' for i in seeds]
    request = RankRequest(seeds=tuple(keys), count=count, variety=variety, max_per_artist=cap, activity=activity, target_minutes=minutes)
    for strategy in (CoListenStrategy(), PopularityStrategy(np.arange(60)[::-1].astype(float))):
        rows = strategy.recommend(engine, request)
        ids = [r['song']['track_id'] for r in rows]
        assert len(rows) <= count
        assert len(set(ids)) == len(ids) and not set(ids) & set(keys)
        assert len({identity(r['song']) for r in rows}) == len(rows)
        if cap:
            artists = [r['song']['artist'] for r in rows]
            assert max((artists.count(a) for a in artists), default=0) <= cap
        if minutes:
            assert sum(r['song']['duration_ms'] for r in rows) <= minutes * 60000
        for row in rows:
            if activity == 'Calm':
                assert row['song']['energy'] <= .4
            if activity == 'Workout':
                assert row['song']['energy'] >= .7
            if activity == 'Upbeat':
                assert row['song']['valence'] >= .6
