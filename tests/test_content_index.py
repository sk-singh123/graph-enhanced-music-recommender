import math

from music.content_index import ContentIndex
from music.scoring import content


def test_vectorized_distances_match_scalar_formula_with_missing_values():
    songs = [{'track_id':'a','energy':.2,'tempo':None,'tags':['rock']},
             {'track_id':'b','energy':.7,'tempo':.2,'tags':['rock','happy']},
             {'track_id':'c','tags':[]}, {'track_id':'d','tags':['quiet']}]
    index = ContentIndex(iter(songs))
    for seed in songs:
        for actual, candidate in zip(index.scores(seed),songs):
            expected = content(seed,candidate)
            assert math.isnan(actual) if expected is None else abs(actual-expected) < 1e-12
