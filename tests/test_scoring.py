from music.scoring import content, blend, recommend


class TinyCatalog:
    def __init__(self):
        self.items = {key: {'track_id': key, 'energy': energy, 'tags': []} for key, energy in [('a', .2), ('b', .3), ('c', .8)]}
    def song(self, key): return self.items.get(key)
    def songs(self): return iter(self.items.values())
    def neighbors(self, key): return {}


def test_scores_and_missing_values():
    assert content({'energy': .4}, {'energy': .4}) == 1
    assert content({}, {}) is None
    assert blend({'a': None, 'b': .6}, {'a': .9, 'b': .1}) == .6
    assert blend({'a': float('nan')}, {'a': 1}) == 0
    assert blend({'a': 1}, {'a': 0}) == 0


def test_seed_exclusion_cold_start_and_multi_seed_average():
    catalog = TinyCatalog()
    result = recommend(catalog, ['a', 'b', 'a'], balance=0)
    assert [row['song']['track_id'] for row in result] == ['c']
    assert abs(result[0]['signals']['content'] - .45) < 1e-9
    assert recommend(catalog, []) == []


def test_ties_repeat_deterministically():
    catalog = TinyCatalog()
    catalog.items['c']['energy'] = .3
    assert recommend(catalog, ['a']) == recommend(catalog, ['a'])


def test_content_baseline_does_not_query_listener_or_graph_candidates():
    catalog = TinyCatalog()
    def forbidden(*args): raise AssertionError('A content-only comparison must not consult other evidence')
    catalog.neighbors = forbidden
    class ForbiddenGraph:
        related = forbidden
    assert recommend(catalog, ['a'], method='content', graph=ForbiddenGraph())


def test_same_spotify_recording_is_not_repeated_under_another_original_id():
    catalog = TinyCatalog()
    catalog.items['a']['spotify_id'] = 'same-recording'
    catalog.items['b']['spotify_id'] = 'same-recording'
    assert [r['song']['track_id'] for r in recommend(catalog, ['a'])] == ['c']
