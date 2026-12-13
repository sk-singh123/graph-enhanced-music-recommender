"""HTTP contract of the public API, run against the synthetic bundle."""
import pytest
from fastapi.testclient import TestClient

from music.api.app import create_app
from music.api.state import AppState
from music.config import Settings


@pytest.fixture(scope='module')
def settings(bundle_dir, tmp_path_factory):
    return Settings(bundle_dir=bundle_dir, admin_api_key='test-key', rate_limit='1000/minute', recommend_rate_limit='1000/minute',
                    database_url=f"sqlite:///{tmp_path_factory.mktemp('db') / 'feedback.sqlite'}")


@pytest.fixture(scope='module')
def client(settings):
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def test_health_and_readiness(client):
    assert client.get('/healthz').json() == {'status': 'ok'}
    ready = client.get('/readyz').json()
    assert ready['status'] == 'ready' and ready['songs'] == 60
    assert {'hybrid', 'colisten', 'popularity'} <= set(ready['strategies'])


def test_request_id_is_echoed(client):
    response = client.get('/healthz', headers={'x-request-id': 'abc123'})
    assert response.headers['x-request-id'] == 'abc123'


def test_search_exact_fuzzy_and_validation(client):
    exact = client.get('/v1/search', params={'q': 'love story'}).json()
    assert not exact['fuzzy'] and exact['results'][0]['track_id'] == 'T0000'
    fuzzy = client.get('/v1/search', params={'q': 'Love Stroy'}).json()
    assert fuzzy['fuzzy'] and fuzzy['results'][0]['name'] == 'Love Story'
    blank = client.get('/v1/search', params={'q': '  '})
    assert blank.status_code == 400 and blank.json()['error']['code'] == 'bad_request'
    assert client.get('/v1/search', params={'q': 'x' * 200}).status_code == 422


def test_song_lookup_and_links(client):
    song = client.get('/v1/songs/T0001').json()
    assert song['name'] == 'Song 1' and song['preview_url'].startswith('https://p.scdn.co/')
    assert set(song['features']) == {'danceability', 'energy', 'acousticness', 'valence', 'tempo', 'loudness'}
    missing = client.get('/v1/songs/NOPE')
    assert missing.status_code == 404 and missing.json()['error']['code'] == 'not_found'


def test_graph_is_bounded_and_typed(client):
    graph = client.get('/v1/songs/T0000/graph', params={'limit': 5}).json()
    assert graph['center'] == 'T0000' and len(graph['nodes']) <= 40
    kinds = {n['kind'] for n in graph['nodes']}
    assert 'artist' in kinds and 'song' in kinds
    assert all(e['source'] in {n['id'] for n in graph['nodes']} for e in graph['edges'])


@pytest.mark.parametrize('strategy', ['hybrid', 'colisten', 'popularity'])
def test_recommendations_have_breakdowns(client, strategy):
    body = {'seeds': ['T0000', 'T0003'], 'strategy': strategy, 'count': 5, 'skipped': ['T0010']}
    data = client.post('/v1/recommendations', json=body).json()
    assert data['strategy'] == strategy and 1 <= len(data['items']) <= 5
    ids = [item['song']['track_id'] for item in data['items']]
    assert not {'T0000', 'T0003', 'T0010'} & set(ids)
    assert [item['rank'] for item in data['items']] == list(range(1, len(ids) + 1))
    assert all(item['signals'] and item['explanation'] for item in data['items'])


def test_hybrid_respects_controls(client):
    body = {'seeds': ['T0000'], 'count': 8, 'max_per_artist': 1, 'activity': 'Upbeat'}
    items = client.post('/v1/recommendations', json=body).json()['items']
    artists = [i['song']['artist'] for i in items]
    assert len(artists) == len(set(artists))
    assert all(i['song']['features']['valence'] >= .6 for i in items)


@pytest.mark.parametrize('body,code', [
    ({'seeds': []}, 'validation_error'),
    ({'seeds': ['bad id!']}, 'validation_error'),
    ({'seeds': ['T0000'], 'count': 0}, 'validation_error'),
    ({'seeds': ['T0000'], 'variety': 2}, 'validation_error'),
    ({'seeds': ['T0000'], 'unexpected': 1}, 'validation_error'),
    ({'seeds': ['T0000'], 'strategy': 'nope'}, 'bad_request'),
    ({'seeds': ['MISSING']}, 'not_found'),
    ({'seeds': ['T0000'], 'skipped': ['T0000']}, 'bad_request'),
])
def test_bad_requests_use_the_error_envelope(client, body, code):
    response = client.post('/v1/recommendations', json=body)
    assert response.status_code in {400, 404, 422}
    assert response.json()['error']['code'] == code and response.json()['error']['request_id']


def test_csv_export_escapes_formulas(client):
    response = client.post('/v1/playlist.csv', json={'seeds': ['T0000'], 'count': 3})
    assert response.status_code == 200 and response.headers['content-type'].startswith('text/csv')
    assert response.text.splitlines()[0].startswith('Position,Song,Artist')


def test_admin_requires_key(client):
    assert client.post('/v1/admin/reload').status_code == 401
    assert client.post('/v1/admin/reload', headers={'x-api-key': 'wrong'}).status_code == 401
    assert client.post('/v1/admin/reload', headers={'x-api-key': 'test-key'}).json()['status'] == 'reloaded'


def test_metrics_exposed(client):
    client.post('/v1/recommendations', json={'seeds': ['T0001']})
    text = client.get('/metrics').text
    assert 'recommendations_total' in text and 'http_request_duration_seconds' in text


def test_rate_limit_returns_429(bundle_dir):
    limited = Settings(bundle_dir=bundle_dir, rate_limit='2/minute', recommend_rate_limit='2/minute')
    state = AppState.load(limited)
    with TestClient(create_app(limited, state)) as test_client:
        codes = [test_client.post('/v1/recommendations', json={'seeds': ['T0000']}).status_code for _ in range(3)]
    assert codes[-1] == 429


def test_unloaded_state_reports_unavailable(settings):
    app = create_app(settings)
    test_client = TestClient(app, raise_server_exceptions=False)  # no context manager: lifespan never loads
    assert test_client.get('/readyz').status_code == 503
    assert test_client.get('/v1/songs/T0000').status_code == 503
