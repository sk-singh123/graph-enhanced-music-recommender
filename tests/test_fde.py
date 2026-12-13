"""Customer integration: onboarding, tenants, feedback events, widget."""
import csv

import pytest
from fastapi.testclient import TestClient

from music.api.app import create_app
from music.config import Settings
from music.fde.onboard import OnboardingError, onboard, validate_catalog
from music.fde.tenants import TenantConfig, TenantRegistry


def write_csv(path, rows, fields):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    return path


@pytest.fixture(scope='module')
def customer(tmp_path_factory):
    root = tmp_path_factory.mktemp('customer')
    songs = [{'track_id': f'C{i:03d}', 'name': f'Tune {i}', 'artist': f'Band {i % 7}', 'tags': 'rock; live' if i % 2 else 'jazz',
              'genre': 'rock' if i % 2 else 'jazz', 'energy': i / 80, 'valence': .5, 'duration_ms': 200000} for i in range(80)]
    songs.append({**songs[0]})                                     # duplicate
    songs.append({**songs[1], 'track_id': 'no spaces allowed'})   # invalid id
    songs.append({**songs[2], 'track_id': 'C999', 'energy': 4})    # out of range
    write_csv(root / 'songs.csv', songs, list(songs[0]))
    plays = [{'user_id': f'u{u}', 'track_id': f'C{(u * 3 + k) % 80:03d}', 'plays': 1 + k} for u in range(300) for k in range(6)]
    plays.append({'user_id': 'u1', 'track_id': 'MISSING', 'plays': 1})
    write_csv(root / 'plays.csv', plays, ['user_id', 'track_id', 'plays'])
    report = onboard(root / 'songs.csv', root / 'plays.csv', root / 'bundle', tenant='acme', tenants_dir=root / 'tenants')
    return root, report


def test_onboarding_reports_issues_in_plain_language(customer):
    _, report = customer
    issues = report['catalog']['issues']
    assert report['catalog']['accepted'] == 81
    assert issues['duplicate_track_id']['count'] == 1 and issues['invalid_track_id']['count'] == 1
    assert issues['out_of_range_energy']['count'] >= 1
    assert report['interactions']['issues']['unknown_track_id'] == 1
    assert 'als' in report['models'] and report['ready']
    assert any('listening pairs' in line for line in report['summary'])


def test_onboarding_rejects_files_without_required_columns(tmp_path):
    write_csv(tmp_path / 'bad.csv', [{'id': 1, 'title': 'x'}], ['id', 'title'])
    with pytest.raises(OnboardingError, match='missing required column'):
        validate_catalog(tmp_path / 'bad.csv')


def test_catalogue_only_onboarding(tmp_path):
    rows = [{'track_id': f'S{i}', 'name': f'Song {i}', 'artist': 'A', 'tags': 'pop'} for i in range(30)]
    write_csv(tmp_path / 'songs.csv', rows, list(rows[0]))
    report = onboard(tmp_path / 'songs.csv', None, tmp_path / 'bundle')
    assert report['models'] == ['semantic'] and report['neighbor_rows'] == 0
    assert any('No listening data' in line for line in report['summary'])


def test_tenant_ids_are_validated():
    with pytest.raises(ValueError):
        TenantConfig(id='Bad Tenant!')


@pytest.fixture(scope='module')
def client(customer, bundle_dir, tmp_path_factory):
    root, _ = customer
    tenants = root / 'tenants'
    (tenants / 'quiet.yaml').write_text('id: quiet\ndefault_activity: Calm\nmax_per_artist: 1\nexclude_tags: [rock]\n'
                                        'allowed_strategies: [hybrid, colisten]\n')
    settings = Settings(bundle_dir=bundle_dir, tenants_dir=tenants, admin_api_key='k', rate_limit='999/minute',
                        recommend_rate_limit='999/minute', database_url=f"sqlite:///{tmp_path_factory.mktemp('db') / 'f.sqlite'}")
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def test_isolated_tenant_catalogue(client):
    acme = client.post('/v1/recommendations', json={'seeds': ['C001'], 'count': 3}, headers={'x-tenant-id': 'acme'})
    assert acme.status_code == 200 and all(i['song']['track_id'].startswith('C') for i in acme.json()['items'])
    assert acme.json()['strategy'] == 'als'  # tenant default
    # Default tenant cannot see the customer's catalogue, and vice versa.
    assert client.post('/v1/recommendations', json={'seeds': ['C001']}).status_code == 404
    assert client.post('/v1/recommendations', json={'seeds': ['T0000']}, headers={'x-tenant-id': 'acme'}).status_code == 404
    assert client.get('/v1/tenant', headers={'x-tenant-id': 'acme'}).json()['id'] == 'acme'


def test_shared_catalogue_tenant_rules(client):
    response = client.post('/v1/recommendations', json={'seeds': ['T0001'], 'count': 6}, headers={'x-tenant-id': 'quiet'})
    items = response.json()['items']
    assert all('rock' not in i['song']['tags'] for i in items)
    assert all(i['song']['features']['energy'] <= .4 for i in items)
    artists = [i['song']['artist'] for i in items]
    assert len(artists) == len(set(artists))
    blocked = client.post('/v1/recommendations', json={'seeds': ['T0001'], 'strategy': 'popularity'}, headers={'x-tenant-id': 'quiet'})
    assert blocked.status_code == 400 and 'not enabled' in blocked.json()['error']['message']
    assert client.get('/v1/tenant', headers={'x-tenant-id': 'nobody'}).status_code == 404


def test_feedback_events_and_summary(client):
    for event in ('like', 'like', 'skip'):
        assert client.post('/v1/feedback', json={'event': event, 'track_id': 'T0002', 'session_id': 's1'}).status_code == 202
    assert client.post('/v1/feedback', json={'event': 'like', 'track_id': 'NOPE', 'session_id': 's1'}).status_code == 404
    assert client.post('/v1/feedback', json={'event': 'love', 'track_id': 'T0002', 'session_id': 's1'}).status_code == 422
    assert client.post('/v1/feedback', json={'event': 'like', 'track_id': 'T0002', 'session_id': 'me@mail.com'}).status_code == 422
    assert client.post('/v1/events', json={'events': [{'event': 'play', 'track_id': 'T0003', 'session_id': 's2'}]}).status_code == 401
    batch = client.post('/v1/events', headers={'x-api-key': 'k'},
                        json={'events': [{'event': 'play', 'track_id': 'T0003', 'session_id': 's2'}] * 3})
    assert batch.json() == {'accepted': 3}
    summary = client.get('/v1/admin/feedback/summary', headers={'x-api-key': 'k'}).json()
    assert summary['events'] == {'like': 2, 'skip': 1, 'play': 3} and summary['top_liked'][0]['track_id'] == 'T0002'


def test_widget_is_served(client):
    response = client.get('/widget.js')
    assert response.status_code == 200 and 'textContent' in response.text and 'attachShadow' in response.text


def test_registry_loads_repository_tenants():
    registry = TenantRegistry.load(__import__('pathlib').Path('tenants'))
    assert {'demo-radio', 'calm-cafe'} <= set(registry.configs)
    assert registry.get('calm-cafe').bundle_dir is None
