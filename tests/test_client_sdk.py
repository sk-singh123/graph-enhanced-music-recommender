"""The published Python SDK works against the real app (in-process transport)."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from music.api.app import create_app
from music.config import Settings

sys.path.insert(0, str(Path(__file__).parents[1] / 'clients' / 'python'))
from sonora_client import SonoraClient, SonoraError  # noqa: E402


@pytest.fixture(scope='module')
def sdk(bundle_dir, tmp_path_factory):
    settings = Settings(bundle_dir=bundle_dir, rate_limit='999/minute', recommend_rate_limit='999/minute',
                        database_url=f"sqlite:///{tmp_path_factory.mktemp('sdk') / 'f.sqlite'}")
    import httpx
    with TestClient(create_app(settings)) as test_client:
        def relay(request: httpx.Request) -> httpx.Response:
            response = test_client.request(request.method, str(request.url), headers=dict(request.headers), content=request.content)
            return httpx.Response(response.status_code, headers=response.headers, content=response.content)
        yield SonoraClient('http://testserver', transport=httpx.MockTransport(relay))


def test_sdk_round_trip(sdk):
    song = sdk.search('love story')[0]
    assert song.name == 'Love Story'
    items = sdk.recommend([song.track_id], count=3, strategy='colisten')
    assert len(items) == 3 and items[0].rank == 1 and items[0].signals
    assert 'hybrid' in sdk.strategies()
    sdk.feedback('like', items[0].song.track_id, 'session-1')


def test_sdk_raises_typed_errors(sdk):
    with pytest.raises(SonoraError) as error:
        sdk.recommend(['MISSING'])
    assert error.value.status == 404 and error.value.code == 'not_found' and error.value.request_id
