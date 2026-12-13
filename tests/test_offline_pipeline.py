"""End-to-end offline workflow on synthetic data: train, tune, rank, evaluate, CLI."""
import json
import shutil
import sys

import httpx
import pytest

from music.ai.llm import AnthropicClient, LLMError, OpenAICompatibleClient, client_from_settings
from music.config import Settings
from tests.test_models import write_splits


@pytest.fixture(scope='module')
def workspace(bundle_dir, tmp_path_factory):
    from tests.conftest import synthetic_songs
    root = tmp_path_factory.mktemp('offline')
    artifacts = root / 'artifacts'
    write_splits(artifacts, synthetic_songs())
    bundle = root / 'bundle'
    shutil.copytree(bundle_dir, bundle)
    return root, artifacts, bundle


def test_train_tune_and_evaluate_everything(workspace, monkeypatch):
    root, artifacts, bundle = workspace
    monkeypatch.chdir(root)
    (root / 'results').mkdir()
    from music.models import train
    monkeypatch.setattr(train, 'TUNING_USERS', 30)
    ctx = train.Context(artifacts, bundle)
    als = train.step_als(ctx, 2, root / 'results' / 'tuning_als.json')
    assert als['best_params'] and len(als['trials']) == 2
    ease = train.step_ease(ctx, root / 'results' / 'tuning_ease.json', max_items=60)
    assert ease['best_regularization'] in (200., 1000., 4000.)
    monkeypatch.setattr(train.BPRModel, 'fit', classmethod(lambda cls, binary, **kw: _tiny_bpr(binary)))
    bpr = train.step_bpr(ctx, root / 'results' / 'tuning_bpr.json')
    assert bpr['best_params']
    from music.models.ltr import train_ltr
    ltr = train_ltr(artifacts, bundle, root / 'results' / 'tuning_ltr.json', train_users=50)
    assert ltr['train_queries'] > 0 and (bundle / 'models' / 'ltr.txt').exists()
    manifest = json.loads((bundle / 'manifest.json').read_text())
    assert {'als', 'ease', 'bpr', 'ltr'} <= set(manifest['models'])

    from music.eval.harness import run
    report = run(str(artifacts), str(bundle), 40, 43, root / 'results' / 'model_evaluation.json')
    assert {'colisten', 'hybrid_mmr', 'als', 'ease', 'bpr', 'ltr', 'popularity'} <= set(report['methods'])
    for values in report['methods'].values():
        assert 0 <= values['recall_at_10'] <= 1 and values['p95_ms'] >= 0
    assert set(report['vs_baseline']['ease']) == {'recall_at_10', 'ndcg_at_10'}
    assert report['segments']['user_activity'] and report['cold_start']['1_seed']


def _tiny_bpr(binary):
    import numpy as np

    from music.models.cf import BPRModel
    rng = np.random.default_rng(0)
    return BPRModel(rng.normal(size=(binary.shape[1], 5)).astype('float32'))


def test_cli_onboard_bundle_and_errors(tmp_path, monkeypatch, catalog_path, capsys):
    from music import cli
    monkeypatch.setattr(sys, 'argv', ['music', 'onboard', '--catalog', 'examples/sample_catalog.csv', '--interactions',
                                      'examples/sample_interactions.csv', '--bundle', str(tmp_path / 'b')])
    cli.main()
    assert 'Bundle ready' in capsys.readouterr().out
    (tmp_path / 'art').mkdir(); shutil.copy(catalog_path, tmp_path / 'art' / 'catalog.sqlite')
    monkeypatch.setattr(sys, 'argv', ['music', 'bundle', '--output', str(tmp_path / 'art'), '--bundle', str(tmp_path / 'b2')])
    cli.main()
    assert (tmp_path / 'b2' / 'manifest.json').exists()
    bad = tmp_path / 'bad.csv'; bad.write_text('id,title\n1,x\n')
    monkeypatch.setattr(sys, 'argv', ['music', 'onboard', '--catalog', str(bad), '--bundle', str(tmp_path / 'b3')])
    with pytest.raises(SystemExit) as stop:
        cli.main()
    assert stop.value.code == 2


def test_build_index_cli(workspace, monkeypatch):
    _, _, bundle = workspace
    from music.ai import build_index
    monkeypatch.setattr(sys, 'argv', ['build_index', '--bundle', str(bundle)])
    build_index.main()
    assert (bundle / 'models' / 'semantic.npz').exists()


# ------------------------------------------------------------ LLM HTTP clients
class FakeResponse:
    def __init__(self, status, payload):
        self.status_code, self._payload, self.text = status, payload, json.dumps(payload)

    def json(self):
        return self._payload


def test_anthropic_client_parses_tool_use(monkeypatch):
    seen = {}

    def fake_post(url, json, timeout, headers):
        seen.update(url=url, headers=headers, body=json)
        return FakeResponse(200, {'content': [{'type': 'tool_use', 'input': {'mood': 'Calm'}}], 'usage': {'input_tokens': 100, 'output_tokens': 20}})
    monkeypatch.setattr(httpx, 'post', fake_post)
    client = AnthropicClient('key', 'claude-haiku-5-5')
    data, usage = client.complete_json('sys', 'user', {'type': 'object'}, 'intent')
    assert data == {'mood': 'Calm'} and usage.input_tokens == 100 and usage.cost_usd > 0
    assert seen['body']['tool_choice'] == {'type': 'tool', 'name': 'intent'} and seen['headers']['x-api-key'] == 'key'
    monkeypatch.setattr(httpx, 'post', lambda *a, **k: FakeResponse(529, {'error': 'overloaded'}))
    with pytest.raises(LLMError):
        AnthropicClient('key').complete_json('s', 'other', {}, 'n')
    monkeypatch.setattr(httpx, 'post', lambda *a, **k: FakeResponse(200, {'content': [{'type': 'text', 'text': 'hi'}]}))
    with pytest.raises(LLMError):
        AnthropicClient('key').complete_json('s', 'third', {}, 'n')


def test_openai_compatible_client(monkeypatch):
    monkeypatch.setattr(httpx, 'post', lambda url, json, timeout, headers: FakeResponse(
        200, {'choices': [{'message': {'content': '{"mood": "Upbeat"}'}}], 'usage': {'prompt_tokens': 50, 'completion_tokens': 5}}))
    data, usage = OpenAICompatibleClient('k', 'some-model', 'http://localhost:11434/v1').complete_json('s', 'u', {}, 'n')
    assert data == {'mood': 'Upbeat'} and usage.output_tokens == 5
    monkeypatch.setattr(httpx, 'post', lambda *a, **k: FakeResponse(200, {'choices': [{'message': {'content': 'not json'}}]}))
    with pytest.raises(LLMError):
        OpenAICompatibleClient('k', 'm').complete_json('s', 'x', {}, 'n')
    with pytest.raises(LLMError):
        OpenAICompatibleClient('k', '')


def test_client_selection_from_settings():
    assert client_from_settings(Settings()) is None
    assert client_from_settings(Settings(llm_provider='anthropic', llm_api_key='k')).provider == 'anthropic'
    assert client_from_settings(Settings(llm_provider='openai', llm_api_key='k', llm_model='m')).provider == 'openai'
    assert client_from_settings(Settings(llm_provider='mock')).provider == 'mock'
    assert client_from_settings(Settings(llm_provider='anthropic')) is None  # no key → rules only
