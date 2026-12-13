"""Trained models, the evaluation protocol and the learned ranker on small data."""
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy import sparse

from music.eval.protocol import gini, paired_bootstrap, per_example, sample_examples
from music.models.cf import ALSModel, BPRModel, EASEModel
from music.models.data import load_training


@pytest.fixture(scope='module')
def interactions():
    rng = np.random.default_rng(0)
    users, items = 300, 60
    # Two taste clusters so models have structure to learn.
    rows, cols = [], []
    for u in range(users):
        cluster = u % 2
        pool = np.arange(0, 30) if cluster == 0 else np.arange(30, 60)
        chosen = rng.choice(pool, size=8, replace=False)
        rows += [u] * len(chosen); cols += list(chosen)
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(users, items))


def test_als_fold_in_matches_implicit_user_update(interactions):
    from implicit.cpu.als import AlternatingLeastSquares
    model = AlternatingLeastSquares(factors=8, regularization=.1, alpha=5., iterations=5, random_state=0)
    model.fit(interactions, show_progress=False)
    ours = ALSModel(np.asarray(model.item_factors), .1, 5.)
    row = sparse.csr_matrix((np.ones(3, dtype=np.float32), ([0, 0, 0], [1, 2, 3])), shape=(1, 60))
    reference = model.recalculate_user(0, row)
    assert np.allclose(ours.user_vector([1, 2, 3]), reference, atol=1e-3)


def test_als_recovers_the_seed_cluster(interactions):
    model = ALSModel.fit(interactions, factors=8, regularization=.1, alpha=5, iterations=8)
    scores = model.score([1, 2, 3])
    top = np.argsort(-scores)[:10]
    assert (top < 30).mean() >= .9
    path_model = model
    assert path_model.gram.shape == (8, 8)


def test_ease_is_zero_diagonal_truncated_and_clustered(interactions):
    model = EASEModel.fit(interactions, max_items=60, regularization=10, keep=10)
    assert model.weights.diagonal().sum() == 0
    assert np.diff(model.weights.indptr).max() <= 10
    top = np.argsort(-model.score([31, 32]))[:10]
    assert (top >= 30).all()


def test_ease_only_models_popular_items(interactions):
    model = EASEModel.fit(interactions, max_items=20, regularization=10, keep=5)
    modelled = set(np.flatnonzero(np.diff(model.weights.indptr)))
    assert len(modelled) <= 20 and model.items_modelled == 20


def test_bpr_scores_every_item(interactions):
    model = BPRModel.fit(interactions, factors=8, iterations=20)
    assert model.score([0, 1]).shape == (60,)


def test_models_round_trip(tmp_path, interactions):
    als = ALSModel.fit(interactions, factors=4, iterations=2); als.save(tmp_path / 'als.npz')
    ease = EASEModel.fit(interactions, max_items=60, regularization=10, keep=5); ease.save(tmp_path / 'ease.npz')
    assert np.allclose(ALSModel.load(tmp_path / 'als.npz').score([1]), als.score([1]))
    assert np.allclose(EASEModel.load(tmp_path / 'ease.npz').score([1, 2]), ease.score([1, 2]))


# ------------------------------------------------------------- protocol
def write_splits(root, songs):
    rng = np.random.default_rng(1)
    ids = [s['track_id'] for s in songs]
    splits = {'train': [], 'validation': [], 'test': []}
    for u in range(80):
        chosen = rng.choice(ids, size=9, replace=False)
        for t in chosen[:7]:
            splits['train'].append((t, f'u{u}', float(rng.integers(1, 9))))
        splits['validation'].append((chosen[7], f'u{u}', 1.0))
        splits['test'].append((chosen[8], f'u{u}', 1.0))
    for name, rows in splits.items():
        folder = root / 'interactions' / f'split={name}'
        folder.mkdir(parents=True)
        table = pa.table({'track_id': [r[0] for r in rows], 'user_id': [r[1] for r in rows], 'playcount': [r[2] for r in rows]})
        pq.write_table(table, folder / 'part-00000.parquet')


@pytest.fixture(scope='module')
def artifacts(tmp_path_factory):
    from tests.conftest import synthetic_songs
    root = tmp_path_factory.mktemp('artifacts')
    write_splits(root, synthetic_songs())
    return root


def test_sampling_is_nested_and_leak_free(artifacts):
    small, digest_small = sample_examples(artifacts, 'test', 10, 43)
    large, _ = sample_examples(artifacts, 'test', 30, 43)
    assert [e.user for e in large[:10]] == [e.user for e in small]
    assert all(e.target not in e.seeds and len(e.seeds) <= 5 for e in large)
    again, digest_again = sample_examples(artifacts, 'test', 10, 43)
    assert digest_again == digest_small
    excluded, _ = sample_examples(artifacts, 'test', 10, 43, exclude_users={small[0].user})
    assert small[0].user not in {e.user for e in excluded}


def test_training_matrix_aligns_to_bundle_positions(artifacts):
    from tests.conftest import synthetic_songs
    ids = [s['track_id'] for s in synthetic_songs()]
    data = load_training(artifacts, ids)
    assert data.matrix.shape == (80, 60) and data.binary.nnz == 80 * 7
    assert data.listeners.sum() == 80 * 7


def test_metric_helpers():
    assert per_example(['a', 'b', 'c'], 'b') == {'recall': 1.0, 'ndcg': pytest.approx(1 / np.log2(3)), 'mrr': .5}
    assert per_example(['a'], 'z')['recall'] == 0
    assert gini(np.array([5, 5, 5])) == pytest.approx(0)
    assert gini(np.array([0, 0, 10])) == pytest.approx(0)  # one recommended song: no inequality among recommended
    assert gini(np.array([1, 1, 1, 97])) > .7
    result = paired_bootstrap(np.zeros(200), np.ones(200) * .1)
    assert result['ci95'][0] > 0 and result['p_value'] < .01


# ------------------------------------------------------------- LTR + API
def test_learned_ranker_and_api_strategies(bundle_dir, interactions, tmp_path):
    import shutil

    import lightgbm as lgb
    from fastapi.testclient import TestClient

    from music.api.app import create_app
    from music.config import Settings
    from music.models.ltr import FEATURES, CandidateFeatures, LTRModel
    from music.serving.fast_engine import FastHybridEngine

    bundle = tmp_path / 'bundle'
    shutil.copytree(bundle_dir, bundle)
    (bundle / 'models').mkdir()
    ALSModel.fit(interactions, factors=4, iterations=3).save(bundle / 'models' / 'als.npz')
    EASEModel.fit(interactions, max_items=60, regularization=10, keep=10).save(bundle / 'models' / 'ease.npz')
    engine = FastHybridEngine(bundle)
    from music.models.ltr import load_cf_models
    features = CandidateFeatures(engine, load_cf_models(bundle), np.arange(60, dtype=float))
    candidates, X = features.build([0, 1, 2])
    assert X.shape == (len(candidates), len(FEATURES)) and not set(candidates) & {0, 1, 2}
    rng = np.random.default_rng(0)
    y = (rng.random(len(candidates)) < .2).astype(int); y[0] = 1
    booster = lgb.train({'objective': 'lambdarank', 'verbose': -1, 'min_data_in_leaf': 1}, lgb.Dataset(X, y, group=[len(y)]), 5)
    booster.save_model(str(bundle / 'models' / 'ltr.txt'))
    ranked, scores, _ = LTRModel(booster, features).rank([0, 1, 2])
    assert np.all(np.diff(scores) <= 1e-12)
    (bundle / 'manifest.json').write_text(json.dumps({**json.loads((bundle / 'manifest.json').read_text())}))
    with TestClient(create_app(Settings(bundle_dir=bundle, rate_limit='999/minute', recommend_rate_limit='999/minute'))) as client:
        strategies = client.get('/readyz').json()['strategies']
        assert {'als', 'ease', 'ltr'} <= set(strategies)
        for name in ('als', 'ease', 'ltr'):
            items = client.post('/v1/recommendations', json={'seeds': ['T0000', 'T0001'], 'strategy': name, 'count': 5}).json()['items']
            assert items and name in items[0]['signals']
