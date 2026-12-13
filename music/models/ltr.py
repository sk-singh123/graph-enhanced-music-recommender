"""Two-stage ranking: multi-source candidates + a LightGBM LambdaRank model.

Stage 1 gathers candidates from co-listening, ALS, EASE, BPR and audio/tag
similarity. Stage 2 scores them with a learned ranker using every signal as a
feature, replacing hand-tuned blend weights with weights learned from held-out
validation listeners. The test split is never used for training or tuning.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from music.engine import normalized

FEATURES = ['colisten', 'colisten_rank', 'colisten_max', 'colisten_support', 'als', 'als_rank', 'ease', 'ease_rank',
            'bpr', 'bpr_rank', 'content', 'content_rank', 'log_listeners', 'same_artist', 'n_sources', 'basket_size']
MISSING_RANK = 1000


def _top(scores: np.ndarray, k: int, exclude: list[int], positive_only=False) -> np.ndarray:
    scores = scores.copy()
    scores[exclude] = -np.inf
    if positive_only:
        scores[scores <= 0] = -np.inf
    k = min(k, int(np.isfinite(scores).sum()))
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    top = np.argpartition(-scores, k - 1)[:k]
    return top[np.lexsort((top, -scores[top]))]


class CandidateFeatures:
    """Builds the candidate set and feature matrix for one seed basket."""

    def __init__(self, engine, models: dict, listeners: np.ndarray, depth: int = 100):
        self.engine, self.models, self.depth = engine, models, depth
        self.log_listeners = np.log1p(listeners.astype(float))
        self.artist_of = [normalized(engine.songs[k]['artist']) for k in engine.id_list]

    def colisten(self, seeds: list[int]):
        n = len(self.engine.id_list)
        total, best, support = np.zeros(n), np.zeros(n), np.zeros(n)
        for seed in seeds:
            start, end = self.engine.indptr[seed], self.engine.indptr[seed + 1]
            targets, values = self.engine.targets[start:end], self.engine.neighbor_scores[start:end]
            total[targets] += values / len(seeds)
            best[targets] = np.maximum(best[targets], values)
            support[targets] += 1
        return total, best, support

    def build(self, seeds: list[int]) -> tuple[np.ndarray, np.ndarray]:
        colisten, colisten_max, support = self.colisten(seeds)
        signals = {'colisten': colisten}
        for name in ('als', 'ease', 'bpr'):
            if name in self.models:
                signals[name] = np.asarray(self.models[name].score(seeds), dtype=float)
        content = np.nanmean([self.engine.sound_scores(self.engine.id_list[s]) for s in seeds], axis=0)
        signals['content'] = np.nan_to_num(content, nan=0.0)
        tops = {'colisten': _top(colisten, self.depth, seeds, positive_only=True)}
        for name in ('als', 'ease', 'bpr'):
            if name in signals:
                tops[name] = _top(signals[name], self.depth, seeds, positive_only=(name == 'ease'))
        tops['content'] = _top(signals['content'], 30, seeds)
        candidates = np.unique(np.concatenate(list(tops.values())))
        if len(candidates) == 0:
            return candidates, np.empty((0, len(FEATURES)))
        ranks = {}
        for name, top in tops.items():
            rank = np.full(len(self.engine.id_list), MISSING_RANK, dtype=float)
            rank[top] = np.arange(1, len(top) + 1)
            ranks[name] = rank[candidates]
        seed_artists = {self.artist_of[s] for s in seeds}
        columns = {
            'colisten': colisten[candidates], 'colisten_rank': ranks['colisten'], 'colisten_max': colisten_max[candidates],
            'colisten_support': support[candidates],
            'als': signals.get('als', np.zeros(1))[candidates] if 'als' in signals else np.zeros(len(candidates)),
            'als_rank': ranks.get('als', np.full(len(candidates), MISSING_RANK)),
            'ease': signals['ease'][candidates] if 'ease' in signals else np.zeros(len(candidates)),
            'ease_rank': ranks.get('ease', np.full(len(candidates), MISSING_RANK)),
            'bpr': signals['bpr'][candidates] if 'bpr' in signals else np.zeros(len(candidates)),
            'bpr_rank': ranks.get('bpr', np.full(len(candidates), MISSING_RANK)),
            'content': signals['content'][candidates], 'content_rank': ranks['content'],
            'log_listeners': self.log_listeners[candidates],
            'same_artist': np.asarray([self.artist_of[c] in seed_artists for c in candidates], dtype=float),
            'n_sources': sum((ranks[name] < MISSING_RANK).astype(float) for name in ranks),
            'basket_size': np.full(len(candidates), len(seeds), dtype=float),
        }
        return candidates, np.column_stack([columns[f] for f in FEATURES])


class LTRModel:
    def __init__(self, booster, features: CandidateFeatures):
        self.booster, self.features = booster, features

    def rank(self, seeds: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        candidates, X = self.features.build(seeds)
        if len(candidates) == 0:
            return candidates, np.empty(0), X
        scores = self.booster.predict(X)
        order = np.lexsort((candidates, -scores))
        return candidates[order], scores[order], X[order]


def load_cf_models(bundle: Path) -> dict:
    from music.models.cf import ALSModel, BPRModel, EASEModel
    models = {}
    for name, cls in (('als', ALSModel), ('ease', EASEModel), ('bpr', BPRModel)):
        path = Path(bundle) / 'models' / f'{name}.npz'
        if path.exists():
            models[name] = cls.load(path)
    return models


def _dataset(features: CandidateFeatures, examples, position):
    X, y, groups, recall_ceiling = [], [], [], 0
    for example in examples:
        seeds = [position[s] for s in example.seeds if s in position]
        candidates, matrix = features.build(seeds)
        target = position.get(example.target)
        labels = (candidates == target).astype(int)
        recall_ceiling += labels.any()
        if labels.any():
            X.append(matrix); y.append(labels); groups.append(len(candidates))
    return (np.vstack(X), np.concatenate(y), groups), recall_ceiling / max(len(examples), 1)


def train_ltr(artifacts, bundle, results: Path, train_users=4000, train_seed=1042) -> dict:
    import lightgbm as lgb

    from music.eval.protocol import per_example, sample_examples
    from music.models.train import TUNING_SEED, TUNING_USERS, tracked
    from music.serving.bundle import update_manifest
    from music.serving.fast_engine import FastHybridEngine

    started = time.perf_counter()
    engine = FastHybridEngine(bundle)
    listeners = np.load(Path(bundle) / 'popularity.npz')['listeners']
    models = load_cf_models(Path(bundle))
    features = CandidateFeatures(engine, models, listeners)
    position = engine.index.positions
    tuning, _ = sample_examples(artifacts, 'validation', TUNING_USERS, TUNING_SEED)
    training, digest = sample_examples(artifacts, 'validation', train_users, train_seed, exclude_users={e.user for e in tuning})
    (X, y, groups), ceiling_train = _dataset(features, training, position)
    (Xv, yv, groups_v), ceiling_val = _dataset(features, tuning, position)
    params = {'objective': 'lambdarank', 'metric': 'ndcg', 'eval_at': [10], 'learning_rate': .05, 'num_leaves': 31,
              'min_data_in_leaf': 50, 'feature_fraction': .9, 'bagging_fraction': .9, 'bagging_freq': 1, 'lambdarank_truncation_level': 20,
              'verbose': -1, 'seed': 0, 'num_threads': 2}
    train_set = lgb.Dataset(X, y, group=groups, feature_name=FEATURES)
    valid_set = lgb.Dataset(Xv, yv, group=groups_v, feature_name=FEATURES, reference=train_set)
    booster = lgb.train(params, train_set, num_boost_round=600, valid_sets=[valid_set],
                        callbacks=[lgb.early_stopping(50, verbose=False)])
    model_path = Path(bundle) / 'models' / 'ltr.txt'
    booster.save_model(str(model_path))
    ltr = LTRModel(booster, features)
    rows = []
    for example in tuning:
        seeds = [position[s] for s in example.seeds]
        ranked, _, _ = ltr.rank(seeds)
        rows.append(per_example([engine.id_list[i] for i in ranked[:10]], example.target))
    validation = {m: float(np.mean([r[m] for r in rows])) for m in ('recall', 'ndcg', 'mrr')}
    importance = dict(zip(FEATURES, map(float, booster.feature_importance('gain'))))
    report = {'model': 'ltr', 'train_queries': len(training), 'train_queries_with_positive': len(groups),
              'training_digest': digest, 'candidate_recall_ceiling_train': ceiling_train,
              'candidate_recall_ceiling_validation': ceiling_val, 'best_iteration': booster.best_iteration,
              'validation_users': len(tuning), 'validation': validation, 'params': params,
              'feature_importance_gain': dict(sorted(importance.items(), key=lambda kv: -kv[1])),
              'seconds': round(time.perf_counter() - started, 1)}
    with tracked('ltr', {k: v for k, v in params.items() if k != 'eval_at'}) as mlflow:
        if mlflow: mlflow.log_metrics({f'val_{k}': v for k, v in validation.items()})
    results.write_text(json.dumps(report, indent=2))
    update_manifest(bundle, {'models': {'ltr': {'file': 'models/ltr.txt', 'features': FEATURES, 'best_iteration': booster.best_iteration}}})
    return report
