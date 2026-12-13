"""Train and tune the collaborative-filtering models on validation users only.

    python -m music.models.train --step als --trials 12
    python -m music.models.train --step bpr
    python -m music.models.train --step ease
    python -m music.models.train --step ltr

The test split is never read here. Tuning uses 1,000 validation users (hash
seed 42, a superset of the October study's 100 validation users). Every run is
logged to MLflow (local ``mlruns/``) when mlflow is installed.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import time
from pathlib import Path

import numpy as np

from music.eval.protocol import per_example, sample_examples
from music.models.cf import ALSModel, BPRModel, EASEModel
from music.models.data import load_training
from music.serving.bundle import load_songs, update_manifest

TUNING_USERS, TUNING_SEED = 1000, 42


@contextlib.contextmanager
def tracked(run_name: str, params: dict):
    """Log to MLflow when available; tracking problems never stop training."""
    import os
    os.environ.setdefault('MLFLOW_ALLOW_FILE_STORE', 'true')
    os.environ.setdefault('MLFLOW_DISABLE_TELEMETRY', 'true')
    os.environ.setdefault('DO_NOT_TRACK', 'true')
    os.environ.setdefault('MLFLOW_DISABLE_AGENT_HINT', '1')
    run = None
    try:
        import mlflow
        mlflow.set_tracking_uri(os.environ.get('MLFLOW_TRACKING_URI', 'file:mlruns'))
        mlflow.set_experiment('music-recommender')
        run = mlflow.start_run(run_name=run_name)
        mlflow.log_params(params)
    except Exception as exc:  # noqa: BLE001 - optional tooling
        print('MLflow tracking unavailable:', exc)
        run = None
    try:
        yield __import__('mlflow') if run else None
    finally:
        if run:
            __import__('mlflow').end_run()


def evaluate_scorer(score, examples, ids, position, k=10) -> dict:
    rows = []
    for example in examples:
        seeds = [position[s] for s in example.seeds if s in position]
        scores = np.asarray(score(seeds), dtype=float)
        scores[seeds] = -np.inf
        top = np.argpartition(-scores, k)[:k]
        top = top[np.lexsort((top, -scores[top]))]
        rows.append(per_example([ids[i] for i in top], example.target, k))
    return {m: float(np.mean([r[m] for r in rows])) for m in ('recall', 'ndcg', 'mrr')}


class Context:
    def __init__(self, artifacts, bundle):
        self.artifacts, self.bundle = Path(artifacts), Path(bundle)
        self.ids = list(load_songs(bundle))
        self.position = {k: i for i, k in enumerate(self.ids)}
        self.examples, self.digest = sample_examples(artifacts, 'validation', TUNING_USERS, TUNING_SEED)
        self.interactions = load_training(artifacts, self.ids)
        self.models = self.bundle / 'models'
        self.models.mkdir(exist_ok=True)

    def evaluate(self, score):
        return evaluate_scorer(score, self.examples, self.ids, self.position)


def step_als(ctx: Context, trials: int, results: Path):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    history = []

    def objective(trial):
        params = {'factors': trial.suggest_categorical('factors', [32, 64, 128]),
                  'regularization': trial.suggest_float('regularization', 1e-2, 50, log=True),
                  'alpha': trial.suggest_float('alpha', 1, 100, log=True),
                  'iterations': trial.suggest_categorical('iterations', [10, 15])}
        started = time.perf_counter()
        model = ALSModel.fit(ctx.interactions.matrix, **params)
        metrics = ctx.evaluate(model.score)
        history.append({**params, **metrics, 'fit_seconds': round(time.perf_counter() - started, 1)})
        print('ALS trial', history[-1], flush=True)
        with tracked(f'als-trial-{trial.number}', params) as mlflow:
            if mlflow: mlflow.log_metrics({f'val_{k}': v for k, v in metrics.items()})
        return metrics['ndcg']

    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=0))
    study.enqueue_trial({'factors': 64, 'regularization': .05, 'alpha': 10, 'iterations': 10})
    study.optimize(objective, n_trials=trials)
    best = study.best_params
    model = ALSModel.fit(ctx.interactions.matrix, **best)
    model.save(ctx.models / 'als.npz')
    report = {'model': 'als', 'tuning_users': len(ctx.examples), 'validation_digest': ctx.digest, 'best_params': best,
              'best_validation': ctx.evaluate(model.score), 'trials': history}
    results.write_text(json.dumps(report, indent=2))
    update_manifest(ctx.bundle, {'models': {'als': {'params': best, 'file': 'models/als.npz'}}})
    return report


def step_bpr(ctx: Context, results: Path):
    history = []
    best = None
    for params in [{'factors': 64, 'learning_rate': .05, 'regularization': .01, 'iterations': 100},
                   {'factors': 128, 'learning_rate': .05, 'regularization': .01, 'iterations': 100},
                   {'factors': 64, 'learning_rate': .1, 'regularization': .001, 'iterations': 150}]:
        started = time.perf_counter()
        model = BPRModel.fit(ctx.interactions.binary, **params)
        metrics = ctx.evaluate(model.score)
        history.append({**params, **metrics, 'fit_seconds': round(time.perf_counter() - started, 1)})
        print('BPR', history[-1], flush=True)
        with tracked('bpr', params) as mlflow:
            if mlflow: mlflow.log_metrics({f'val_{k}': v for k, v in metrics.items()})
        if best is None or metrics['ndcg'] > best[0]:
            best = (metrics['ndcg'], params, model)
    assert best is not None
    best[2].save(ctx.models / 'bpr.npz')
    report = {'model': 'bpr', 'tuning_users': len(ctx.examples), 'best_params': best[1], 'trials': history}
    results.write_text(json.dumps(report, indent=2))
    update_manifest(ctx.bundle, {'models': {'bpr': {'params': best[1], 'file': 'models/bpr.npz'}}})
    return report


def step_ease(ctx: Context, results: Path, max_items: int):
    history, best = [], None
    for regularization in [200., 1000., 4000.]:
        started = time.perf_counter()
        model = EASEModel.fit(ctx.interactions.binary, max_items=max_items, regularization=regularization)
        metrics = ctx.evaluate(model.score)
        history.append({'regularization': regularization, 'max_items': max_items, **metrics,
                        'fit_seconds': round(time.perf_counter() - started, 1)})
        print('EASE', history[-1], flush=True)
        with tracked('ease', {'regularization': regularization, 'max_items': max_items}) as mlflow:
            if mlflow: mlflow.log_metrics({f'val_{k}': v for k, v in metrics.items()})
        if best is None or metrics['ndcg'] > best[0]:
            best = (metrics['ndcg'], regularization, model)
        del model
    assert best is not None
    best[2].save(ctx.models / 'ease.npz')
    report = {'model': 'ease', 'tuning_users': len(ctx.examples), 'best_regularization': best[1], 'max_items': max_items,
              'trials': history}
    results.write_text(json.dumps(report, indent=2))
    update_manifest(ctx.bundle, {'models': {'ease': {'regularization': best[1], 'max_items': max_items, 'file': 'models/ease.npz'}}})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--step', choices=['als', 'bpr', 'ease', 'ltr'], required=True)
    parser.add_argument('--artifacts', default='artifacts')
    parser.add_argument('--bundle', default='bundle')
    parser.add_argument('--trials', type=int, default=12)
    parser.add_argument('--ease-items', type=int, default=20000)
    args = parser.parse_args()
    if args.step == 'ltr':
        from music.models.ltr import train_ltr
        print(json.dumps(train_ltr(args.artifacts, args.bundle, Path('results/tuning_ltr.json')), indent=2))
        return
    ctx = Context(args.artifacts, args.bundle)
    results = Path(f'results/tuning_{args.step}.json')
    if args.step == 'als':
        step_als(ctx, args.trials, results)
    elif args.step == 'bpr':
        step_bpr(ctx, results)
    else:
        step_ease(ctx, results, args.ease_items)


if __name__ == '__main__':
    main()
