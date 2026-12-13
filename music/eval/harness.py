"""One harness, every method, the untouched test split.

    python -m music.eval.harness --users 2000

Writes ``results/model_evaluation.json``. Methods see only each user's seed
basket (at most five training songs); the hidden song comes from the test
split, which no training or tuning step reads.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np

from music.engine import identity, normalized
from music.eval.protocol import Example, gini, paired_bootstrap, per_example, sample_examples
from music.scoring import content
from music.serving.fast_engine import FastHybridEngine
from music.serving.strategies import PopularityStrategy, RankRequest, ScoreVectorStrategy

BASELINE = 'colisten'


def build_methods(engine, bundle: Path, listeners: np.ndarray) -> dict:
    """name -> callable(seeds) returning ranked track ids (10)."""
    methods = {
        'popularity': lambda seeds: _ids(PopularityStrategy(listeners).recommend(engine, RankRequest(tuple(seeds), variety=0))),
        'colisten': lambda seeds: _ids(engine.colisten(seeds)),
        'hybrid_pagerank': lambda seeds: _ids(engine.recommend(list(seeds), balance=.35, variety=0)),
        'hybrid_mmr': lambda seeds: _ids(engine.recommend(list(seeds), balance=.35, variety=.3)),
    }
    from music.models.ltr import CandidateFeatures, LTRModel, load_cf_models
    from music.models.serving import DESCRIPTIONS, LTRStrategy
    models = load_cf_models(bundle)
    for name, model in models.items():
        strategy = ScoreVectorStrategy(name, DESCRIPTIONS[name][0], model.score, '')
        methods[name] = (lambda s: lambda seeds: _ids(s.recommend(engine, RankRequest(tuple(seeds), variety=0))))(strategy)
    if (bundle / 'models' / 'ltr.txt').exists():
        import lightgbm as lgb
        ltr = LTRStrategy(LTRModel(lgb.Booster(model_file=str(bundle / 'models' / 'ltr.txt')),
                                   CandidateFeatures(engine, models, listeners)))
        methods['ltr'] = lambda seeds: _ids(ltr.recommend(engine, RankRequest(tuple(seeds), variety=0)))
    return methods


def _ids(rows) -> list[str]:
    return [r['song']['track_id'] for r in rows]


def list_metrics(engine, ids: list[str], example: Example, listeners_by_id: dict, max_listeners: int) -> dict:
    songs = [engine.songs[k] for k in ids]
    row = per_example(ids, example.target)
    similarities = [s for i, a in enumerate(songs) for b in songs[i + 1:] if (s := content(a, b)) is not None]
    seed_artists = {normalized(engine.songs[s]['artist']) for s in example.seeds if s in engine.songs}
    hit_artist = normalized(engine.songs[example.target]['artist']) if example.target in engine.songs else None
    row.update(
        returned=len(ids),
        similarity=float(np.mean(similarities)) if similarities else None,
        artist_variety=len({normalized(s['artist']) for s in songs}) / max(len(songs), 1),
        duplicate_rate=(len(songs) - len({identity(s) for s in songs})) / max(len(songs), 1),
        novelty=float(np.mean([1 - math.log1p(listeners_by_id.get(k, 0)) / math.log1p(max_listeners) for k in ids])) if ids else 0.0,
        serendipity=float(row['recall'] > 0 and hit_artist not in seed_artists),
    )
    return row


def summarise(rows: list[dict], exposure: Counter, catalog: int, head: set[str], times: list[float]) -> dict:
    mean = lambda key: float(np.mean([r[key] for r in rows]))
    similarities = [r['similarity'] for r in rows if r['similarity'] is not None]
    recommended = sum(exposure.values())
    return {
        'recall_at_10': mean('recall'), 'ndcg_at_10': mean('ndcg'), 'mrr_at_10': mean('mrr'),
        'map_at_10': mean('mrr'),  # one relevant song per user, so MAP@10 equals MRR@10
        'hit_rate_at_10': mean('recall'), 'returned': mean('returned'),
        'catalog_coverage': len(exposure) / catalog, 'exposure_gini': gini(np.asarray(list(exposure.values()))),
        'long_tail_share': float(sum(c for k, c in exposure.items() if k not in head) / max(recommended, 1)),
        'novelty_proxy': mean('novelty'), 'serendipity': mean('serendipity'),
        'intra_list_similarity': float(np.mean(similarities)) if similarities else None,
        'artist_variety': mean('artist_variety'), 'duplicate_rate': mean('duplicate_rate'),
        'median_ms': round(float(np.median(times)) * 1000, 2), 'p95_ms': round(float(np.percentile(times, 95)) * 1000, 2),
    }


def segment_of(example: Example, listeners_by_id: dict, cuts: tuple[float, float]) -> tuple[str, str]:
    activity = 'light (≤5 songs)' if example.history <= 5 else 'medium (6–15)' if example.history <= 15 else 'heavy (>15)'
    count = listeners_by_id.get(example.target, 0)
    popularity = 'head (top 10%)' if count >= cuts[0] else 'torso (next 40%)' if count >= cuts[1] else 'tail (bottom 50%)'
    return activity, popularity


def run(artifacts: str, bundle: str, users: int, seed: int, output: Path) -> dict:
    started = time.perf_counter()
    bundle_path = Path(bundle)
    engine = FastHybridEngine(bundle_path)
    listeners = np.load(bundle_path / 'popularity.npz')['listeners']
    listeners_by_id = {engine.id_list[i]: int(c) for i, c in enumerate(listeners) if c > 0}
    with_history = np.sort(listeners[listeners > 0])[::-1]
    cuts = (with_history[int(.1 * len(with_history))], with_history[int(.5 * len(with_history))])
    head = {engine.id_list[i] for i in np.argsort(-listeners)[:int(.2 * (listeners > 0).sum())]}
    methods = build_methods(engine, bundle_path, listeners)
    examples, digest = sample_examples(artifacts, 'test', users, seed)
    max_listeners = int(listeners.max())

    records: dict[str, list[dict]] = {name: [] for name in methods}
    exposures = {name: Counter() for name in methods}
    times = {name: [] for name in methods}
    for number, example in enumerate(examples, 1):
        order = list(methods)
        order = order[number % len(order):] + order[:number % len(order)]  # rotate to spread cache effects
        for name in order:
            begun = time.perf_counter()
            ids = methods[name](list(example.seeds))
            times[name].append(time.perf_counter() - begun)
            records[name].append(list_metrics(engine, ids, example, listeners_by_id, max_listeners))
            exposures[name].update(ids)
        if number % 250 == 0:
            print(f'{number}/{len(examples)} users', flush=True)

    report = {
        'protocol': 'Hash-sampled test users (seed 43; the first 500 are the October study users). Seeds: at most five training '
                    'songs per user chosen by hash. One hidden test song per user. Models tuned on validation users only.',
        'test_users': len(examples), 'test_user_digest': digest, 'baseline': BASELINE,
        'methods': {n: summarise(records[n], exposures[n], len(engine.songs), head, times[n]) for n in methods},
        'october_500_users': {n: {'recall_at_10': float(np.mean([r['recall'] for r in records[n][:500]])),
                                  'ndcg_at_10': float(np.mean([r['ndcg'] for r in records[n][:500]]))} for n in methods},
        'vs_baseline': {}, 'segments': {}, 'cold_start': {},
    }
    base = records[BASELINE]
    for name in methods:
        if name != BASELINE:
            report['vs_baseline'][name] = {
                metric: paired_bootstrap(np.array([r[key] for r in base]), np.array([r[key] for r in records[name]]))
                for metric, key in (('recall_at_10', 'recall'), ('ndcg_at_10', 'ndcg'))}
    # Segments: who does each method help?
    labels = [segment_of(e, listeners_by_id, cuts) for e in examples]
    for axis, index in (('user_activity', 0), ('target_popularity', 1)):
        groups = sorted({lab[index] for lab in labels})
        report['segments'][axis] = {
            group: {'users': sum(lab[index] == group for lab in labels),
                    **{n: round(float(np.mean([r['recall'] for r, lab in zip(records[n], labels) if lab[index] == group])), 4)
                       for n in methods}} for group in groups}
    # Cold start: listeners who give only one or three songs.
    for k in (1, 3):
        subset = [e for e in examples if len(e.seeds) >= k]
        report['cold_start'][f'{k}_seed'] = {
            n: float(np.mean([per_example(fn(list(e.seeds[:k])), e.target)['recall'] for e in subset])) for n, fn in methods.items()}
    unseen_targets = sum(listeners_by_id.get(e.target, 0) == 0 for e in examples)
    report['cold_start']['targets_without_training_listeners'] = unseen_targets
    report['limitations'] = [
        'Offline estimate: one hidden song per user; a miss is not proof the list was bad.',
        'Five-seed baskets mirror the app; models never see the rest of a test user\'s history.',
        'EASE models the 20,000 most-listened songs; others can only be reached by other methods.',
        'Latency is single-process ranking time on a 2-vCPU build machine; it excludes HTTP.',
        'Novelty is a popularity-based proxy, not observed satisfaction. Serendipity counts hits by an artist absent from the seeds.',
    ]
    report['seconds'] = round(time.perf_counter() - started, 1)
    output.write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--artifacts', default='artifacts')
    parser.add_argument('--bundle', default='bundle')
    parser.add_argument('--users', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=43)
    parser.add_argument('--output', default='results/model_evaluation.json')
    args = parser.parse_args()
    report = run(args.artifacts, args.bundle, args.users, args.seed, Path(args.output))
    for name, values in sorted(report['methods'].items(), key=lambda kv: -kv[1]['ndcg_at_10']):
        print(f"{name:16s} recall {values['recall_at_10']:.3f}  ndcg {values['ndcg_at_10']:.4f}  p95 {values['p95_ms']} ms")
    try:
        from music.models.train import tracked
        with tracked('test-evaluation', {'users': args.users, 'seed': args.seed}) as mlflow:
            if mlflow:
                for name, values in report['methods'].items():
                    mlflow.log_metrics({f'{name}_recall_at_10': values['recall_at_10'], f'{name}_ndcg_at_10': values['ndcg_at_10']})
    except Exception as exc:  # noqa: BLE001
        print('tracking skipped:', exc)


if __name__ == '__main__':
    main()
