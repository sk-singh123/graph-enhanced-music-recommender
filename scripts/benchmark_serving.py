"""Compare request latency: SQLite engine vs in-memory bundle engine.

Uses the evaluation protocol's test users (distinct five-song baskets) and
clears per-request caches before each call so repeated requests cannot flatter
either engine. Also re-checks that both engines return identical lists.

    python scripts/benchmark_serving.py --artifacts artifacts --bundle bundle --users 200
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from music.engine import RecommendationEngine
from music.serving.fast_engine import FastHybridEngine
from music.upgrade_evaluation import sample_users


def timed(engine, examples):
    times, outputs = [], []
    for seeds, _ in examples:
        engine.evidence.cache_clear(); engine.sound_scores.cache_clear(); engine.neighbors.cache_clear()
        started = time.perf_counter()
        rows = engine.recommend(seeds)
        times.append(time.perf_counter() - started)
        outputs.append([r['song']['track_id'] for r in rows])
    return times, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', default='artifacts')
    parser.add_argument('--bundle', default='bundle')
    parser.add_argument('--users', type=int, default=200)
    parser.add_argument('--output', default='results/serving_benchmark.json')
    args = parser.parse_args()
    root = Path(args.artifacts)
    examples, digest = sample_users(root, 'test', args.users, 43)
    started = time.perf_counter(); old = RecommendationEngine(root / 'catalog.sqlite'); old_load = time.perf_counter() - started
    started = time.perf_counter(); new = FastHybridEngine(args.bundle); new_load = time.perf_counter() - started
    old_times, old_out = timed(old, examples)
    new_times, new_out = timed(new, examples)
    identical = sum(a == b for a, b in zip(old_out, new_out))
    summary = lambda t: {'median_ms': round(float(np.median(t)) * 1000, 1), 'p95_ms': round(float(np.percentile(t, 95)) * 1000, 1),
                         'max_ms': round(float(np.max(t)) * 1000, 1)}
    report = {
        'requests': len(examples), 'test_user_digest': digest, 'sampling_seed': 43,
        'sqlite_engine': {**summary(old_times), 'index_load_seconds': round(old_load, 2)},
        'bundle_engine': {**summary(new_times), 'index_load_seconds': round(new_load, 2)},
        'identical_ranked_lists': identical,
        'speedup_p95': round(float(np.percentile(old_times, 95) / np.percentile(new_times, 95)), 1),
        'machine': {'python': platform.python_version(), 'processor': platform.machine(), 'cpus': __import__('os').cpu_count()},
        'scope': 'Ranking only, caches cleared per request, five training songs per test user. Excludes HTTP, network and browser time.',
    }
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
