"""CI guard: onboard the synthetic sample, evaluate leave-one-out, compare to a baseline.

Runs without private data, so it can gate every pull request and run nightly.
Fails if Recall@10 of any method drops below the stored baseline by more than
the bootstrap 95% half-width (or --tolerance, whichever is larger).

    python scripts/regression_check.py              # check
    python scripts/regression_check.py --update     # rewrite the baseline after an intended change
"""
import argparse
import csv
import json
import random
import tempfile
from pathlib import Path

import numpy as np

from music.api.state import AppState
from music.config import Settings
from music.eval.protocol import per_example
from music.fde.onboard import onboard
from music.serving.strategies import RankRequest

BASELINE = Path('results/sample_regression_baseline.json')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--update', action='store_true')
    parser.add_argument('--tolerance', type=float, default=.03)
    args = parser.parse_args()
    with open('examples/sample_interactions.csv', newline='') as stream:
        rows = list(csv.DictReader(stream))
    by_user = {}
    for row in rows:
        by_user.setdefault(row['user_id'], []).append(row)
    rng = random.Random(0)
    held_out = {}
    train_rows = []
    for user, items in sorted(by_user.items()):
        tracks = list(dict.fromkeys(r['track_id'] for r in items))
        if len(tracks) >= 6 and rng.random() < .3:
            held_out[user] = (tracks[:5], tracks[-1])
            train_rows += [r for r in items if r['track_id'] != tracks[-1]]
        else:
            train_rows += items
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with (tmp / 'train.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['user_id', 'track_id', 'plays']); writer.writeheader(); writer.writerows(train_rows)
        onboard(Path('examples/sample_catalog.csv'), tmp / 'train.csv', tmp / 'bundle')
        state = AppState.load(Settings(bundle_dir=tmp / 'bundle'))
        results = {}
        for name in ('colisten', 'hybrid', 'als', 'popularity'):
            strategy = state.registry.get(name)
            hits = [per_example([r['song']['track_id'] for r in strategy.recommend(state.engine, RankRequest(tuple(seeds), variety=0))],
                                target)['recall'] for seeds, target in held_out.values() if target in state.engine.songs]
            hits = np.asarray(hits)
            boot = np.random.default_rng(0).choice(hits, (2000, len(hits))).mean(axis=1)
            results[name] = {'recall_at_10': float(hits.mean()), 'ci_half_width': float((np.percentile(boot, 97.5) - np.percentile(boot, 2.5)) / 2),
                             'users': int(len(hits))}
    if args.update or not BASELINE.exists():
        BASELINE.write_text(json.dumps(results, indent=2)); print('Baseline written:', json.dumps(results)); return
    baseline = json.loads(BASELINE.read_text())
    failures = []
    for name, current in results.items():
        allowed = max(args.tolerance, baseline[name]['ci_half_width'])
        drop = baseline[name]['recall_at_10'] - current['recall_at_10']
        print(f"{name:10s} recall {current['recall_at_10']:.3f} (baseline {baseline[name]['recall_at_10']:.3f}, allowed drop {allowed:.3f})")
        if drop > allowed:
            failures.append(name)
    if failures:
        raise SystemExit(f"Recall regression in: {', '.join(failures)}")


if __name__ == '__main__':
    main()
