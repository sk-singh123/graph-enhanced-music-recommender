"""Champion/challenger retraining: promote a new ALS model only if it is better.

    DATABASE_URL=postgresql://... python scripts/retrain.py --artifacts artifacts --bundle bundle

1. Train a challenger with the tuned parameters on the training interactions
   plus recent likes/saves from the feedback store (as extra listeners).
2. Score champion and challenger on the same validation users (never test).
3. Promote only if NDCG@10 improves by at least --margin and recall does not drop.
Every decision is appended to bundle/models/history.json.
"""
import argparse
import datetime as dt
import json
import shutil
from pathlib import Path

import numpy as np
from scipy import sparse

from music.models.cf import ALSModel
from music.models.train import Context


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--artifacts', default='artifacts')
    parser.add_argument('--bundle', default='bundle')
    parser.add_argument('--database-url', default=None)
    parser.add_argument('--margin', type=float, default=.002)
    parser.add_argument('--output', default='results/retrain_report.json')
    args = parser.parse_args()
    ctx = Context(args.artifacts, args.bundle)
    params = json.loads(Path('results/tuning_als.json').read_text())['best_params']
    matrix = ctx.interactions.matrix
    extra_pairs = 0
    if args.database_url:
        from music.fde.feedback import FeedbackStore
        likes = [(s, t) for s, t in FeedbackStore(args.database_url).likes() if t in ctx.position]
        if likes:
            sessions = {s: i for i, s in enumerate(sorted({s for s, _ in likes}))}
            extra = sparse.csr_matrix((np.full(len(likes), np.log1p(1), dtype=np.float32),
                                       ([sessions[s] for s, _ in likes], [ctx.position[t] for _, t in likes])),
                                      shape=(len(sessions), matrix.shape[1]))
            matrix = sparse.vstack([matrix, extra]).tocsr()
            extra_pairs = len(likes)
    champion_path = ctx.models / 'als.npz'
    champion = ALSModel.load(champion_path)
    challenger = ALSModel.fit(matrix, **params)
    old, new = ctx.evaluate(champion.score), ctx.evaluate(challenger.score)
    promote = new['ndcg'] >= old['ndcg'] + args.margin and new['recall'] >= old['recall']
    decision = {'time': dt.datetime.now(dt.UTC).isoformat(timespec='seconds'), 'champion': old, 'challenger': new,
                'feedback_pairs_added': extra_pairs, 'margin': args.margin, 'promoted': promote, 'validation_users': len(ctx.examples)}
    if promote:
        shutil.copy(champion_path, ctx.models / f"als.{decision['time'].replace(':', '')}.bak.npz")
        challenger.save(champion_path)
    history_path = ctx.models / 'history.json'
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    history.append(decision)
    history_path.write_text(json.dumps(history, indent=2))
    Path(args.output).write_text(json.dumps(decision, indent=2))
    print(json.dumps(decision, indent=2))


if __name__ == '__main__':
    main()
