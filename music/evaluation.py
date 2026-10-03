"""Held-out evaluation with no interaction-derived test evidence in ranking."""
import json
import math
import sqlite3
import time
from pathlib import Path
from music.scoring import recommend, content
from music.store import Catalog, parquet_rows, training_fingerprint


def metrics(predicted, expected, k=10):
    ranked = list(dict.fromkeys(predicted))[:k]
    expected = set(expected)
    if not expected: return {'recall_at_10': 0, 'ndcg_at_10': 0}
    hits = [i for i, key in enumerate(ranked) if key in expected]
    ideal = sum(1/math.log2(i+2) for i in range(min(k, len(expected))))
    return {'recall_at_10': len(hits)/len(expected), 'ndcg_at_10': sum(1/math.log2(i+2) for i in hits)/ideal}


def evaluate(root, max_users=100, split='test', graph=None):
    root = Path(root)
    if graph:
        if not graph.matches_training(training_fingerprint(root)):
            raise ValueError('Graph does not match this evaluation directory. Import its training partition first.')
    database = sqlite3.connect(root / 'evaluation_work.sqlite')
    database.executescript('DROP TABLE IF EXISTS interactions; CREATE TABLE interactions(user_id TEXT,track_id TEXT,split TEXT,PRIMARY KEY(user_id,track_id));')
    with database:
        database.executemany('INSERT INTO interactions VALUES (:user_id,:track_id,:split)', parquet_rows(root / 'interactions'))
    database.execute('CREATE INDEX IF NOT EXISTS split_users ON interactions(split,user_id)')
    eligible = database.execute('SELECT count(DISTINCT user_id) FROM interactions WHERE split=?', (split,)).fetchone()[0]
    users = [r[0] for r in database.execute('SELECT DISTINCT user_id FROM interactions WHERE split=? ORDER BY user_id LIMIT ?', (split, max_users))]
    methods = ['popularity', 'content', 'listening', 'content_listening'] + (['hybrid'] if graph else [])
    catalog = Catalog(root / 'catalog.sqlite')
    fingerprint = catalog.db.execute("SELECT value FROM metadata WHERE key='training_fingerprint'").fetchone()
    if not fingerprint or fingerprint[0] != training_fingerprint(root):
        catalog.close(); database.close()
        raise ValueError('The serving catalog is from another training run. Rebuild it before evaluation.')
    totals = {method: {'recall_at_10': 0, 'ndcg_at_10': 0, 'seconds': 0, 'returned': 0, 'diversity': 0, 'diversity_users': 0} for method in methods}
    coverage = {method: set() for method in methods}
    try:
        for user in users:
            seeds = [r[0] for r in database.execute("SELECT track_id FROM interactions WHERE user_id=? AND split='train' ORDER BY track_id", (user,))]
            expected = {r[0] for r in database.execute('SELECT track_id FROM interactions WHERE user_id=? AND split=?', (user, split))}
            assert not set(seeds) & expected
            for method in methods:
                started = time.perf_counter()
                result = recommend(catalog, seeds, 10, graph=graph, method=method)
                total = totals[method]
                total['seconds'] += time.perf_counter()-started
                predicted = [row['song']['track_id'] for row in result]
                for key, value in metrics(predicted, expected).items(): total[key] += value
                total['returned'] += len(predicted)
                coverage[method].update(predicted)
                similarities = [s for i, left in enumerate(result) for right in result[i+1:] if (s := content(left['song'], right['song'])) is not None]
                if similarities:
                    total['diversity'] += sum(1-s for s in similarities)/len(similarities)
                    total['diversity_users'] += 1
        songs = catalog.db.execute('SELECT count(*) FROM songs').fetchone()[0]
        for method, total in totals.items():
            for key in ('recall_at_10', 'ndcg_at_10', 'seconds', 'returned'): total[key] /= max(1, len(users))
            total['diversity'] = total['diversity']/total['diversity_users'] if total['diversity_users'] else None
            total['catalog_coverage'] = len(coverage[method])/max(1, songs)
        result = {'split': split, 'eligible_users': eligible, 'evaluated_users': len(users), 'user_selection': 'First user IDs in lexical order; bounded evaluation, not a random population estimate',
                  'methods': totals, 'full_graph_hybrid_status': 'measured' if graph else 'not measured: Neo4j was not supplied'}
        (root / 'evaluation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        return result
    finally:
        catalog.close(); database.close()
