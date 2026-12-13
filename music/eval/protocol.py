"""Evaluation protocol shared by every method (unchanged from the October study).

Users are drawn by a salted SHA-256 hash, so the first *n* of a larger sample
are exactly the users of a smaller one. Each user keeps at most five training
songs as the seed basket (chosen by hash, never the hidden song) and has one
held-out song in the requested split.
"""
from __future__ import annotations

import hashlib
import heapq
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds

from music.store import parquet_rows


def sample_key(user: str, seed: int) -> str:
    return hashlib.sha256(f'{seed}:{user}'.encode()).hexdigest()


@dataclass(frozen=True)
class Example:
    user: str
    seeds: tuple[str, ...]
    target: str
    history: int  # number of training songs this user has


def sample_examples(root: str | Path, split: str, count: int, seed: int, max_seeds: int = 5,
                    exclude_users: set[str] | None = None) -> tuple[list[Example], str]:
    root = Path(root)
    exclude_users = exclude_users or set()
    rows = (r for r in parquet_rows(root / 'interactions' / f'split={split}') if r['user_id'] not in exclude_users)
    selected = heapq.nsmallest(count, rows, key=lambda r: (sample_key(r['user_id'], seed), r['user_id']))
    targets = {r['user_id']: r['track_id'] for r in selected}
    observed: dict[str, list[str]] = {user: [] for user in targets}
    training = ds.dataset(root / 'interactions' / 'split=train', format='parquet')
    for batch in training.to_batches(columns=['user_id', 'track_id'], filter=ds.field('user_id').isin(list(targets))):
        for row in batch.to_pylist():
            observed[row['user_id']].append(row['track_id'])
    examples = []
    for user, target in targets.items():
        seeds = sorted(observed[user], key=lambda k: (sample_key(user + ':' + k, seed), k))[:max_seeds]
        if target in seeds:
            raise ValueError('A held-out song was found in the training seeds.')
        examples.append(Example(user, tuple(seeds), target, len(observed[user])))
    digest = hashlib.sha256('\n'.join(sorted(targets)).encode()).hexdigest()
    return examples, digest


# ------------------------------------------------------------------ metrics
def rank_of(predicted: list[str], target: str, k: int = 10) -> int | None:
    ranked = list(dict.fromkeys(predicted))[:k]
    return ranked.index(target) + 1 if target in ranked else None


def per_example(predicted: list[str], target: str, k: int = 10) -> dict:
    rank = rank_of(predicted, target, k)
    return {'recall': float(rank is not None), 'ndcg': 1 / math.log2(rank + 1) if rank else 0.0, 'mrr': 1 / rank if rank else 0.0}


def gini(counts: np.ndarray) -> float:
    """Exposure inequality over recommended songs (0 = equal, 1 = one song)."""
    values = np.sort(counts[counts > 0].astype(float))
    if len(values) == 0:
        return 0.0
    n = len(values)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(values) / (n * values.sum()))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, rounds: int = 5000, seed: int = 0) -> dict:
    """CI for mean(b − a) over the same users, plus a two-sided bootstrap p-value."""
    rng = np.random.default_rng(seed)
    delta = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    samples = rng.choice(delta, size=(rounds, len(delta)), replace=True).mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    p = 2 * min((samples <= 0).mean(), (samples >= 0).mean())
    return {'mean_difference': float(delta.mean()), 'ci95': [float(low), float(high)], 'p_value': float(min(1.0, p))}
