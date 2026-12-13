"""Simulated online experiments on logged data (replay), before any real traffic.

1. A/B power: how many users per arm a classic A/B test needs to detect the
   offline Recall@10 difference between the baseline and a challenger.
2. Team-draft interleaving: both rankers contribute to one list per user; the
   held-out song plays the role of the click. Interleaving is known to need far
   fewer users; this script estimates by how much on our data.

    python scripts/simulate_experiment.py --challenger ltr --users 2000
"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np

from music.eval.harness import build_methods
from music.eval.protocol import sample_examples
from music.serving.fast_engine import FastHybridEngine

Z_ALPHA, Z_BETA = 1.959964, 0.841621  # two-sided 5%, 80% power


def ab_users_per_arm(p1, p2):
    if p1 == p2:
        return None
    pbar = (p1 + p2) / 2
    n = (Z_ALPHA * math.sqrt(2 * pbar * (1 - pbar)) + Z_BETA * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / (p1 - p2) ** 2
    return math.ceil(n)


def team_draft(a, b, k, rng):
    result, teams, ia, ib = [], {}, 0, 0
    count_a = count_b = 0
    while len(result) < k and (ia < len(a) or ib < len(b)):
        pick_a = count_a < count_b or (count_a == count_b and rng.random() < .5)
        source, index = (a, ia) if pick_a else (b, ib)
        while index < len(source) and source[index] in teams:
            index += 1
        if index >= len(source):
            pick_a = not pick_a
            source, index = (a, ia) if pick_a else (b, ib)
            while index < len(source) and source[index] in teams:
                index += 1
            if index >= len(source):
                break
        item = source[index]
        teams[item] = 'A' if pick_a else 'B'
        result.append(item)
        if pick_a: ia, count_a = index + 1, count_a + 1
        else: ib, count_b = index + 1, count_b + 1
    return result, teams


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--artifacts', default='artifacts')
    parser.add_argument('--bundle', default='bundle')
    parser.add_argument('--baseline', default='colisten')
    parser.add_argument('--challenger', default='ltr')
    parser.add_argument('--users', type=int, default=2000)
    parser.add_argument('--output', default='results/experiment_simulation.json')
    args = parser.parse_args()
    engine = FastHybridEngine(args.bundle)
    listeners = np.load(Path(args.bundle) / 'popularity.npz')['listeners']
    methods = build_methods(engine, Path(args.bundle), listeners)
    examples, digest = sample_examples(args.artifacts, 'test', args.users, 43)
    rng = random.Random(0)
    hits_a, hits_b, outcomes = [], [], []
    for example in examples:
        a = methods[args.baseline](list(example.seeds))
        b = methods[args.challenger](list(example.seeds))
        hits_a.append(example.target in a[:10]); hits_b.append(example.target in b[:10])
        merged, teams = team_draft(a, b, 10, rng)
        outcomes.append(teams.get(example.target) if example.target in merged else None)
    pa, pb = float(np.mean(hits_a)), float(np.mean(hits_b))
    wins_b, wins_a = outcomes.count('B'), outcomes.count('A')
    decisive = wins_a + wins_b
    share = wins_b / decisive if decisive else .5
    # Users needed for the interleaving sign test: n_decisive ≈ ((z_a·0.5 + z_b·sqrt(s(1−s))) / (s − 0.5))²
    needed_decisive = math.ceil(((Z_ALPHA * .5 + Z_BETA * math.sqrt(share * (1 - share))) / (share - .5)) ** 2) if share != .5 else None
    decisive_rate = decisive / len(examples)
    report = {
        'test_users': len(examples), 'test_user_digest': digest, 'baseline': args.baseline, 'challenger': args.challenger,
        'offline_recall_at_10': {args.baseline: pa, args.challenger: pb},
        'ab_test_users_per_arm_for_80pct_power': ab_users_per_arm(pa, pb),
        'interleaving': {'challenger_wins': wins_b, 'baseline_wins': wins_a, 'ties_or_no_click': len(examples) - decisive,
                         'challenger_win_share': share,
                         'users_needed_for_80pct_power': math.ceil(needed_decisive / decisive_rate) if needed_decisive and decisive_rate else None},
        'assumptions': ['A "click" is the held-out test song appearing in the list; real clicks are noisier and more frequent.',
                        'Power: two-sided α = 0.05, 80% power; A/B uses a two-proportion z-test on per-user hit rate.',
                        'Replay on logged data cannot capture how users react to the new list (presentation and feedback effects).'],
    }
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ('offline_recall_at_10', 'ab_test_users_per_arm_for_80pct_power', 'interleaving')}, indent=2))


if __name__ == '__main__':
    main()
