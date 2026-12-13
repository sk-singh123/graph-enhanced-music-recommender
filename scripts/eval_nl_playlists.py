"""Check natural-language playlists against explicit expectations.

Runs the deterministic rule parser always, and the configured LLM parser when
LLM_PROVIDER/LLM_API_KEY are set. Reports constraint satisfaction, unknown-ID
rate (must be 0) and latency.

    python scripts/eval_nl_playlists.py --bundle bundle
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from music.ai.llm import client_from_settings
from music.ai.playlist import LLMParser, PlaylistBuilder, RuleParser
from music.api.state import AppState
from music.config import Settings
from music.engine import normalized


def check(result, expect, engine):
    items = [r['song'] for r in result['items']]
    failures = []
    if len(items) < expect.get('min_items', 1):
        failures.append(f"only {len(items)} items")
    if 'count' in expect and len(items) != expect['count']:
        failures.append(f"count {len(items)} != {expect['count']}")
    for key, bound in expect.items():
        if key.endswith(('_max', '_min')) and key != 'max_minutes':
            feature, side = key.rsplit('_', 1)
            bad = [s for s in items if s.get(feature) is None or (s[feature] > bound if side == 'max' else s[feature] < bound)]
            if bad:
                failures.append(f'{len(bad)} items violate {key}')
    if 'max_minutes' in expect and sum(s.get('duration_ms') or 0 for s in items) > expect['max_minutes'] * 60000:
        failures.append('over time budget')
    if 'seed_artist' in expect:
        seeds = [engine.songs[k] for k in result.get('seeds', [])]
        if not any(normalized(s['artist']) == normalized(expect['seed_artist']) for s in seeds):
            failures.append('named artist not used as a seed')
    unknown = sum(s['track_id'] not in engine.songs for s in items)
    return failures, unknown


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle', default='bundle')
    parser.add_argument('--cases', default='eval/nl_playlist_cases.jsonl')
    parser.add_argument('--output', default='results/nl_playlist_eval.json')
    args = parser.parse_args()
    settings = Settings.from_env().model_copy(update={'bundle_dir': Path(args.bundle)})
    state = AppState.load(settings)
    cases = [json.loads(line) for line in Path(args.cases).read_text().splitlines() if line.strip()]
    parsers = {'rules': RuleParser(state.engine)}
    client = client_from_settings(settings)
    if client is not None and client.provider != 'mock':
        parsers[f'llm:{client.provider}'] = LLMParser(client, parsers['rules'])
    report = {'cases': len(cases), 'parsers': {},
              'history': ['First run: rule parser passed 18/20 (90%), 0 unknown IDs. Fixed afterwards: comparatives such as "calmer", and '
                          'a named song missing from the catalogue now seeds with that artist instead of a cover by another artist.']}
    for name, chosen in parsers.items():
        builder = PlaylistBuilder(state.engine, state.extras.get('semantic'), state.registry, chosen)
        rows, unknown_total, items_total, times = [], 0, 0, []
        for case in cases:
            started = time.perf_counter()
            result = builder.build(case['prompt'], 10, state.listeners)
            times.append(time.perf_counter() - started)
            failures, unknown = check(result, case['expect'], state.engine)
            unknown_total += unknown; items_total += len(result['items'])
            rows.append({'prompt': case['prompt'], 'passed': not failures, 'failures': failures, 'items': len(result['items']),
                         'interpreted': result['intent'].model_dump(exclude_none=True, exclude_defaults=True)})
        report['parsers'][name] = {
            'pass_rate': sum(r['passed'] for r in rows) / len(rows), 'unknown_track_ids': unknown_total, 'items_returned': items_total,
            'median_ms': round(float(np.median(times)) * 1000, 1), 'p95_ms': round(float(np.percentile(times, 95)) * 1000, 1),
            'cases': rows}
        if name.startswith('llm'):
            report['parsers'][name]['estimated_spend_usd'] = round(client.budget.spent, 4)
    if len(parsers) == 1:
        report['llm_status'] = 'not measured: no LLM provider/key configured in this environment'
    Path(args.output).write_text(json.dumps(report, indent=2))
    for name, values in report['parsers'].items():
        print(f"{name}: pass {values['pass_rate']:.0%}, unknown ids {values['unknown_track_ids']}, p95 {values['p95_ms']} ms")
        for row in values['cases']:
            if not row['passed']:
                print('   FAIL', row['prompt'], row['failures'])


if __name__ == '__main__':
    main()
