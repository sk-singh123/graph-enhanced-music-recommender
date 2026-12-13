"""Smoke-test a deployed API from outside and record latency.

    python scripts/live_smoke.py --url https://your-space.hf.space --output results/live_smoke.json

Standard library only, so it runs on any CI runner. The first request after a
sleep is reported separately as a cold start.
"""
import argparse
import datetime as dt
import json
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path


def call(url, body=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, headers={'content-type': 'application/json'}, method='POST' if body else 'GET')
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - URL is the operator's own deployment
        payload = json.loads(response.read())
    return payload, (time.perf_counter() - started) * 1000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', required=True)
    parser.add_argument('--wait', type=int, default=0, help='Seconds to wait for /readyz')
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--output')
    args = parser.parse_args()
    base = args.url.rstrip('/')
    deadline, cold_ms, ready = time.time() + args.wait, None, None
    while True:
        try:
            ready, cold_ms = call(f'{base}/readyz', timeout=120)
            if ready.get('status') == 'ready':
                break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            if time.time() > deadline:
                raise SystemExit(f'API not ready: {exc}') from exc
        time.sleep(10)
    search, _ = call(f'{base}/v1/search?q=love%20story')
    seed = search['results'][0]['track_id']
    checks, timings = {}, {}
    for name, path, body in [('search', '/v1/search?q=hello', None),
                             ('hybrid', '/v1/recommendations', {'seeds': [seed], 'count': 10}),
                             ('colisten', '/v1/recommendations', {'seeds': [seed], 'strategy': 'colisten'}),
                             *([('ltr', '/v1/recommendations', {'seeds': [seed], 'strategy': 'ltr'})] if 'ltr' in ready['strategies'] else []),
                             ('natural_playlist', '/v1/playlists/natural', {'prompt': 'calm acoustic songs for 20 minutes', 'count': 5})]:
        samples = []
        for _ in range(args.repeats):
            payload, ms = call(base + path, body)
            samples.append(ms)
        items = payload.get('items', payload.get('results', []))
        checks[name] = bool(items)
        timings[name] = {'median_ms': round(statistics.median(samples), 1), 'max_ms': round(max(samples), 1), 'n': len(samples)}
    report = {'url': base, 'checked_at': dt.datetime.now(dt.UTC).isoformat(timespec='seconds'), 'first_readyz_ms': round(cold_ms, 1),
              'strategies': ready['strategies'], 'songs': ready['songs'], 'checks_passed': checks, 'latency_from_client': timings,
              'scope': 'Measured from the machine running this script, including internet latency.'}
    print(json.dumps(report, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2))
    if not all(checks.values()):
        raise SystemExit('A smoke check returned no items')


if __name__ == '__main__':
    main()
