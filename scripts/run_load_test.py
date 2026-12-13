"""Start the API on the real bundle, run Locust headless, save results/load_test.json."""
import argparse
import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--bundle', default='bundle')
parser.add_argument('--users', default='5,20', help='Comma-separated concurrency levels')
parser.add_argument('--seconds', type=int, default=60)
parser.add_argument('--output', default='results/load_test.json')
args = parser.parse_args()

data = np.load(Path(args.bundle) / 'neighbors.npz')
with_history = np.flatnonzero(np.diff(data['indptr']) > 0)
from music.serving.bundle import load_songs  # noqa: E402

ids = list(load_songs(args.bundle))
random.seed(0)
Path('loadtest').mkdir(exist_ok=True)
Path('loadtest/seeds.json').write_text(json.dumps([ids[i] for i in random.sample(list(with_history), 500)]))
env = {**os.environ, 'MUSIC_BUNDLE_DIR': args.bundle, 'MUSIC_RATE_LIMIT': '1000000/minute',
       'MUSIC_RECOMMEND_RATE_LIMIT': '1000000/minute', 'MUSIC_LOG_LEVEL': 'WARNING'}
server = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'music.api.app:create_app', '--factory', '--port', '8765',
                           '--log-level', 'warning', '--no-access-log'], env=env)
try:
    for _ in range(120):
        try:
            if json.load(urllib.request.urlopen('http://127.0.0.1:8765/readyz'))['status'] == 'ready':
                break
        except OSError:
            time.sleep(0.5)
    levels = {}
    for users in [int(u) for u in args.users.split(',')]:
        run = subprocess.run([sys.executable, '-m', 'locust', '-f', 'loadtest/locustfile.py', '--headless', '-u', str(users),
                              '-r', '5', '-t', f'{args.seconds}s', '--host', 'http://127.0.0.1:8765', '--json', '--only-summary'],
                             capture_output=True, text=True, env=env)
        levels[users] = json.loads(run.stdout)
finally:
    server.terminate(); server.wait()

def percentile(entry, q):
    times = sorted((float(k), v) for k, v in entry['response_times'].items())
    total, seen = sum(v for _, v in times), 0
    for value, count in times:
        seen += count
        if seen >= q * total:
            return value
    return None

def summarise(stats):
    rows = {}
    for entry in stats:
        duration = entry['last_request_timestamp'] - entry['start_time'] if entry['num_requests'] else 0
        rows[entry['name']] = {'requests': entry['num_requests'], 'failures': entry['num_failures'],
                               'rps': round(entry['num_requests'] / duration, 1) if duration else 0,
                               'median_ms': percentile(entry, .5), 'p95_ms': percentile(entry, .95), 'p99_ms': percentile(entry, .99),
                               'max_ms': round(entry['max_response_time'], 1)}
    return {'endpoints': rows, 'total_requests': sum(r['requests'] for r in rows.values()),
            'total_failures': sum(r['failures'] for r in rows.values()),
            'total_rps': round(sum(r['rps'] for r in rows.values()), 1)}

report = {'tool': 'locust', 'duration_seconds_per_level': args.seconds, 'server': 'uvicorn, 1 worker',
          'cpus': os.cpu_count(), 'bundle_songs': len(ids),
          'levels': {f'{users}_users': summarise(stats) for users, stats in levels.items()},
          'scope': 'Local loopback on the build machine (2 vCPU); includes HTTP and JSON serialisation, excludes internet latency. '
                   'Wait time 0.2–1.0 s per simulated user. Locust response-time percentiles are bucketed (≈2 significant figures).'}
Path(args.output).write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
