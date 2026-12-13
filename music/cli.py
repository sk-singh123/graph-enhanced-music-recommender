"""Commands are separate so opening the app never reruns preparation."""
import argparse
import csv
import json
import logging
import sqlite3
from pathlib import Path


def metadata_catalog(raw, root):
    """Content-only fallback for machines without Spark. No fake listener evidence."""
    from music.data import clean_song
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    temporary = root / 'catalog.building.sqlite'
    temporary.unlink(missing_ok=True)
    db = sqlite3.connect(temporary)
    db.executescript('CREATE TABLE songs(id TEXT PRIMARY KEY,name TEXT,artist TEXT,body TEXT); CREATE TABLE neighbors(source TEXT,target TEXT,score REAL,PRIMARY KEY(source,target)); CREATE TABLE popularity(id TEXT PRIMARY KEY,listeners INTEGER,total_plays REAL);')
    with db, (Path(raw) / 'Music Info.csv').open(encoding='utf-8-sig', newline='') as stream:
        # Stable lexical metadata tie-break matches the full pipeline's intent.
        rows = sorted(csv.DictReader(stream), key=lambda row: json.dumps(row, sort_keys=True))
        for row in rows:
            song = clean_song(row)
            if song['track_id']:
                db.execute('INSERT OR IGNORE INTO songs VALUES (?,?,?,?)', (song['track_id'],song['name'],song['artist'],json.dumps(song)))
    db.close()
    temporary.replace(root / 'catalog.sqlite')
    (root / 'catalog_mode.json').write_text(json.dumps({'mode':'content_only', 'reason':'Metadata-only startup; run the Spark pipeline for listening evidence.'}, indent=2))


def main():
    parser = argparse.ArgumentParser(description='Prepare and measure the music recommender.')
    parser.add_argument('command', choices=['inspect','inspect-local','process','catalog','metadata-catalog','graph','evaluate','benchmark','compare','bundle','serve','onboard'])
    parser.add_argument('--raw', default='data/raw')
    parser.add_argument('--output', default='artifacts')
    parser.add_argument('--fraction', type=float, default=1)
    parser.add_argument('--users', type=int, default=100)
    parser.add_argument('--split', choices=['validation','test'], default='test')
    parser.add_argument('--with-graph', action='store_true')
    parser.add_argument('--replace-graph', action='store_true')
    parser.add_argument('--resume-graph', action='store_true')
    parser.add_argument('--reuse-full', help='Use measurements and tables from this completed 100% run during benchmarking')
    parser.add_argument('--bundle', default='bundle', help='Serving bundle directory (bundle/serve)')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--catalog', help='onboard: customer catalogue CSV')
    parser.add_argument('--interactions', help='onboard: optional listening CSV (user_id, track_id, plays)')
    parser.add_argument('--tenant', help='onboard: also write tenants/<tenant>.yaml')
    parser.add_argument('--portable-parquet', action='store_true', help='Stream Spark output through local Arrow batches when Windows Hadoop cannot write files')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    root = Path(args.output); root.mkdir(parents=True, exist_ok=True)
    if args.command == 'inspect':
        from music.inspection import inspect_spark
        result = inspect_spark(args.raw, root)
    elif args.command == 'inspect-local':
        from music.data import inspect
        result = inspect(args.raw, root)
    elif args.command == 'process':
        if not 0 < args.fraction <= 1: parser.error('--fraction must be greater than 0 and at most 1')
        from music.pipeline import run
        result = run(args.raw, root, args.fraction, portable=args.portable_parquet)
    elif args.command == 'catalog':
        from music.store import build
        result = build(root, root / 'catalog.sqlite')
    elif args.command == 'metadata-catalog': result = metadata_catalog(args.raw, root)
    elif args.command == 'bundle':
        from music.serving.bundle import build_bundle
        result = build_bundle(root / 'catalog.sqlite', args.bundle)
    elif args.command == 'onboard':
        if not args.catalog:
            parser.error('onboard needs --catalog')
        from music.fde.onboard import OnboardingError, onboard
        try:
            report = onboard(Path(args.catalog), Path(args.interactions) if args.interactions else None, Path(args.bundle), args.tenant)
        except OnboardingError as exc:
            parser.exit(2, f'Onboarding stopped: {exc}\n')
        print('\n'.join(report['summary']))
        print(f"Bundle ready in {report['bundle']} ({report['seconds']} s). Report: {report['bundle']}/onboarding_report.json")
        return
    elif args.command == 'serve':
        import os

        import uvicorn
        os.environ.setdefault('MUSIC_BUNDLE_DIR', args.bundle)
        uvicorn.run('music.api.app:create_app', factory=True, host='0.0.0.0', port=args.port)  # noqa: S104
        return
    elif args.command == 'graph':
        from music.graph import import_graph
        result = import_graph(root, args.replace_graph, args.resume_graph)
    elif args.command == 'evaluate':
        from music.evaluation import evaluate
        graph = None
        try:
            if args.with_graph:
                from music.graph import MusicGraph
                graph = MusicGraph()
            result = evaluate(root, args.users, args.split, graph)
        finally:
            if graph: graph.close()
    elif args.command == 'benchmark':
        from music.benchmark import benchmark
        result = benchmark(args.raw, root, args.portable_parquet, args.reuse_full)
    else:
        from music.benchmark import compare_aggregation
        result = compare_aggregation(args.raw, root / 'comparison.json')
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
