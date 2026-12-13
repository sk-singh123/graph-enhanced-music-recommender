"""Build the semantic index into a serving bundle.

    python -m music.ai.build_index --bundle bundle
"""
import argparse
import json
import time

from music.ai.search import SemanticIndex
from music.serving.bundle import load_songs, update_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', default='bundle')
    args = parser.parse_args()
    started = time.perf_counter()
    index = SemanticIndex.build(load_songs(args.bundle))
    info = index.save(args.bundle)
    info['build_seconds'] = round(time.perf_counter() - started, 1)
    update_manifest(args.bundle, {'models': {'semantic': info}})
    print(json.dumps(info))


if __name__ == '__main__':
    main()
