"""Pack the serving bundle into bundle.tar.gz and print its SHA-256 for BUNDLE_SHA256.

    python scripts/package_bundle.py --bundle bundle --output dist/bundle.tar.gz
"""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--bundle', default='bundle')
parser.add_argument('--output', default='dist/bundle.tar.gz')
args = parser.parse_args()
bundle, output = Path(args.bundle), Path(args.output)
output.parent.mkdir(parents=True, exist_ok=True)
with tarfile.open(output, 'w:gz') as archive:
    for path in sorted(p for p in bundle.rglob('*') if p.is_file()):
        archive.add(path, arcname=str(path.relative_to(bundle)))
digest = hashlib.sha256(output.read_bytes()).hexdigest()
manifest = json.loads((bundle / 'manifest.json').read_text())
print(json.dumps({'file': str(output), 'bytes': output.stat().st_size, 'sha256': digest,
                  'bundle_total_bytes': manifest.get('total_bytes'), 'core_hash': manifest.get('core_hash')}, indent=2))
