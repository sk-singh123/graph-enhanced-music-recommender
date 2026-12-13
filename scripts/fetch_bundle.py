"""Download and verify the serving bundle at container start.

    BUNDLE_URL=https://huggingface.co/datasets/<you>/sonora-bundle/resolve/main/bundle.tar.gz \
    BUNDLE_SHA256=<sha256 of the tarball> BUNDLE_TOKEN=<read token, optional> python scripts/fetch_bundle.py

The bundle is derived from a dataset whose licence restricts redistribution, so
it is stored privately and fetched with a token instead of being baked into a
public image.
"""
import hashlib
import os
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path


def main() -> int:
    target = Path(os.environ.get('MUSIC_BUNDLE_DIR', 'bundle'))
    if (target / 'manifest.json').exists():
        print(f'Bundle already present at {target}')
        return 0
    url = os.environ.get('BUNDLE_URL')
    if not url:
        print('BUNDLE_URL is not set and no bundle is present.', file=sys.stderr)
        return 1
    request = urllib.request.Request(url)
    if token := os.environ.get('BUNDLE_TOKEN'):
        request.add_header('Authorization', f'Bearer {token}')
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(suffix='.tar.gz', delete=False) as tmp, \
            urllib.request.urlopen(request, timeout=300) as response:  # noqa: S310 - URL comes from deployment config
        while chunk := response.read(1 << 20):
            digest.update(chunk); tmp.write(chunk)
    expected = os.environ.get('BUNDLE_SHA256')
    if expected and digest.hexdigest() != expected:
        print(f'Checksum mismatch: got {digest.hexdigest()}', file=sys.stderr)
        return 1
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tmp.name) as archive:
        archive.extractall(target, filter='data')  # 'data' filter blocks path traversal and links
    os.unlink(tmp.name)
    print(f'Bundle {digest.hexdigest()[:12]} extracted to {target}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
