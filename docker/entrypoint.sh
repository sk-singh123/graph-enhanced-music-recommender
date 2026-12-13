#!/bin/sh
# Fetch the private bundle if needed, build the synthetic demo tenant, then serve.
set -e
python scripts/fetch_bundle.py
if [ ! -f tenants/bundles/demo-radio/manifest.json ]; then
  python -m music.cli onboard --catalog examples/sample_catalog.csv --interactions examples/sample_interactions.csv \
    --bundle tenants/bundles/demo-radio >/dev/null
fi
exec uvicorn music.api.app:create_app --factory --host 0.0.0.0 --port "${PORT:-8000}" \
  --workers "${WEB_CONCURRENCY:-1}" --proxy-headers --forwarded-allow-ips='*' --no-access-log
