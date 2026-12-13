# Troubleshooting runbook

| Symptom | Check | Fix |
|---|---|---|
| `/readyz` returns 503 for more than 60 s after start | container logs: look for `Serving state ready` | Bundle missing → check `BUNDLE_URL`, `BUNDLE_TOKEN`, `BUNDLE_SHA256`; a checksum mismatch means the tarball changed. Rebuild it with `scripts/package_bundle.py` |
| `strategies` lacks `als`/`ease`/`ltr` | `bundle/models/` contents; log line `Optional models not loaded` | Re-run `python -m music.models.train --step …` and re-package; the API keeps serving hybrid, colisten and popularity meanwhile |
| p95 latency alert | Grafana "Ranking p95 by strategy" | One worker saturates at about 25 req/s. Raise `WEB_CONCURRENCY` (about 300 MB RAM per worker) or add a replica. `ltr`/`hybrid` cost the most; `colisten` costs the least |
| Many 429s | `http_requests_total{status="429"}` | Raise `MUSIC_RATE_LIMIT`, or give the customer's backend the `/v1/events` webhook instead of per-click calls |
| 5xx errors | Sentry, or logs filtered by `request_id` (every error body includes it) | The `Unhandled error` log line carries the stack trace |
| NL playlists say "rule-based parser" | `llm_calls_total{outcome}` and `llm_spend_usd_total` | Key missing or invalid, or the daily budget is reached (`LLM_DAILY_BUDGET_USD`). The fallback is intentional, so nothing is broken |
| Browser widget shows "unavailable" | browser console | Add the site's origin to `MUSIC_CORS_ORIGINS` |
| Tenant 404 | `tenants/<id>.yaml` exists and `bundle_dir` points at a built bundle | Re-run `music onboard … --tenant <id>` |
| Retrain did not promote | `bundle/models/history.json` | Expected when the challenger is not better by the margin; the champion keeps serving |

**Rollback:** every deploy is a tagged image (`ghcr.io/<repo>-api:<sha>`); redeploy the previous SHA. Promoted models keep a timestamped `als.*.bak.npz` beside them.
