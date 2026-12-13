# Deployment guide

Three ways to run Sonora, from quickest to most production-like. All of them use the same API image (`Dockerfile.api`): no Java, no Spark, runs as a non-root user, with a health check.

## 1. Local, five minutes, synthetic data (no Kaggle download)

```sh
uv sync --extra serve --extra ai
uv run music onboard --catalog examples/sample_catalog.csv --interactions examples/sample_interactions.csv --bundle bundle
uv run music serve --bundle bundle          # http://localhost:8000/docs
cd frontend && npm ci && npm run dev        # http://localhost:3000
```

## 2. Customer on-premises (Docker Compose)

1. Build their bundle once: `music onboard --catalog their_songs.csv --interactions their_plays.csv --bundle bundle`. Read `bundle/onboarding_report.json` with them. It lists every data problem in plain language.
2. Create `.env` with `MUSIC_ADMIN_API_KEY` (a random 32+ character string) and `MUSIC_CORS_ORIGINS` (their site's origin).
3. `docker compose -f compose.prod.yaml up -d --build`. Add `--profile observability` for Prometheus and Grafana (port 3001; the dashboard is provisioned automatically).
4. Check `curl localhost:8000/readyz`. It reports the number of songs, the available strategies and the bundle hash.

The API container runs read-only. Feedback goes to the `feedback` volume (SQLite) or to `DATABASE_URL` (Postgres).

## 3. Hosted (free tiers)

| Piece | Service | Notes |
|---|---|---|
| API + models | Hugging Face Space (Docker) | `deploy/hf-space/README.md` lists the Space secrets; `.github/workflows/deploy.yml` pushes on every green `main` |
| Web app | Vercel | Import the repo, root directory `frontend`, env `NEXT_PUBLIC_API_URL` = the Space URL |
| Serving bundle | Private Hugging Face dataset repo or private GitHub release | `python scripts/package_bundle.py` prints the SHA-256 for `BUNDLE_SHA256`; the container downloads with `BUNDLE_TOKEN` |
| Feedback database (optional) | Neon or Supabase Postgres | set `DATABASE_URL=postgresql+psycopg://…` and add `psycopg[binary]` to the image |
| Errors (optional) | Sentry | `SENTRY_DSN` |
| Uptime | UptimeRobot / Better Stack | monitor `/healthz` |

**Why the bundle is private:** it is derived from a Kaggle dataset whose redistribution terms could not be confirmed, and the underlying Million Song Dataset data is described as non-commercial. The public image contains code and the synthetic demo catalogue only.

## Configuration reference

| Variable | Default | Purpose |
|---|---|---|
| `MUSIC_BUNDLE_DIR` | `bundle` | serving bundle directory |
| `MUSIC_TENANTS_DIR` | `tenants` | tenant YAML files |
| `MUSIC_CORS_ORIGINS` | localhost:3000 | comma-separated allowed origins |
| `MUSIC_RATE_LIMIT` / `MUSIC_RECOMMEND_RATE_LIMIT` | 120/min, 60/min | per-IP limits |
| `MUSIC_ADMIN_API_KEY` | unset (admin routes disabled) | required for `/v1/admin/*` and `/v1/events` |
| `DATABASE_URL` | `sqlite:///feedback.sqlite` | feedback events |
| `LLM_PROVIDER` / `LLM_API_KEY` / `LLM_MODEL` / `LLM_BASE_URL` | `none` | `anthropic`, `openai` (any compatible endpoint) or `mock` |
| `LLM_DAILY_BUDGET_USD` | 1.0 | estimated daily cap; above it, the rule parser is used |
| `WEB_CONCURRENCY` | 1 | uvicorn workers (one worker handled about 25 req/s in the load test) |
| `SENTRY_DSN`, `OTEL_EXPORTER_OTLP_ENDPOINT` | unset | optional error reporting and tracing |
