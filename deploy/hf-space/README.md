---
title: Sonora Music API
emoji: 🎵
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 8000
pinned: false
short_description: Explainable hybrid and trained-model music recommendations
---

FastAPI service for the Sonora music recommender. Interactive docs at `/docs`.
Source, evaluation and limitations: see the GitHub repository.

Required Space secrets: `BUNDLE_URL`, `BUNDLE_TOKEN` (read token for the private bundle),
`BUNDLE_SHA256`, `MUSIC_ADMIN_API_KEY`, `MUSIC_CORS_ORIGINS` (the web app's URL).
Optional: `DATABASE_URL` (Postgres for feedback), `LLM_PROVIDER`/`LLM_API_KEY`/`LLM_MODEL`, `SENTRY_DSN`.
