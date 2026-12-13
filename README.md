# Sonora: explainable music recommendations, from Spark pipeline to deployed API

[![CI](https://github.com/sk-singh123/graph-enhanced-music-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/sk-singh123/graph-enhanced-music-recommender/actions/workflows/ci.yml) ![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![Tests](https://img.shields.io/badge/tests-103%20passed-brightgreen) ![Coverage](https://img.shields.io/badge/coverage-88%25-brightgreen)

**Give it one to five songs, or a sentence like "sad acoustic songs for a rainy evening", and get ten songs back in tens of milliseconds. Each one comes with the evidence behind it.** Built on 9.7M real listening records, with trained models measured against honest baselines, a typed API, a web app, an MCP tool server, and customer-onboarding tooling.

<!-- live:start -->
**Live demo:** not deployed yet — see [Deploy](#deploy).
<!-- live:end -->

![Sonora demo: typo-tolerant search, explained recommendations and trained models](docs/demo/sonora-demo.gif)

▶ **[Watch the 90-second demo video](docs/demo/sonora-demo.mp4)**: architecture, measured results, engineering and customer onboarding.

## What's inside, by role

| Role | Where to look | Highlights |
|---|---|---|
| **Software engineer** | `music/api/`, `music/serving/`, `tests/`, `.github/workflows/` | FastAPI `/v1` with typed schemas, error envelopes, request IDs, rate limits, Prometheus metrics; in-memory serving bundle that cut p95 ranking latency **344 → 66 ms (5.2×)** with identical results on 200/200 requests; 103 tests (88% coverage) incl. property-based (Hypothesis) and API contract; Locust load test; multi-stage non-root Docker image; CI with Trivy |
| **Data scientist** | `music/eval/`, `music/models/`, `docs/model-card.md`, `docs/experiment-design.md` | One leak-free protocol for every method; ALS, BPR, EASE^R and a LightGBM LambdaRank two-stage ranker, tuned on validation users only; paired bootstrap CIs; segment and cold-start analysis; simulated A/B vs interleaving power |
| **AI engineer** | `music/ai/` | Semantic search (LSA + audio mood lexicon, evaluated on 50 judged queries); natural-language playlists where the LLM only fills a schema and IDs always come from the catalogue; optional LLM re-ranking with validation; MCP server for Claude Desktop; injection tests, spend cap, mock provider in CI |
| **Forward deployed engineer** | `music/fde/`, `tenants/`, `clients/`, `docs/fde/` | `music onboard` turns a customer CSV into a working bundle in seconds with a plain-language data-quality report; per-tenant rules and isolated catalogues; Python and TypeScript SDKs; `<script>` widget; feedback webhook; champion/challenger retraining; Grafana dashboard; runbook and solution brief |

## Results

<!-- results:start -->
| Method | Recall@10 | NDCG@10 | Δ Recall vs co-listening (95% CI) | Coverage | Artist variety | Long-tail share | p95 ms |
|---|---|---|---|---|---|---|---|
| EASE^R | 0.243 | 0.138 | +0.020 (+0.009, +0.031) | 12.7% | 0.50 | 13.4% | 9 |
| LightGBM LambdaRank (two-stage) | 0.239 | 0.134 | +0.016 (+0.004, +0.028) | 12.9% | 0.52 | 15.1% | 31 |
| Co-listening (item-kNN) | 0.223 | 0.125 | baseline | 13.6% | 0.40 | 20.9% | 1 |
| ALS (implicit MF) | 0.164 | 0.093 | -0.059 (-0.075, -0.043) | 4.4% | 0.61 | 0.0% | 11 |
| Hybrid + MMR variety (Oct. app) | 0.174 | 0.091 | -0.049 (-0.063, -0.034) | 13.1% | 0.53 | 20.9% | 46 |
| BPR | 0.164 | 0.088 | -0.059 (-0.075, -0.044) | 14.2% | 0.58 | 27.5% | 12 |
| Hybrid PageRank (Oct.) | 0.166 | 0.088 | -0.057 (-0.070, -0.043) | 12.1% | 0.44 | 20.2% | 51 |
| Popularity | 0.046 | 0.025 | -0.176 (-0.197, -0.156) | 0.0% | 1.00 | 0.0% | 13 |

*2,000 untouched test listeners; generated from `results/model_evaluation.json`.*
<!-- results:end -->

How to read it: **Recall@10** is the share of test listeners whose hidden song appears in the top ten; the Δ column is the paired difference from co-listening, the strongest simple baseline. Details, segments, cold start and limitations are in the [model card](docs/model-card.md). Every figure comes from a committed script; nothing is typed by hand.

## Architecture

```mermaid
flowchart LR
  subgraph Offline
    RAW[Kaggle CSVs<br/>9.7M plays] --> SPARK[PySpark cleaning<br/>+ train/val/test split]
    SPARK --> PQ[(Parquet)]
    PQ --> CAT[(SQLite catalogue<br/>analyst console)]
    PQ --> TRAIN[ALS · BPR · EASE<br/>LambdaRank · LSA]
    CAT --> BUNDLE[[Serving bundle<br/>~116 MB, hashed]]
    TRAIN --> BUNDLE
    CSV[Customer CSV] -->|music onboard| BUNDLE
  end
  subgraph Online
    BUNDLE --> API[FastAPI /v1<br/>strategies + rules + MMR]
    API --> WEB[Next.js app]
    API --> SDK[Python / TS SDK · widget]
    API --> MCP[MCP server]
    LLM[(LLM, optional)] -.schema only.-> API
    API --> FB[(Feedback DB)] -->|champion/challenger| TRAIN
    API --> PROM[Prometheus/Grafana]
  end
```

## Quick start (5 minutes, synthetic data, no Kaggle download)

```sh
uv sync --all-extras --group dev
uv run music onboard --catalog examples/sample_catalog.csv --interactions examples/sample_interactions.csv --bundle bundle
uv run music serve --bundle bundle                     # API + docs at http://localhost:8000/docs
cd frontend && npm ci && npm run dev                   # web app at http://localhost:3000
```

Or with Docker: `docker compose -f compose.prod.yaml up --build` (set `MUSIC_ADMIN_API_KEY` in `.env`).

## Full pipeline (real data)

1. Download the [Kaggle dataset](https://www.kaggle.com/datasets/undefinenull/million-song-dataset-spotify-lastfm) into `data/raw/` (see [ATTRIBUTION.md](ATTRIBUTION.md)).
2. `docker compose --profile tools run --rm pipeline process` then `... pipeline catalog` (Spark; about 16 minutes on 2 cores).
3. `uv run music bundle` — compact serving bundle.
4. `uv run python -m music.models.train --step als|ease|bpr|ltr` and `uv run python -m music.ai.build_index`.
5. `uv run python -m music.eval.harness --users 2000` and `uv run python scripts/build_reports.py`.

The original Spark/Neo4j/Streamlit system and its cleaning decisions are documented in [docs/project-v1.md](docs/project-v1.md); the Streamlit app remains as an analyst console (`streamlit run app.py`).

## API at a glance

| Endpoint | Purpose |
|---|---|
| `GET /v1/search?q=` | typo-tolerant title/artist search |
| `POST /v1/recommendations` | `strategy`: `hybrid`, `colisten`, `popularity`, `als`, `bpr`, `ease`, `ltr`, `llm_rerank`; controls for variety, mood, artist limit, time budget, skips; per-item `signals` and `explanation` |
| `GET /v1/search/semantic?q=` | text search over tags, genres and mood |
| `POST /v1/playlists/natural` | playlist from a description |
| `GET /v1/songs/{id}/graph` | bounded neighbourhood for the graph explorer |
| `POST /v1/feedback`, `POST /v1/events` | likes/skips from apps; batch webhook for customer backends |
| `GET /healthz`, `/readyz`, `/metrics` | operations |

Send `X-Tenant-ID` to apply a customer's rules or catalogue (see `tenants/`).

## Deploy

`Dockerfile.api` (API) and `frontend/Dockerfile` (web) are deployed by `.github/workflows/deploy.yml` to a Hugging Face Space and Vercel. The serving bundle is fetched privately at start-up and verified by SHA-256, because the source dataset's redistribution terms could not be confirmed. Full guide: [docs/fde/deployment-guide.md](docs/fde/deployment-guide.md).

## Repository map

```
music/serving   bundle format, fast engine, strategies + product rules
music/api       FastAPI app, schemas, observability, AI and integration routes
music/models    ALS, BPR, EASE, LambdaRank, training + tuning
music/eval      shared protocol, metrics, evaluation harness
music/ai        semantic search, LLM clients, playlist builder, MCP server
music/fde       onboarding, tenants, feedback store
frontend/       Next.js + TypeScript + Tailwind client
clients/        Python and TypeScript SDKs
scripts/        benchmarks, load test, reports, retraining, smoke tests
results/        every measured number in this README
docs/           model card, ADRs, experiment design, FDE guides, interview prep
```

## Limitations

- Offline accuracy uses one hidden song per listener; it is a proxy, not proof of listener satisfaction.
- The data is a 2010s research snapshot; previews and links can be stale.
- LLM features were tested with a mock provider; real-LLM quality is not measured in this repository.
- Latency figures come from a 2-vCPU build machine; production numbers depend on the host.
- Fairness across artists and listener groups has not been measured.
