# Interview preparation

Answers cite files and measured results in this repository. Practise saying them aloud in under a minute each.

## Software engineering

1. **Walk me through a request.** `POST /v1/recommendations` → Pydantic validation (`music/api/schemas.py`) → tenant defaults (`app.py::apply_tenant`) → strategy from the registry → shared product rules and MMR (`music/serving/strategies.py::select`) → response with per-item signals and a request ID. Metrics and logs come from `RequestContextMiddleware`.
2. **How did you find the bottleneck?** cProfile on 20 real baskets: about 260 ms of SQLite window queries and about 37 ms per seed in a Python Jaccard loop. I fixed exactly those two spots (`results/serving_benchmark.json`: p95 344 → 66 ms).
3. **How do you know the faster engine is correct?** It subclasses the old engine and inherits `recommend`; `tests/test_fast_engine.py` compares both on synthetic data and the benchmark compares 200 real baskets: identical lists on all 200.
4. **Why not a database for vectors?** About 50k songs fit in RAM (ADR 0002); a free-tier network hop costs more than the computation. I'd revisit at millions of items or with continuous updates.
5. **Scale this to 100M users and 10M songs.** Precompute candidates offline (EASE or ALS neighbours per item, ANN index such as HNSW for embeddings); keep the API stateless behind a load balancer; cache popular baskets; move feedback to a stream (Kafka) feeding nightly batch retraining; shard the item index; keep the ranking stage at a few hundred candidates per request so latency stays flat.
6. **What happens under load?** One uvicorn worker saturates near 25 req/s (`results/load_test.json`); at 5 users hybrid p95 is 130 ms, at 20 users 880 ms with 0 failures. Fixes: more workers (CPU-bound, GIL), cheaper strategies, response caching.
7. **How do you handle errors?** One envelope `{error: {code, message, request_id}}` for 4xx/5xx (`app.py` handlers); unhandled errors are logged with a stack trace and the request ID; tests assert the envelope for 8 bad-request shapes.
8. **How is the API secured?** Bounded inputs, ID regex, unknown fields rejected, per-IP limits, constant-time API-key check for admin routes, CORS allowlist, non-root read-only container, Trivy in CI (`docs/fde/security.md`).
9. **What do property-based tests check?** PageRank is a probability distribution for random graphs; selection never returns seeds or duplicates and respects artist caps, mood filters and time budgets for random requests (`tests/test_fast_engine.py`).
10. **How do you keep the frontend and API in sync?** The frontend types are generated from `openapi.json`; CI fails if the committed schema differs from the app's.
11. **How do deploys work?** CI builds and scans the image, pushes to GHCR, the deploy workflow updates the Hugging Face Space, then `scripts/live_smoke.py` checks the live URL. Rollback means redeploying the previous SHA tag.
12. **Why a bundle with a hash?** Immutable, versioned serving data: the API reports `bundle_hash` on `/readyz`; the container verifies the tarball's SHA-256 before use.
13. **A bug you found through testing?** The ALS fold-in used `1+αc` but the library uses `c=αc` with `(c−1)`; a test comparing against `implicit.recalculate_user` caught it, and I re-ran tuning. Also an EASE crash on catalogues smaller than its truncation size.
14. **Why FastAPI over Flask/Django?** Typed request models, generated OpenAPI (which drives the client types), async-ready, minimal overhead for a JSON service.
15. **What would you improve next?** Response caching for repeated baskets, moving CPU-heavy ranking to a process pool, and a Rust or Numba kernel for the MMR loop.

## Data science

1. **Why did co-listening beat your hybrid?** The hybrid's weights were hand-set and it mixed in content similarity, which recovers held-out songs poorly; co-listening is a direct estimate of "people who played X played Y". The October study had already shown it (0.240 vs 0.188); v2 reproduces both numbers exactly.
2. **Describe the protocol.** Users sampled by salted hash; at most five training songs as seeds; one hidden song per user per split; tuning on validation, one pass on test (`music/eval/protocol.py`). The 2,000-user sample contains the October 500 as its prefix.
3. **What did you find?** EASE 0.243 vs co-listening 0.223 Recall@10, +2.0 points (95% CI +0.9 to +3.1); LTR +1.6 (CI +0.4 to +2.8); ALS and BPR were worse than co-listening (`docs/model-card.md`).
4. **Why did the learned ranker not win on test?** It led on validation (0.266 vs EASE 0.256) with early stopping at 27 trees: a small, noisy training signal (2,231 queries had the hidden song among candidates) and a candidate ceiling of 57%. More training queries or better candidates come before more features.
5. **Why EASE over ALS here?** Sessions are short (median 4 training songs per user) and EASE is an item-item model, solved in closed form, with no user factors to fit; ALS folding-in from five songs is noisier.
6. **How confident are you?** Paired bootstrap over the same users, 5,000 resamples; p ≈ 0.000 for EASE vs co-listening. The interval is narrow because each user is their own control.
7. **Who benefits?** Light listeners: +4.6 points with EASE. Heavy listeners: no gain. Tail songs: all methods are near 4–6% (`model_evaluation.json → segments`).
8. **What's the cost of the better model?** Lower long-tail share (13% vs 21%) and slightly higher exposure inequality, but higher artist variety (0.50 vs 0.40).
9. **Cold start?** With one seed, EASE 0.134 vs co-listening 0.127; with three, 0.203 vs 0.194. No test target lacked training listeners. New songs depend on content and text search.
10. **Is recall the right metric?** It's a proxy with one relevant item per user. I also report NDCG, MRR, coverage, novelty, serendipity and variety, and the experiment design uses save and skip rates online.
11. **How would you run it online?** Interleaving first (about 2,500 users for 80% power vs about 14,000 for A/B), then an A/B test on save rate with CUPED and guardrails (`docs/experiment-design.md`).
12. **Leakage risks you guarded against?** Seeds never include the target (asserted); models and neighbours use only training interactions; the training fingerprint is checked; tuning never reads test.
13. **How did you tune?** Optuna TPE on 1,000 validation users for ALS (12 trials); grids for EASE λ and BPR; LTR early-stopped on separate validation users. Tracked in MLflow.
14. **What's novelty and serendipity here?** Novelty: 1 − log(1+listeners)/log(1+max). Serendipity: hits by an artist not among the seeds. Both are proxies, and stated as such.
15. **What would you try next?** Train LTR on far more queries, add sequence-aware models (e.g. SASRec) since order matters in sessions, debias popularity (inverse-propensity weighting), and calibrate diversity per user.

## AI engineering

1. **How do you stop the LLM hallucinating songs?** It can't return songs: the schema has no ID field (tested), titles become catalogue searches, and IDs are re-checked before responding. 0 unknown IDs across 20 cases including injection (`results/nl_playlist_eval.json`).
2. **Prompt injection?** User text is wrapped as quoted data, the system prompt says to ignore instructions in it, and even a fully compromised model can only fill intent fields. Tests simulate a model that obeys the injection (`tests/test_ai.py`).
3. **What if the LLM is down or expensive?** Any error, invalid output or exhausted daily budget falls back to the rule parser, with a note in the response. Calls are cached, and spend appears in Prometheus.
4. **Why not embeddings from OpenAI or sentence-transformers?** No download is needed, the vocabulary is about 100 tags, and LSA plus a mood lexicon scored P@10 0.940 vs 0.852 for keywords. The interface allows swapping in a neural encoder (ADR 0005).
5. **How did you evaluate search?** 50 queries with hand-written relevance rules over tags and audio features, some using words that are not tags. I report the first-run score (0.912) and the score after a later fix (0.940) to stay honest about tuning on the eval set.
6. **What does LLM re-ranking do and how is it safe?** It reorders the top 30 by candidate number only; invalid or short orders fall back to the original ranking (tested with garbage outputs).
7. **Have you measured real LLM quality?** No; there's no key in the build environment, and I say so. `scripts/eval_nl_playlists.py` adds an LLM column automatically when `LLM_PROVIDER` and `LLM_API_KEY` are set.
8. **What's MCP and why add it?** The Model Context Protocol lets agents call tools. Exposing search, recommend, explain and build_playlist means Claude Desktop can use the recommender directly (`music/ai/mcp_server.py`, tested over an in-process MCP client).
9. **How do you pick an LLM provider?** Behind an interface: Anthropic tool use, or any OpenAI-compatible endpoint (including local Ollama), selected by env vars. The mock provider runs in CI.
10. **Structured output: how?** Anthropic: forced tool call with a JSON schema. OpenAI-compatible: `response_format: json_schema`. Both are validated again with Pydantic.
11. **Cost control?** A daily estimated-spend cap per process from token usage × price, caching of identical prompts, and a deterministic path for most traffic.
12. **How do explanations stay grounded?** They're built from the score breakdown and metadata (tags matched, valence, shared listeners), not generated free text.
13. **Where could an LLM really add value here?** Query understanding for vague requests, playlist titling, and conversational refinement. Not scoring 50k items.
14. **Biggest risk in AI features?** Over-trusting them: users read the interpreted intent JSON, and the system reports when it fell back.
15. **What would you add?** An LLM-as-judge eval with human spot checks, multilingual queries, and audio embeddings (e.g. CLAP) for "sounds like" search.

## Forward deployed engineering

1. **A customer's catalogue has 40% missing genres. What do you do?** Onboarding reports it (`no_tags_or_genre` count); text search relies on tags and genres, so I'd lean on co-listening and audio features for those songs, propose enrichment (tags from their editorial team or audio tagging), and set expectations in the data-quality review.
2. **How fast can you onboard someone?** One command; the 302-row sample takes under a second, and exporting the full 50k-song catalogue into a serving bundle takes about 10 s. The real time cost is the data conversation, so the report is written in plain language.
3. **They have no listening data yet.** Catalogue-only onboarding works: sound, tags and semantic search, with no co-listening or trained models (tested). Feedback events start the flywheel; retraining runs once enough accumulate.
4. **They want "no explicit content" and "max one song per artist".** Tenant YAML: `exclude_tags`, `max_per_artist`, `default_activity`, `allowed_strategies` (`tenants/calm-cafe.yaml`). Rules apply to every strategy.
5. **Their data must not mix with others'.** An isolated `bundle_dir` per tenant; tests prove tenants can't see each other's songs.
6. **How do they integrate?** REST with OpenAPI docs, the Python or TypeScript SDK, or a `<script>` widget (Shadow DOM, textContent only); a server-to-server webhook for events.
7. **How do you know it's working in production?** `/readyz` (bundle hash, strategies), Grafana (latency, errors, recommendations by strategy, cache hit rate, LLM spend), Sentry for errors, and a nightly live smoke test.
8. **Latency complaint from a customer.** Check Grafana per strategy; `ltr` and `hybrid` cost the most. Raise workers, switch the tenant's default to `ease` (p95 9 ms in evaluation), or add replicas (`docs/fde/runbook.md`).
9. **They want proof it's better than what they have.** Interleaving test first, then an A/B on save rate; I've estimated sample sizes from replay (`docs/experiment-design.md`).
10. **On-prem with no internet?** `compose.prod.yaml` with the bundle mounted read-only; the LLM is optional (local Ollama via the OpenAI-compatible client); no external calls are required.
11. **How do model updates reach them safely?** Champion/challenger: promote only if validation NDCG improves by a margin and recall doesn't drop; the previous model is kept for rollback (`scripts/retrain.py`).
12. **What data do you store about their users?** Pseudonymous session IDs and events only; emails are rejected by validation (`docs/fde/security.md`).
13. **A customer's engineer can't get the widget to show anything.** Almost always CORS: add their origin to `MUSIC_CORS_ORIGINS`. The widget shows a polite message instead of breaking the page.
14. **How do you hand over?** Demo script, runbook, deployment guide, solution brief, SDKs with examples, and the data-quality report from their own onboarding.
15. **Something you'd do differently for a large customer.** Postgres for feedback from day one, SSO for admin routes, per-tenant rate limits and usage metering, and a staging tenant for config changes.
