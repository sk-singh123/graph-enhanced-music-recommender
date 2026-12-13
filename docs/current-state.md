# Current state before the v2 upgrade (checked 13 December 2026)

This page records what the project was **before** the SDE / DS / AI / FDE upgrade, so every later claim has a baseline. Each fact was re-checked against files or a command; corrections to the upgrade brief are marked.

| Area | Fact | How it was checked |
|---|---|---|
| Data | 50,683 songs; 962,037 users; 9,711,301 listening records, all matched to metadata | `artifacts/processing.json`, `results/inspection.json` |
| Split | 8,641,219 training pairs; 535,041 validation and 535,041 test pairs (one hidden song per eligible user per split) | Parquet metadata row counts |
| Pipeline | PySpark cleaning → Parquet (`artifacts/`) → SQLite serving catalog → optional Neo4j import | `music/pipeline.py`, `store.py`, `graph.py` |
| Catalog | `artifacts/catalog.sqlite` is 612,081,664 bytes; it holds 50,683 songs, 5,175,633 co-listening neighbour rows (30,209 source songs, at most 200 each) and 30,330 popularity rows | Rebuilt from Parquet with `music catalog` (17 s) — identical size |
| Ranking | Hand-built hybrid: audio + tag similarity, co-listening, personalised PageRank on a bounded local graph, percentile calibration, MMR variety. **No trained model.** | `music/engine.py` |
| UI | Streamlit (`app.py`, `customer_ui.py`, `technical_view.py`) with a custom live-search component | Source |
| Results | 500 test users: Recall@10 = 0.082 (original two-signal), **0.240 (listening only)**, 0.186 (PageRank), 0.188 (upgraded with variety). Variety raised distinct-artist share 0.431 → 0.535. Median request: 0.004 s (listening only) vs 0.355 s (upgrade). | `results/upgraded_evaluation.json` |
| Tests | 26 passed, 2 skipped | `pytest` |
| Infra | Docker + Compose (app, neo4j, pipeline profile); no CI; no git remote; nothing deployed | Repository |

## Corrections to the upgrade brief

- **The `.env.example` password was never committed.** Git history holds only the placeholder; the real-looking value existed in the uncommitted working copy and has been reverted. No history rewrite is needed.
- **The October upgrade itself was uncommitted** (`engine.py`, `upgrade_evaluation.py`, new UI files, Tableau scripts, results). It is now committed as the baseline (`b5c8211`).
- The 611 MB `catalog.backup-*.sqlite` is git-ignored and was never in the repository; it only occupies local disk.

## Honest headline

The simplest signal — songs played by the same listeners — recovers held-out songs three times better than the original blend and better than the shipped PageRank ranker. The v2 upgrade therefore starts from the question an interviewer will ask: *can a trained model beat co-listening, and at what cost?*
