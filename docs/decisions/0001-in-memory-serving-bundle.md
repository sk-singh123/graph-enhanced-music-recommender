# ADR 0001: Serve from an in-memory bundle, not SQLite queries per request

**Status:** accepted (v2)

**Context.** The October engine issued a SQLite window query per request to fetch and re-rank neighbour edges (about 260 ms) and computed tag Jaccard over 50k songs in a Python loop (about 37 ms per seed). The catalogue file was 612 MB, which is too large for free hosting.

**Decision.** Export a versioned bundle: songs as gzip JSON lines, co-listening neighbours as CSR arrays sorted once by (score desc, target), popularity, and model files, plus a manifest with a content hash. The engine subclasses the original and keeps its ranking code; only data access and tag similarity are vectorised.

**Consequences.** On the build machine, p95 ranking latency fell from 344 ms to 66 ms (5.2×) on 200 distinct test baskets (`results/serving_benchmark.json`), with identical ranked lists on all 200 and on a 180-request parity test. The core bundle is 58.6 MB (vs 612 MB); with all trained models and the text index it is about 116 MB. Start-up loads it into RAM (about 1.4 s, a few hundred MB per worker). SQLite remains for the analyst console and historical scripts.
