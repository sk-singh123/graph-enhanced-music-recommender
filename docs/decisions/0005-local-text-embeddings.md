# ADR 0005: Local LSA text embeddings by default

**Status:** accepted (v2)

**Context.** Neural sentence encoders need a model download (blocked in the build environment, and a 100–400 MB image increase). The catalogue's text is short: 100 distinct tags, genres, artist and title.

**Decision.** TF-IDF + truncated SVD (96 dimensions) over tags, genres, artist and title, plus a small mood lexicon that maps words like *calm*, *sad* and *acoustic* to audio-feature targets.

**Consequences.** On 50 queries with hand-written relevance rules: P@10 0.940 vs 0.852 for keyword matching (`results/semantic_eval.json`; the first run, before plural folding was added, scored 0.912). The rules favour tag vocabulary, so these numbers are optimistic about real users. A neural encoder can be swapped in behind the same `score()` interface.
