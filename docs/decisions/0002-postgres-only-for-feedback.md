# ADR 0002: Postgres for feedback only; no pgvector for catalogue vectors

**Status:** accepted (v2). Deviates from the original brief, which proposed Postgres + pgvector for the catalogue.

**Context.** The catalogue is about 50k songs with 96-dimensional text vectors and 64-dimensional ALS factors: under 40 MB in memory. Brute-force dot products over it take about a millisecond in NumPy. A database round trip from a free-tier host to a free-tier database adds tens of milliseconds and another moving part.

**Decision.** Catalogue, neighbours, embeddings and models live in the immutable bundle, in memory. Only mutable data (feedback events) goes to a database, through SQLAlchemy Core: SQLite locally, any Postgres (Neon/Supabase) via `DATABASE_URL`.

**Revisit when** the catalogue grows past a few million items, items change continuously, or several services need the same vectors. Then use pgvector or a dedicated vector index (HNSW).
