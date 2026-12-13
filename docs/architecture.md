# How a song becomes a recommendation

```mermaid
flowchart TD
    A[Source CSV files] --> B[Spark cleaning and inspection]
    B --> C[Training validation and test split]
    B --> M[Song metadata]
    C --> T[Training interactions]
    C --> H[Hidden validation and test targets]
    T --> P[Saved neighbour and popularity tables]
    M --> S[SQLite catalog]
    P --> S
    M --> G[Neo4j relationship store]
    T --> G
    G --> V[Optional connections explorer]
    U[Selected songs and session likes] --> R[Cached content and listener candidates]
    S --> R
    R --> Q[Bounded local personalized PageRank]
    Q --> W[Percentile calibration and adaptive combination]
    W --> X[Filters duplicate checks and MMR variety]
    F[Activity artist limits dislikes and seen songs] --> X
    X --> L[Explained playlist and CSV export]
    X --> E[Offline comparison]
    H --> E
    E --> D[Aggregate Tableau report and presentation results]
```

For example, choosing Love Story supplies its original track ID. The index compares
its features and reads saved listening neighbours. Personalized PageRank follows
connections inside the candidate graph while returning to the selected songs.
The combined score ranks the evidence. MMR then chooses a list that balances
relevance with repetition. A dislike excludes a recording on the next request.

The cached index uses the catalog path, size, and modification time as its version.
Public evidence caches are bounded. Session likes, dislikes, and seen IDs remain
in Streamlit session state and never update the source dataset. The local graph
uses saved training neighbours plus weak artist and tag links. It does not query
Neo4j for each recommendation. The optional explorer reuses a pooled driver and
checks the graph training fingerprint before displaying connections.

Only training interactions build listening evidence. Hidden targets lead to
evaluation, never to popularity, neighbours, or graph listening edges. Validation
chooses balance before the final test. The original live-Neo4j ranker is preserved
in `music/scoring.py` for historical comparisons.

## v2 serving path (December 2026)

```mermaid
sequenceDiagram
    participant C as Client (web, SDK, widget, MCP)
    participant A as FastAPI /v1
    participant T as Tenant rules (YAML)
    participant S as Strategy (hybrid · colisten · als · ease · bpr · ltr · llm_rerank)
    participant B as In-memory bundle
    C->>A: POST /v1/recommendations {seeds, strategy, controls} + X-Tenant-ID
    A->>T: fill defaults the client did not send; check allowed strategies
    A->>S: RankRequest(basket = seeds + likes − skips)
    S->>B: CSR neighbours · content index · model factors
    S-->>A: ranked candidates with per-signal evidence
    A->>A: shared rules: exclusions, duplicate recordings, mood, artist cap, time budget, MMR
    A-->>C: items[rank, song, score, signals, explanation], latency, request_id
```

- **Bundle** (`music/serving/bundle.py`): songs, sorted CSR neighbours, popularity, model files and a manifest with a content hash. It loads once per worker (about 1.4 s).
- **Fast engine** (`music/serving/fast_engine.py`): subclasses the October engine and inherits its ranking code; parity tests guarantee the same lists.
- **Strategies** (`music/serving/strategies.py`): any model that scores songs from a basket plugs in through `ScoreVectorStrategy`; every strategy shares the same product rules (`select`).
- **Learned ranker** (`music/models/ltr.py`): candidates from five sources → 16 features → LightGBM LambdaRank.
- **AI layer** (`music/ai/`): the LLM produces a `PlaylistIntent` only; songs always come from catalogue search and the rankers.
- **Tenants** (`music/fde/tenants.py`): YAML rules over the shared catalogue, or an isolated bundle per customer.
