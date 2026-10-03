# How a song becomes a recommendation

```mermaid
flowchart TD
    A[Unchanged Kaggle CSV files] --> B[Inspection: counts, missing values, IDs]
    A --> C[Spark cleaning and identifier join]
    C --> D[Deterministic user-song split]
    C --> M[Song metadata in Parquet]
    D --> T[Training interactions in Parquet]
    D --> H[Validation and test interactions]
    T --> P[Popularity and bounded shared-listener candidates]
    M --> S[SQLite song catalog]
    P --> S
    M --> G[Neo4j artists, tags and genres]
    T --> G
    S --> R[Content distance and weighted ranking]
    G --> R
    R --> U[Streamlit recommendations and optional previews]
    G --> V[Bounded interactive graph]
    H --> E[Held-out evaluation]
    R --> E
```

For example, choosing a song supplies its original track ID. The catalog supplies
its audio features and tags. The saved neighbor table supplies songs with shared
training listeners. Neo4j supplies bounded relationship candidates. Ranking
combines those scores and returns the strongest supported matches.

Held-out interactions lead only to evaluation. There is no arrow from them to
popularity, shared-listener candidates, or graph listening edges.
