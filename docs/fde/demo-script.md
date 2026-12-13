# Five-minute demo script

**Setup:** the web app is open, `/docs` is in a second tab, and Grafana is optional.

1. **The problem (30 s).** "A listener gives you one song. You have 50,000 candidates and 50 ms. Which ten do you show, and can you say why?"
2. **Search with typos (30 s).** Type *Love Stroy* → "Did you mean…" → pick Taylor Swift. Add a second song.
3. **Recommend and explain (60 s).** Press *Get recommendations*. Open *Why this song?* on the first card: sound, shared listeners, graph, and the weights used. Point out the ranking time shown in the corner.
4. **Steer it (45 s).** Variety → 0.8, Mood → Calm, per-artist limit → 1. Recommend again: fewer repeats, lower energy. Skip a song and recommend again: the skip is respected.
5. **Trained models (45 s).** Switch Method to `ease` and then `ltr`. "These were trained and tuned on validation listeners only; the README table shows how they compare with the co-listening baseline on 2,000 untouched test listeners, with confidence intervals."
6. **Describe a playlist (45 s).** Open *Describe a playlist*: "sad acoustic songs for a rainy evening". Show the interpreted JSON. The parser only produces structure; every song comes from the catalogue.
7. **Customer fit (45 s).** In `/docs`, send the same request with `X-Tenant-ID: calm-cafe` (no metal, calm, one song per artist), then with `demo-radio` (a different, isolated catalogue onboarded from CSV in under a second).
8. **Operate it (30 s).** Show `/metrics` or the Grafana dashboard: latency by route, recommendations by strategy, cache hit rate, LLM spend.

**Likely questions:** see `docs/interview-prep.md`.
