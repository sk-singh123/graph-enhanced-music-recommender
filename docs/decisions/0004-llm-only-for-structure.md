# ADR 0004: The LLM parses requests; it never picks songs

**Status:** accepted (v2)

**Context.** Letting an LLM name songs invites hallucinated tracks, prompt injection and unpredictable cost.

**Decision.** The LLM fills a fixed Pydantic schema (mood, feature ranges, minutes, seed titles and artists, descriptive words). Titles are resolved through catalogue search; the real ranker chooses songs. A rule-based parser handles everything when no key is configured, when output is invalid, or when the daily budget is spent. Optional LLM re-ranking may only reorder candidate numbers it was given.

**Consequences.** Unknown-ID rate is 0 by construction and is tested with injection prompts. The feature works offline. Quality gains from a real LLM over the rule parser are **not measured** in this repository (no API key in the build environment); `scripts/eval_nl_playlists.py` measures them when a key is set.
