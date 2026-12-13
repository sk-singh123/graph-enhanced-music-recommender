# Solution brief: explainable recommendations for music services

**For:** streaming apps, internet radio, and retailers with in-store music who want "more like this" without building a recommender team.

## What it does
A listener names one to five songs, or describes a mood. Sonora returns a ranked list in tens of milliseconds, explains each choice (sound, shared listeners, learned model), and respects business rules: excluded genres, artist limits, playlist length and mood.

```mermaid
flowchart LR
  A[Customer catalogue CSV] -->|music onboard| B[Validated bundle<br/>songs, co-listening, models]
  P[Play history CSV] -->|optional| B
  B --> C[Sonora API]
  C -->|REST / SDKs / widget| D[Customer app or website]
  D -->|likes, skips| E[Feedback events]
  E -->|weekly champion/challenger| B
```

## Why it is credible
- Offline evaluation on held-out listeners, with confidence intervals against the strongest simple baseline (see README).
- Every number in the materials comes from a committed script in `results/`.
- Works with a catalogue alone (sound + tags + text), and gets better with listening data.

## Integration effort
| Step | Typical time |
|---|---|
| Export catalogue CSV (and play history if available) | customer: hours |
| `music onboard` + review the data-quality report together | under 1 hour |
| Tenant rules (YAML) | minutes |
| Embed: REST call, Python/TypeScript SDK or the `<script>` widget | about 1 day |

## Value framing (to be confirmed in a pilot)
Better "next song" suggestions are usually judged by saves, early skips and session length. A pilot should compare Sonora against the customer's current approach (or a co-listening baseline) with an A/B test; see `docs/experiment-design.md` for the plan, metrics and sample size. No customer outcomes have been measured yet.
