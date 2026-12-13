# ADR 0003: Add trained CF models and a learned ranker; keep the hybrid

**Status:** accepted (v2)

**Context.** The hand-built hybrid (PageRank + MMR) recovered fewer held-out songs than plain co-listening (0.188 vs 0.240 Recall@10, October study). Weights had been set by hand and tuned on 100 validation users.

**Decision.**
1. Train ALS (implicit), BPR and EASE^R on the training interactions. Anonymous baskets are folded in without retraining: the exact ALS user solve, mean BPR vectors, summed EASE rows.
2. Add a two-stage ranker: candidates from co-listening, ALS, EASE, BPR and content; LightGBM LambdaRank on 16 features, trained on 4,000 validation users and early-stopped on 1,000 other validation users.
3. Tune only on validation users; touch the test split once; report paired bootstrap intervals against co-listening.
4. Keep the hybrid as a selectable strategy: it is the most explainable and the most diverse.

**Consequences.** See `docs/model-card.md` for the measured outcome. EASE needs items² memory, so it models the 20,000 most-listened songs; the remaining songs are reachable through other candidate sources.
