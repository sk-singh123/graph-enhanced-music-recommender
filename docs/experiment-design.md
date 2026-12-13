# Online experiment design (planned, not run)

Offline recall on held-out songs is a proxy. Before a model replaces the current ranker for real listeners, it should win a controlled experiment. This is the plan, with sample sizes estimated from our own logged data (`scripts/simulate_experiment.py` → `results/experiment_simulation.json`).

## Hypothesis
Listeners shown the challenger's recommendations save more songs and skip fewer than listeners shown the co-listening baseline, without making responses slower or lists more repetitive.

## Metrics
| Role | Metric | Definition |
|---|---|---|
| Primary | Save rate | saves ÷ recommendations shown, per listener |
| Secondary | Early-skip rate | skips within 30 s ÷ plays started |
| Secondary | Session length | songs played per session after the first recommendation |
| Guardrail | p95 latency | must stay < 150 ms server-side |
| Guardrail | Artist variety | distinct artists ÷ list length must not drop by more than 5 points |
| Guardrail | Catalogue coverage | share of the catalogue recommended weekly must not drop by more than 20% relative |
| Guardrail | Error rate | 5xx share < 0.5% |

## Design
- **Unit:** listener (sticky assignment by hashing the session/user ID), so one person always sees one arm.
- **Split:** 50/50 after a 1% canary for a day; ship only if guardrails hold.
- **Duration:** whole weeks (weekday/weekend listening differs), at least two.
- **Analysis:** difference in per-listener save rate with a CUPED adjustment on pre-period save rate; 95% CI; no peeking. If monitoring daily, use a sequential test.
- **Stopping:** a guardrail breach stops the test immediately.

## Sample size
`scripts/simulate_experiment.py` replays both rankers on the 2,000 test listeners and reports:
- the users per arm a two-proportion A/B test needs to detect the offline recall difference (α = 0.05, power 80%);
- the users a **team-draft interleaving** test needs, where both rankers contribute to one list and the held-out song acts as the click.

Interleaving typically needs one to two orders of magnitude fewer users, so it is the recommended first online step. A full A/B test on the business metric follows.

## Threats to validity
Replay cannot capture presentation effects, novelty effects or feedback loops (users only rate what they are shown). Held-out songs are a sparse, popularity-biased proxy for satisfaction. Results from a 2-vCPU laptop-class machine do not set production latency budgets.
