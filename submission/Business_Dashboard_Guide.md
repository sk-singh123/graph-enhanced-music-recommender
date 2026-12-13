# SONORA — music discovery proposal

Open **Music_Recommendation_Business_Proposal.twbx** in Tableau. The four-row evidence table is included, so you do not need to reconnect the original datasets. Keep the earlier repaired workbook as a backup.

Use the workbook tabs at the bottom to move between the four dashboards. The numbered strip inside each page shows your position; it is a visual guide, not a clickable navigation control. Use Tableau's Presentation Mode to hide the editing panels when presenting. Hover over bars for definitions. Click a bar to highlight that method on the current dashboard; click blank space to clear it.

## What changed

- A navy header, teal and violet accents, large metric cards, white chart panels, and consistent spacing replace the plain worksheet layout.
- The opening page explains a product opportunity and shows the evidence behind the proposal.
- A product-proof page makes the recommendation trade-offs visible.
- A delivery page separates cached requests from new requests and explains the recommendation flow.
- A pilot page describes a potential customer, commercial approach, measurements, and a proposed four-week schedule.
- Numeric format strings now contain zero placeholders and decimal places instead of literal digits. The underlying values remain unchanged; percentage charts explicitly use percentage units.

SONORA is a concept name for this presentation, not a claim that a business has been incorporated or that the name is available as a trademark.

## A short presentation route

1. **Opportunity:** “We propose a music discovery module that starts with a song and returns a varied, explainable shortlist. Our dataset contains 50,683 songs and 9.71 million listening records. Those listeners are dataset participants, not our customers.”
2. **Proof:** “On the same 500 test listeners, the original mix found 41 hidden songs and the upgraded mix found 94. That is 2.29 times as many. Listening-only found 120, so it remains a strong baseline. Adding variety to graph ranking increased artist variety, but the original mix still had the highest artist variety overall.”
3. **Delivery:** “Repeated cached requests took a median of 14.7 milliseconds. Different requests took a median of 355 milliseconds for the upgraded method versus 171 for the original. We need to improve new-request speed and measure the full app experience before claiming production readiness.”
4. **Pilot:** “We are asking for a small, measured pilot. We would compare saves, skips, return sessions, latency, and cost. The four-week schedule and pricing approach are proposals; no revenue, retention improvement, or paying customers have been established.”

## Terms in plain language

- **Recovery at 10:** hide one known song per listener, suggest ten songs, and count how often the hidden song is included. It measures offline recovery, not satisfaction.
- **Artist variety:** the share of a recommendation list represented by distinct artists. For example, five artists across ten songs gives 50%.
- **Feature similarity:** how alike the recommended songs are according to the features used by the system. Lower similarity suggests less repetition, but does not prove a listener likes the list more.
- **Catalog reach:** the fraction of catalog songs recommended at least once across the test sample.
- **PageRank:** a method that gives songs scores by following connections between candidates. This project uses a limited candidate graph, not every song in the database.
- **Median:** the middle measured request time. **p95:** the point below which 95% of measured request times fall.
- **Cache:** saved results reused when the same request is repeated.
- **API pricing:** charging another application for using the recommendation service. This is a possible future approach, not an implemented billing feature.

## Evidence and verification

All chart data comes from `results/upgraded_evaluation.json`. Settings were chosen using 100 validation listeners; the comparison used 500 separate test listeners and the same hidden targets. Timings exclude browser rendering and optional audio previews. Historical 100-listener results are not mixed into this comparison.

The package was checked for ZIP integrity, XML parsing, worksheet references, embedded data, zone bounds, unique zone identifiers, required window structure, and agreement with the saved evaluation. Native Tableau opening and visual rendering have not been verified for this new workbook because desktop automation was unavailable. The earlier workbook is preserved.

To regenerate from the project folder:

```powershell
python scripts/build_tableau_business.py
```

The builder uses Python's standard library and the existing `scripts/build_tableau.py` helper. It writes a new file and does not replace the older dashboards.
