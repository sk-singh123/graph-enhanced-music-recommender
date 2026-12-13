# Project upgrade history in simple words

This file explains how the music recommender developed, what changed, and why.
The examples below explain behaviour; they are not measured claims about a named
song unless a result file explicitly records that example.

## 1 The starting idea

We began with a search box like the reference screenshots. A person enters a song
and artist, chooses the correct recording, and asks for suggestions. For example,
searching for Love Story should first distinguish Taylor Swift's recording from
other songs with that title. A preview appears only when a usable link exists.

The initial scope became a complete local project: prepare a real dataset,
recommend songs, show reasons, and measure the results. The project uses explicit
calculations. It does not train a neural network or claim to know a person's taste.

## 2 Inspect the files before making claims

Commit 2f9027b added inspection. We measured the actual download instead of assuming
that the dataset title meant it contained one million songs. The files contain
50,683 song identifiers and 9,711,301 listening records from 962,037 users.

Example: an empty genre stays missing. We do not fill it with an invented label.
A play count describes recorded listening, not a five-star rating.

## 3 Prepare reusable evidence

Commit 056b708 added the Spark pipeline. Spark is a tool for processing tables.
It cleans identifiers, separates training from hidden evaluation songs, and saves
compact Parquet tables. SQLite then provides an indexed catalog for the app.

Example: if a listener has five songs, the split hides one for validation and one
for test. Only the remaining three can help build that listener's training links.
This avoids putting an answer into the recommender before evaluating it.

## 4 Combine song features and shared listeners

Commit 47cf712 added explicit scores. Content similarity compares six scaled audio
features and tags. Shared-listener similarity uses songs played by overlapping
training listeners. Missing evidence is handled explicitly.

Example: one song may have energy close to your selection. Another may sound less
similar but appear in many of the same listening histories. The balance control
lets those different clues contribute to the ranking.

## 5 Add relationships and a usable interface

Commits 08b8326 and 1761317 added Neo4j and the interface. Neo4j stores a graph:
songs, artists, tags, genres, and listeners are nodes, and relationships join them.
The original graph score counted bounded two-hop connections. It was not PageRank.

Example: Song A connects to a pop tag, and that tag connects to Song B. The original
ranker could use that shared neighbour as evidence. The graph viewer lets a student
show a few of these relationships during a presentation.

## 6 Measure the original version and improve reliability

Commits 905cf58, 4cb1441, 7e4de6d, 87c7314, and 893c154 added or strengthened
held-out evaluation, full-data preparation, resumable graph import, vectorized
feature calculations, benchmarks, and checks. Vectorization means calculating
many feature distances together instead of one Python loop per song.

In the original 100-user convenience sample, listening alone recovered 30 hidden
songs, content plus listening recovered 14, and the Neo4j hybrid recovered 15.
That result did not justify claiming the hybrid was best. The sample used the
first user IDs in order, so it was not representative of all listeners.

Commit 02ffb24 documented deployment. Commit c23c3f0 corrected the Docker Python
version to match the dependency lock. A completed Docker build remains unverified.

## 7 Add submission materials

Commit 9cb9c83 added the report and presentation. Commits 37fa262 and c038d6b added
the Tableau package and its presentation walkthrough. The original dashboards
showed quality and runtime using saved aggregate measurements, without raw user
histories or credentials. Historical files are retained for reference.

## 8 Reduce repeated work in the application

Commit 9cb8e82 introduced a reusable, versioned song index and bounded caches for
public catalog evidence. Updating the catalog changes its file signature and
builds a new index. The app loads data charts only when the statistics view is
selected. Neo4j exploration reuses a connection pool. Optional audio checks run
with at most four workers and reuse their results for an hour.

Before: changing a control could rebuild data and run hidden chart work.
Now: repeated requests reuse prepared evidence, and audio checks are optional.
Example: asking for the same starting songs with a different variety setting
reuses their candidate evidence and only builds a new final list.

## 9 Replace the request graph score with personalized PageRank

PageRank follows links repeatedly. Personalized PageRank keeps returning to the
selected songs, so the score is connected to this request rather than just global
popularity. A song without outgoing links sends its score back to those seeds.

The new engine considers up to 400 content candidates, 400 listener candidates,
and the seeds. It retains up to 30 saved neighbour links per node before checking
whether their targets are in this graph. Weak artist and tag links connect nearby
members of each metadata group. The score uses a damping value of 0.85 and stops
when change is small or after 100 iterations. This is a bounded local approximation;
it does not run PageRank over the entire Neo4j database or require a GDS plugin.

Example: you choose Song A. A links to B, and B links to C. C can receive indirect
evidence even if it does not have the strongest direct link to A. Candidate limits
can still exclude a useful song. The graph also partly repeats listener evidence.

Before combining signals, positive scores become percentile ranks among candidates.
For example, a positive score near the top of one signal's candidate list receives
a high percentile even when its raw scale is small. Missing evidence remains zero.
These scores are not probabilities of liking a song.

## 10 Separate relevance from variety

Maximal marginal relevance, or MMR, chooses one song at a time. It rewards a song's
combined score and penalizes similarity to songs already chosen. The relevance
balance controls sound versus listening evidence. A different slider controls
variety, so these two ideas no longer compete for one setting.

Example: if the first suggestion is a gentle acoustic song, MMR may choose a more
energetic but still relevant song next instead of another near-copy. Higher variety
can lower hidden-song recovery; variety is a trade-off, not an automatic improvement.
An optional limit allows at most two songs by the same normalized artist. Spotify
IDs and normalized title/artist pairs remove duplicate recordings. This can also
suppress alternate versions that share the same title and artist.

We measure average feature similarity within each list, not statistical Pearson
correlation between raw recordings. Lower similarity is a proxy for varied choices.
It does not prove the listener will enjoy them.

## 11 Adapt to the evidence available

Listener weight decreases when fewer selected songs have saved listening neighbours.
The remaining non-graph weight goes to content. PageRank keeps a 20% weight. This
is an explicit support rule, not a learned confidence model or confidence interval.

Example: when a new song has audio features but no listening history, content gets
80% and PageRank gets 20%. A well-connected starting song can use more listener
evidence. The validation experiment selects the default balance before test use.

## 12 Let the listener shape the next list

More like this adds a song to up to five session likes. Skip this song excludes a
song from the next request. The app combines likes with the selected starting
songs and applies feedback after reading cached catalog evidence. Click Get
Recommendations to see the next list. Clear feedback resets these choices.

Example: like a suggested rock song, then request again. That song becomes another
starting point. A dislike removes the song and its duplicate recordings. It does
not mean that every song by the same artist is disliked. Feedback stays in the
browser session and never changes the saved dataset. Restarting the session can
lose these preferences; this project has no permanent personal accounts.

## 13 Improve search and playlist control

Spelling suggestions appear when exact substring search finds nothing. A user
still chooses the recording. New users receive a prompt to add three favourites.

Example: Love Stroy by Taylor Swft can lead to a suggestion for Love Story by
Taylor Swift. The app does not silently assume that this was the intended song.

Calm requires energy at most 0.4, Workout at least 0.7, and Upbeat valence at least
0.6. Valence describes musical positivity. These are feature rules, not a diagnosis
of mood. A song with a missing required feature does not pass that filter.

Freshness can exclude songs shown earlier in this session. CSV download saves the
current list with artist names and Spotify links. It does not publish to Spotify.
The original CSV and saved Parquet include duration_ms, but the initial catalog
discarded it. The final upgrade retains valid durations and adds a playlist time
limit. For example, a 30-minute request can return 29 minutes 40 seconds of songs.
It never exceeds the requested limit, skips unknown durations, and may leave unused
time. Selection follows recommendation quality and variety rather than solving
for an exact duration. Preview lengths are never used as song lengths.

## 14 Make explanations specific

Before: explanations mainly named the signal category, such as similar sound.
Now: the explanation can name the closest available audio feature, a shared tag,
shared training listeners, and graph evidence. The expandable score table shows
calibrated scores. It does not claim causal proof that a person will like a song.

Example: close energy to your selected song and shared pop tags is more useful
than saying recommended by our intelligent algorithm.

## 15 Evaluate the upgraded version fairly

The new experiment samples users by a seeded cryptographic hash. It checks that
the catalog matches the training files, selects balance settings on 100 validation
users, and compares methods on 500 separately sampled test users. Each method gets
up to five training songs and the same hidden target for each user.

The comparison includes the original two-signal ranker, listening alone, PageRank
without variety, and the upgraded ranker with variety. It records Recall@10 (hidden
songs found), NDCG@10 (how early they appear), within-list similarity, artist variety,
catalog coverage, duplicate rate, and a popularity-based novelty proxy. Median
and p95 latency describe typical and slower requests. A paired bootstrap interval
shows uncertainty in the recall difference for this sample.

Example: recovering 50 targets among 500 users gives Recall@10 of 0.10. A result
at position two contributes more to NDCG than the same result at position ten.
A low-popularity song increases the novelty proxy even if the user already knows
it, so that proxy should not be called proven discovery.

The historical 100-user Neo4j hybrid used all training songs as seeds. Its values
must not be compared directly with this new five-seed experiment. Read
results/upgraded_evaluation.json for the actual new measurements and settings.

## 16 Update the report presentation and Tableau workbook

The new report describes the current design and retains historical results with
clear labels. The presentation includes an editable architecture diagram, a slide
covering the upgrades, and notes planned for 15 minutes. The new Tableau package
adds the fair comparison alongside historical dashboards and embeds only aggregate
result tables. The upgrade files use new names so the original submission survives.

## Remaining work that is not claimed complete

Permanent accounts, online model training, Spotify playlist publishing, a guaranteed exact
playlist duration, a user enjoyment study, chronological evaluation without
timestamps, and a verified container deployment are outside the implemented update.
Native Word layout and Tableau application checks depend on the available tools;
consult the delivery verification record for their actual status. Original wording
and citations support academic honesty, but no plagiarism score or AI-detector
outcome is guaranteed.

## Recorded results of the October upgrade

The completed comparison used 100 validation users and 500 test users. Validation
selected a content balance of 0.35 and variety of 0.30. The final test recovered:

| Method | Hidden songs found out of 500 |
| --- | ---: |
| Original content and listening mix | 41 |
| Listening alone | 120 |
| PageRank without variety | 93 |
| Upgraded PageRank with variety | 94 |

Adding variety to PageRank changed average within-list similarity from 0.750 to
0.687, and distinct-artist share from 0.431 to 0.535. The upgraded mix recovered
more targets than the old mix, while listening alone still recovered the most.
The new mix also had a lower novelty proxy than the original mix, so it should
not be described as better on every metric.

For 30 different requests with preloaded indexes and separate caches, the original
mix took about 0.171 seconds at the median and the upgrade about 0.355 seconds.
Building a fresh upgraded engine and its first request took about 0.959 seconds.
Repeating that request gave a median of about 0.015 seconds across 30 repeats.
Caching helps repeat work; the graph adds work for new combinations. These values
exclude browser rendering and optional preview checks.

The final full suite passed 27 tests with Spark and Neo4j integration. Two interface
checks passed again after the last message and results-view changes. The full
catalog app check exercised spelling suggestions, ten results, feedback, the
artist limit, the connections view, and the statistics view.

New implementation commits:

- `9cb8e82`: added personalized graph ranking and session playlist controls.
- `35b7531`: batched graph reads, expanded checks, and recorded the fair evaluation.

The delivery commit stores the updated report, presentation, Tableau workbook,
and this history. Use `git log` to see its hash after delivery. Nothing was pushed.
Word content and package checks passed, but native page rendering was unavailable
because LibreOffice was missing. Tableau package/source checks passed, but native
Tableau opening was not approved. The PowerPoint passed package checks and visual
review of all 17 rendered slides; native PowerPoint opening is not claimed.

## Final duration upgrade

The catalog now preserves real durations from the original metadata. Rebuilding
only the catalog adds them to an existing prepared project. Time-limited playlists
use the same relevance and variety choices, skipping songs that do not fit the
remaining time. The CSV includes duration in seconds. Default recommendation
behaviour and the saved 500-user quality comparison remain unchanged.

In the measured duration example, Love Story produced eight recommendations
totalling 1,798.406 seconds under a 1,800-second limit. All 50,683 catalog songs
had valid durations after the catalog rebuild. This verifies one real request,
not a guarantee that every combination will fill its time limit closely.

## 17 December v2: from course project to deployed platform

**Why.** The October study showed the plain listening baseline recovering more held-out songs than the shipped ranker (0.240 vs 0.188). v2 asks whether trained models can beat that baseline, makes the system fast enough to deploy, and adds what a real customer would need.

**Faster serving with the same answers.** The engine now reads a compact bundle in memory instead of querying SQLite on every request. On 200 test baskets, p95 ranking time fell from 344 ms to 66 ms, and all 200 lists were identical to the old engine's (`results/serving_benchmark.json`). Serving data shrank from 612 MB to 59 MB, about 116 MB with every model.

**Trained models, measured fairly.** ALS, BPR, EASE and a learned LightGBM ranker were tuned on validation listeners only. On 2,000 untouched test listeners (the first 500 are October's users, whose numbers were reproduced exactly):

| | Recall@10 | Change vs listening baseline |
|---|---|---|
| Listening baseline (co-listening) | 0.223 | — |
| EASE | 0.243 | +0.020 (95% CI +0.009 to +0.031) |
| Learned ranker (LambdaRank) | 0.239 | +0.016 (CI +0.004 to +0.028) |
| October upgraded hybrid | 0.174 | −0.049 |

EASE helps light listeners most (+4.6 points) and does not help heavy listeners. It recommends fewer long-tail songs (13% vs 21%).

**AI features without invented songs.** Descriptions such as "sad acoustic songs for a rainy evening" become a structured request. Songs always come from the catalogue: 0 unknown IDs across 20 test prompts. Semantic search scored P@10 0.940 against 0.852 for keyword search on 50 judged queries. An MCP server lets Claude Desktop use the recommender.

**Ready for customers.** One command turns a customer CSV into a working catalogue with a plain-language data report. Each customer gets YAML rules or an isolated catalogue, there are Python/TypeScript SDKs and a website widget, feedback flows into champion/challenger retraining, and there's a Grafana dashboard and a runbook.

**Remaining limits.** These are offline estimates, not live outcomes. LLM quality with a real provider was not measured. Latency comes from a 2-vCPU machine. The public deployment needs the owner's accounts (see `docs/fde/deployment-guide.md`).
