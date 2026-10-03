# Project report

## Problem and scope

A listener often knows one song they like but does not know what to try next.
This project accepts one song, or up to five songs, and compares several kinds
of evidence. It is a static-data course project. It does not claim to reproduce
Spotify's production recommender or learn a person's preferences over time.

## Data and preparation

The only source is the specified Kaggle dataset. One CSV describes songs; the
other records how many times users listened to tracks. Actual measured counts
belong in the accompanying inspection output. The title “Million Song Dataset”
is not used as a row count.

The original track ID connects the files. A Spotify ID has a different purpose:
it opens the recording on Spotify. Preserving both makes the join auditable.
Invalid play counts and unmatched tracks are accounted for separately. Repeated
user–song counts use their maximum because adding repeated exports can overstate
listening. This decision is documented so somebody can change it if better source
information becomes available.

## Method with examples

Content similarity receives two songs' available audio features and tags. If
both have similar energy and tempo, their distance is small. A small distance
becomes a large similarity. Tags add a separate set-overlap comparison. Missing
features reduce the evidence rather than pretending that missing values are zero.

Shared-listener similarity receives training interactions. If listeners who
played song A also played song B, B can become a candidate for A. A person with
a very large library contributes less weight. Restricting each person's library
before generating pairs keeps processing bounded, at the cost of some coverage.

Graph relevance receives a song ID. It follows relationships through an artist,
tag, genre, or training listener to nearby songs. For example, two songs connected
to the same artist can receive relationship evidence even with limited listening
overlap. Traversal limits protect the application from very large neighborhoods.

The final ranking receives all available scores. A manually chosen weighted
average gives each candidate a combined score. The interface slider lets a user
favor similar sound or shared listeners. The project calls this a balance control
because no rule guarantees that moving it increases diversity.

## Why these tools

Spark handles table cleaning, joins, aggregations, and pair generation without
collecting the full history in Python. Parquet avoids redoing that work on every
run. SQLite provides a portable serving index. Neo4j makes relationships available
for bounded queries and the graph view. Streamlit provides straightforward input
controls and preview players. Plotly supplies readable data charts, while PyVis
lets students inspect individual relationship nodes.

Kafka is unnecessary for files that are not arriving as a live stream. HDFS is
not needed for the current single-machine deployment. No trained model, dense
user–song matrix, or complete song-pair table is constructed.

## Evaluation and limitations

The comparison must use the same held-out interactions for each method. Each
evaluated user's observed training songs are the starting point, and their
held-out songs are the targets. Interaction-derived statistics and graph edges
must come from training only. Validation is available before test evaluation;
the current weights are configured manually rather than fitted on the test set.

Recall and ranking metrics describe recovery of recorded listening, not whether
a person would enjoy the music. Missing interactions are not dislikes. Candidate
caps, missing metadata, nonrandom evaluation-user selection, and incomplete
preview availability limit the conclusions. The graph partly overlaps with
shared-listener evidence, so an improvement must be measured rather than assumed.

Consult `verification.md` and the measured files in `results/` before presenting
any outcome. Unavailable infrastructure is recorded as unverified, not as a
successful experiment. A single-laptop benchmark does not establish distributed
scalability, and a rendered audio control does not establish successful playback.
