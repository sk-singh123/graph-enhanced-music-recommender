# Verification record

This file records completed checks and the limits of the local verification.
It must be read with the JSON files in `results/`; no quality score is implied by
the presence of a working interface.

## Completed on the actual dataset

- Spark inspected both full CSV files: 50,683 songs, 962,037 users, and 9,711,301
  listening records. `results/inspection.json` includes all columns, missing
  values, exact duplicate counts, and identifier coverage.
- Full Spark processing completed in 950.49 seconds with two local workers,
  a 2 GB driver, eight shuffle partitions, and the Windows streaming Parquet
  writer. There were 8,641,219 training pairs and 535,041 pairs in each held-out
  partition. No invalid counts or unmatched pairs were found in this source.
- Three content-only requests returned ten unique recommendations each in
  0.79–2.14 seconds. The corresponding preview URLs accepted audio-header checks.
  Audio was not saved, and audible playback was not verified.
- On the first 100,000 input records, pandas and Spark returned equal aggregated
  tables. pandas took 0.157 seconds; Spark took 34.234 seconds including startup.
  These are single-machine measurements, not a claim that Spark is faster.
- The serving catalog was rebuilt from full Spark outputs, replacing the
  content-only startup catalog.

## Tests and deployment checks

The final run on 4 October 2026 passed all 16 tests in 43.31 seconds, with both
integration flags enabled. Its process exited successfully. Windows printed an
access-denied message during Spark teardown after the test summary; all assertions
passed. The full-data interface smoke check also passed with graph evidence and
ten recommendations, including rendering the connections view and benchmark charts.

Spark and Neo4j integration tests are opt-in and appear as skips unless their
local runtimes are enabled. Checks cover identifiers, missing features, score fallbacks,
multi-song averaging, seed and recording exclusion, evaluation metrics, preview
validation, empty interface states, candidate caps, and split separation.

The initial Spark fixture failed because a native Windows Python worker exited.
The fixture now uses the same JVM SQL path as the pipeline and passes. An initial
empty-Parquet write exposed a Python 3.12 dependency issue; that path was fixed,
and the later full processing run completed. A later pytest attempt could not
access an old temporary folder; using a fresh workspace test directory passed.

Compose configuration validation passed. The Docker engine is not running in
this environment, so image build and Compose startup have not been verified.
Local verification used Python 3.12.14, Java 17, Spark 3.5.4, and Neo4j 5.26.0.
`requirements-lock.txt` records the installed Python package versions.

## Interpretation limits

The full processing time overlaps source inspection and part of a graph import,
so it is an observed run time under contention, not an isolated speed benchmark.
The source inspection itself took 110.07 seconds. Memory values recorded by the
Python process exclude the JVM and are not peak whole-system memory.

Graph import was interrupted after 4,723,000 committed edges. Recovery starts
from the last logged safe checkpoint at 4,700,000 and merges the small overlap.
`results/graph-recovery.json` records this recovery. A recovered import's timer
covers only the recovery invocation; do not present it as total fresh-import time.

Recovery completed with 8,641,219 training edges. The recovery invocation took
256.77 seconds. A full graph audit counted 50,683 songs, 962,037 users, 8,317
artists, 100 tags, and 15 genres. A sample of 1,000 test and 1,000 validation
pairs contained no graph edges. This is a sampled leakage check in addition to
the training-only import and fingerprint safeguards, not an exhaustive edge audit.
The saved shared-listener table contains 5,175,633 bounded, directed neighbor pairs.

The full 100-user test comparison completed for all five methods. Details are in
`results/evaluation.json` and the project report. The weights were not retuned on
these test results. Vectorized content calculations were checked against the scalar
formula, including missing features and tags. A real-catalog interface test returned
ten results with graph evidence enabled and opened the graph view without an exception;
preview networking was disabled only in that UI test.

Processing and fresh graph imports completed at 10%, 25%, 50%, and 100% of
interactions. Each graph measurement used a separate database; server startup
was excluded. The full fresh import took 524.35 seconds. Ten full-hybrid requests
per size include one initial metadata-index build and nine requests reusing it.
See `results/benchmark.json` for individual timings and workload limitations.
The two URLs in `results/preview-checks.json` also passed separate live audio-header
checks; this does not verify audible playback.
