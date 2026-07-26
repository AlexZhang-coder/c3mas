# Data artifacts

## tweet_ids/

One file per market with the post IDs retained after deterministic cleaning
(the exact analysis corpus of the paper, Table 1):

| File | Market | IDs |
|---|---|---|
| `GB_clean_ids.txt` | United Kingdom | 6,781 |
| `BR_clean_ids.txt` | Brazil | 6,009 |
| `JP_clean_ids.txt` | Japan | 5,186 |
| `DE_clean_ids.txt` | Germany | 3,313 |
| `TH_clean_ids.txt` | Thailand (auxiliary) | 962 |

Per X platform terms, only these identifiers are redistributed. Researchers
with their own X API access can rehydrate the underlying public posts from the
IDs; posts deleted or protected since collection (window: 2025-10-01 to
2026-03-31) will no longer resolve, which is inherent to platform-compliant
sharing.

## corpus_summary.csv

Aggregate retained-corpus counts produced by the cleaning pipeline
(`data_pipeline/clean_all.py`).

## Not included here

Raw post text, author identifiers (even hashed), cleaned per-post tables,
per-post multilingual embeddings, and cluster evidence excerpts are not
redistributed. Aggregate result artifacts, matched-record tables and
figure-source manifests are in `results/`; anything beyond that is available
from the corresponding author on reasonable request, subject to platform
terms.
