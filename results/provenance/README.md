# Call-level provenance

The full append-only provenance log `llm_calls.jsonl` (6,422 API attempts:
5,939 successful returned-model records and 483 failed or incomplete
attempts; timestamps, task tags, requested and returned model identifiers,
attempt numbers, usage fields and error records) is **not** part of the
public package, consistent with the paper's Data availability statement. It
is available from the corresponding author on reasonable request.

All matched-record tables that the timestamp-order reconstruction produces
from this log are already included in `results/ablation/`
(`*_matched_records.csv`, `*_nemenyi_pvalues.csv`, `nemenyi_summary.json`),
so every reported statistic can be recomputed without the raw log.
