# Independent evidence review

**Signed:** Codex independent review agent `paired_replication`, 2026-10-31.
This is automated agent review of the saved evidence and analysis code, not
independent student reproduction or a new model run. No blocking discrepancy
was found. Frozen source and outputs were not modified.

## Checks performed

- All **25 product hashes** in `evidence/cpu-v2/manifest.json` and all **8
  current source hashes** matched.
- Independently compared the complete numerical products in the archived
  failed `cpu-v1`, completed `cpu-v2`, and repository `evidence/cpu-v2`:
  **17/17 byte-identical** (14 CSV files and 3 JSON files). The 17 recorded
  comparison receipts cover exactly this set. The old failure was in figure
  creation; its scientific tables were preserved by the plotting repair.
- Independently aggregated **156 detector rows**, **936 inspection rows**,
  and **18 localization summary rows**. Every seed retains all 52 events;
  every readout retains the 13 eligible events, split 4+9 across records.
  Readout choice leaves detection, first alarm and coverage unchanged.
- Matched all 156 fixed-detector rows to the corresponding CATCH rows in the
  stored historical 520-row table. The 120 normal target-block rows and 16
  normal burden-block rows also match their historical files byte for byte.
- Checked both case metadata, sample indices, window availability indices,
  event durations and target ranks against the exported case tables. The
  60-second normal display bins cover all 196,608 points, including the last
  48-point bin; their weighted FPR matches the unaggregated block summaries.

Raw-array regeneration of the full historical table was not independently
rerun here; the original run's exact-anchor receipt remains in `checks.json`.
No thresholds were fitted or models executed in this review. The fixed cases
use annotation metadata (earliest and longest eligible), not ranking outcomes.

## Interpretation to preserve

All three seeds detect **34/52** events, but the saved window scores are
available before event end for only **2/52** (A107 and A233); just A233 belongs
to the 13 eligible events. Ignoring computation time makes this timely count
an optimistic upper bound.

With CATCH alarms fixed, LOO raw to fit-RMS Top1 changes from **1 to 3/13** at
`sample_t`, and from **0 to 2/13** at `report_q`. Timely Top1 is only **1/13**
for fit-RMS. This readout comparison does not improve detection or false
alarms, and must not be merged with the earlier LOO-own-alarm 5-to-7/13 result.
The same partial target annotations and records are reused across seeds.

A102 lasts 199 seconds. For seed2021 its first positive sample is 5750, but
the score becomes available at 6143, 244 seconds after the exclusive event
end. LOO raw / fit-RMS target ranks change from 1/1 at the sample to 11/13 at
report time. A233 lasts 2052 seconds; its score waits 1495 seconds, then LOO
raw / fit-RMS rank the target 2/1 with 557 seconds remaining. These cases
explain the timing distinction; they are not additional independent evidence.

Normal-transfer FPR remains **25.11749% for LOO** and **1.04624% for CATCH**.
PCV02's last two blocks retain biases of 0.4051 and 0.5032 percentage points,
with squared bias accounting for 96.57% and 99.64% of MSE. These are unchanged
diagnostic observations, not evidence that a corrective method has succeeded.
