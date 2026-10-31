# Fixed alarms, variable readout and reporting time

Completed 2026-10-31. This is the saved-output study frozen in [PROTOCOL.md](PROTOCOL.md),
with the plotting-only repair in [REPAIR.md](REPAIR.md). It uses the three existing
R50 reference CATCH models, not the new C3 factorial fits with the same seed labels.
No fitting, forward pass, threshold change or new holdout occurred.

## What changes when the detector stays fixed?

All three reference seeds retain **34/52 detected events and 2/52 with a first
positive score available before event end**, under the original support. The
2/52 is an optimistic upper bound that ignores computation and transmission delay. Of the 13 partially target-labelled events,
12 are detected and only one has a score available before its end. Misses and late
reports stay in every denominator. Numbers below are counts, in seed order
2021 / 3021 / 4021, each out of 13.

| Readout | Top1 at first positive sample t | Top1 at actual report q | Top1 at q and before event end |
|---|---:|---:|---:|
| CATCH raw | 0 / 0 / 0 | 1 / 0 / 1 | 0 / 0 / 1 |
| LOO raw | 1 / 1 / 1 | 0 / 0 / 0 | 0 / 0 / 0 |
| LOO fit-RMS | 3 / 3 / 3 | 2 / 2 / 2 | 1 / 1 / 1 |

Here q = floor(t/2048) × 2048 + 2047. The report-clock readout uses the
contemporary trailing 64 samples at q. The earlier t readout is retrospective;
CATCH's window is not available at t. These are directly named target retrievals,
not validated physical root causes or a new alarm detector.

Test2 timing is conditional on the original audited row mapping. Features are
unique at 1 Hz, but label timestamps have minute precision; all rows match their
feature minute, without independently certifying sub-minute label order. See the
[original alignment addendum](../hai/TEST2_ALIGNMENT_ADDENDUM.md). Case durations
and before-end counts use that fixed mapping, not independently verified physical
attack timestamps. No alignment was selected from model performance.

This is a limited improvement in Top1 inspection under fixed CATCH alarms. It is
not uniform across k: report-time Top5 is **4/13** for LOO fit-RMS in every seed,
versus **6/13** for CATCH raw in every seed. Report-time Top3 is 3/13 for fit-RMS,
versus 4/13, 3/13 and 1/13 for CATCH. Keep the complete
[localization summary](evidence/cpu-v2/localization_summary.csv) and
[936 event/readout rows](evidence/cpu-v2/inspection_events.csv).

The older **7/13** fit-RMS Top1 result used LOO's own first alarms. It cannot be
carried over to CATCH's alarm times: switching the detector changes when the
variable evidence is read. The fixed CATCH scores retain their original false
alarms; a better readout neither introduces a new threshold nor fixes those alarms.
Only the original 2021 reference has the saved train4 CATCH confirmation here;
do not invent train4 FPR measurements for the other two seeds.

## Two cases chosen before this analysis

The metadata rule selects A102 (earliest eligible event) and A233 (longest eligible
event), with seed 2021 fixed for figures. All three seeds' traces remain available.
Event shading is evaluation annotation, unavailable to the detector.

- **A102 / P1_PIT01:** 199 points; first positive sample t is 50 seconds after
  event start, but q is 443 seconds after start. CATCH/raw-LOO/fit-RMS target ranks
  are 6/1/1 at t and 5/11/13 at q. A promising retrospective readout disappears
  by the time the CATCH score is available, after the event has ended.
- **A233 / P1_LIT01:** 2,052 points; t is at the event start and q is 1,495 seconds
  later, still within the event. Ranks change from 6/5/4 to 2/2/1. CATCH is already
  alarming in part of the preceding context: t means the first positive sample
  inside the event, not the onset of a newly triggered alarm episode.

These examples explain the full-event table rather than add independent evidence.
See [selection metadata](evidence/cpu-v2/case_selection.json), the original
[case figures](evidence/cpu-v2/figures/) and the compact report figures under
`reports/course/figures/`.

## Normal-transfer case

The entire 196,608-point train4 prefix (54.61 hours), all eight equal blocks and
all 15 targets are retained. Original-unit PCV02 observations and LOO predictions
are reconstructed from saved fit-scaled inputs/residuals. Disjoint 60-second bins
are only a display device; metrics use all points, including the final short bin.

The original result is unchanged: LOO FPR 25.1175%, CATCH 2021 FPR 1.0462%; PCV02
accounts for 90.9433% of LOO false-alarm residual energy. Its last two block means
are approximately 12.26–12.27% observed versus 11.86%/11.77% predicted, with
97.59%/100% block FPR. This describes normal-regime model error, not the physical
cause of the operating change. No recentering, channel deletion or recalibration
was performed. [Full block tables](evidence/cpu-v2/train4-all-target-blocks.csv)
reproduce all 120 target/block rows and all 16 burden rows exactly.

## Integrity and execution

Job 13429343 failed in plotting after all numerical stages, due to the
`Axes.set(linthresh=...)` API call. Failed source d69bf21 and cpu-v1 are retained.
Repair source 54748e3 changes that API and requires every numerical product to
match the failed run. Debug replacement 13429442 was cancelled while pending
under the shared debug account limit. The same CPU task completed as 13429633
in ordinary i64m512u: **19 s, exit 0:0**, with 2 CPUs/8 GB and a 5 min limit.

The completed package has 32 named checks: the 520-row historical event table,
eight attack-score arrays, full denominators, case selection, normal 120/16 rows,
17 byte-exact failed-run products and source/input hashes before/after execution.
All 25 manifest-listed products were downloaded and SHA256-verified. See
[checks](evidence/cpu-v2/checks.json), [manifest](evidence/cpu-v2/manifest.json),
[job ledger](jobs.json), and [retained failure](evidence/cpu-v1-failed/status.json).
The main practical conclusion is a readout/time tradeoff, not a promoted detector.
