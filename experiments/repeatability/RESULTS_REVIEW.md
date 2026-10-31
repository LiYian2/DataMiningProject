# Three-seed result review

**Signed:** Codex automated review agent `paired_replication`, 2026-10-31.
Independent saved-table audit of evaluation job13429890; not student
reproduction or a new inference run. No blocking discrepancy was found.

## Integrity and completeness

The candidate-freeze hash, all **77 source-inventory hashes**, and all **32
recorded CSV hashes** match. An additional check against the candidate freeze
matched 184 available new-training metadata/order files and 100 historical
files, including all 16 available bound manifests. Historical2021 table inputs
retain their frozen hashes and agree with the combined tables.

Independently checked the complete **72-row** metric grid (3 seeds × 4 cells ×
2 records × 3 scores), all 180 normal-period rows, all **504** signed contrasts,
and all **1364** descriptive summary rows. Raw four-cell values reproduce every
interaction; means, sample SD (`ddof=1`), ranges and sign counts agree within
2e-12 absolute floating-point tolerance. TIME is exactly the declared subset.

All **1872 event rows** retain 52 events per cell/score/seed (14+38); localization
retains all 13 eligible events (4+9), including misses. Recalculated detection
coverage, event counts and whole-event localization from these rows; missed
events have zero joint success. Precision/recall/F1 agree with event coverage
and normal FPR counts. The original 8-row warmup, 53,248/229,376-point prefixes,
and frozen thresholds remain unchanged.

Both new-seed prediction barriers, label audits, 32 exact normal replay checks,
and eight immutable-model-state receipts agree. Evaluation records zero training
or threshold updates and no train4 access. Bulk residuals, score arrays and
weights were not downloaded: their recorded hashes and execution receipts were
checked for consistency, but AP/ROC were not independently regenerated from
arrays in this review.

## Primary result

Here `I = (frequency-real − frequency-copy) − (shared-real − shared-copy)`.
Values below are **AP percentage points** (`100 × I`), not relative percentages.

| Record | Seed2021 | Seed3021 | Seed4021 | Mean ± sample SD |
|---|---:|---:|---:|---:|
| test1 | +0.051211 | +0.121907 | −0.105711 | +0.022469 ± 0.116500 |
| test2 | +0.127420 | +0.076854 | −0.007967 | +0.065436 ± 0.068412 |

Both have two positive seeds and one negative seed. Their ranges are
[−0.105711, +0.121907] and [−0.007967, +0.127420] pp. This does not establish a
seed-stable positive TIME interaction or a useful general detection improvement.
It also does not establish equivalence or prove that the interaction is absent.

FREQUENCY and JOINT are fully retained. FREQUENCY test2 has three positive
interactions, with mean +0.018348 pp; FREQUENCY test1 and both JOINT records have
mixed signs. This secondary observation does not replace the frozen TIME
primary endpoint.

## Secondary effects and interpretation

- TIME event macro-coverage interaction on test1 is positive for all three
  seeds: mean **+0.518815 pp**, sample SD 0.140689 pp. Test2 is mixed, with mean
  +0.005535 pp. Event hits cannot substitute for this internal coverage.
- TIME normal-FPR interaction on the normal portions of the attack records
  changes sign across seeds: means **−0.005306 pp** (test1) and **+0.004073 pp**
  (test2). False-alarm-episode interaction averages **+0.525279/hour** and
  **+0.260675/hour**; positive is worse for this metric. Thus the coverage
  observation alone is not a net operational improvement.
- For TIME whole-event joint Top1, every cell/seed scores **1/13**. Within
  each mask and seed, real versus copy also has identical joint Top3 and Top5
  counts. These TIME outputs provide no localization gain from the three real
  context channels; they do not measure first-alarm or timely localization.

This repeats **C3 real3 versus copy3**, retaining the same R50/T15 setup. M6's
real-context versus zero-context comparison asks a different question and has
not become a three-seed M6 result. The three seeds describe training variability
on the same two previously observed records and partial target annotations;
they are not independent datasets, fresh holdout confirmation, significance
tests, or complete causal truth. Retain the bounded negative/mixed finding and
the test1 coverage detail without adding seeds or choosing another score based
on these outcomes.
