# Fixed CATCH alarms and inspection readouts: saved-output CPU analysis

Frozen prospective analysis, 2026-10-31. This is not a new holdout, model,
threshold, graph fit or detector promotion. It answers the optional readout
question in GitHub issue1 and supplies report cases from existing outputs.
Run only after review, source commit and freeze. No GPU; debug2CPU/8GB/5min,
internal270s timeout. A failure retains its directory and stops the analysis.

## Immutable detector and complete denominators

Use the three existing CATCH R50 training seeds2021/3021/4021, their original
TIME scores, normal q99 thresholds and full existing test1/test2 prefixes.
Strict `score > threshold` is unchanged. First exactly reconstruct every row
of the earlier triage `real_events.csv` (all520 rows, including old LOO and
CATCH readouts) and verify all eight saved attack-score arrays from residuals.
Exact means bitwise numeric equality after round-trip CSV parsing, not a loose
tolerance. The same frozen triage helper defines trailing64 and stable ties.

For each fixed CATCH alarm vector compare three readouts: CATCH raw residual
energy, LOO29 raw residual energy, and original fit-RMS LOO energy. LOO weights,
scaler, geometry and its own threshold remain unchanged; its threshold is only
shown for context and never gates the combined inspection readout. This is
fixed-alarm variable retrieval, not score fusion or an improved detector.

For every one of52 events retain misses;13 have partial directly named T15
targets. No event has complete physical root-cause labels. Two separate clocks:

1. `sample_t`: rank trailing64 contributions ending at the first positive
   CATCH score sample t. These are retrospective sample-index retrievals.
2. `report_q`: rank the CURRENT trailing64 contributions at
   q=floor(t/2048)*2048+2047, when that CATCH window has become available.
   LOO at q uses contemporaneous observations through q, not future samples.

For both clocks retain late reports. Joint-before-end means q<event end AND
retrieval correct; misses and late reports contribute zero, never leave the
13-event denominator. Report detected/52, available-before-end/52, and per-seed
joint Top1/3/5, recall, full-event coverage and joint point coverage over all13.
For point coverage, each positive sample's report index is its own window end.
Report-clock ranking can occur after the event; this is delayed target
retrieval, not verified root cause, a new alarm, or early online detection.
Do not choose a readout/threshold on results or add seeds after seeing outcomes.

## Predetermined real cases

Choose only from metadata, before new ranking results: earliest eligible event
by(record,start)=A102; longest eligible event (ties record/start)=A233. Assert
both selections. These are explanatory cases, not extra independent evidence.
Plot seed2021 fixed in advance; CSVs retain all three seeds. Display every second
from256s before the event through256s after its end, extending to128s after its
first CATCH score's report q if necessary. Clip only at record boundaries.
The event shade is evaluation annotation, unavailable to the detector.

For each case export its direct target's observed signal and reconstructed
CATCH/LOO predictions in ORIGINAL FIT standard-deviation coordinates; this is
the fixed training scale, not a per-case normalization. Residual sign is
observation minus prediction. Export score and frozen threshold, target ranks
for all three readouts at t and q(t), sample/report indices, and flags. Mark the
first positive sample versus score-availability time with an explicit arrow.
Use no optional report128 rerun: its existing STOP remains unchanged and can
be discussed from its published table separately.

## Whole normal-transfer case

Read saved train4 inputs/residuals/scores, never the raw CSV or new data. Use
the original-unit fit means/scales in `all_target_drift.csv`. Reconstruct the
120target-by-eight-block descriptive rows exactly against the committed
drift-companion CSV, and all16 model-by-block burden rows against the original
diagnosis table. Keep all8 consecutive24576-point blocks and both CATCH2021/
LOO FPRs. Figure PCV02 through the entire196608 points/54.613hours: use disjoint
60-second descriptive display bins, retaining observed min/max/mean and LOO
predicted mean; the last short bin is retained. The full-resolution saved
inputs remain the source of metrics. This does not adjust the predictor or
threshold; mean drift is a descriptive model error, not physical causality.

## Artifacts and failure behavior

Default output `results/inspection_cases/cpu-v1` must not exist. Verify frozen
input/source SHA256 before analysis and again at completion; write status,
checks, full event rows, per-seed summaries, case metadata/CSVs, normal tables,
and standalone PNG/PDF figures. Record actual Git HEAD, elapsed CPU job time,
thresholds, source/input/output digests, and no fitting/forward calls. Figures
can be rebuilt locally from these small CSV/JSON outputs with the same
`figures.py`; do not mutate an immutable completed result directory to redraw.

Necessary checks are the meaningful old-result anchors, exact labels/event
partition, all52/all13 denominators, unchanged alarm counts, q bounds and
causal trailing64 indices, metadata case-selection rule, and saved-normal
replay. No GPU or new model testing is justified by this report analysis.
