# Frozen-detector localization: new development stress

This prospective stage follows the completed localization pilot, where GLRT and
RMS both achieved581/600 jointHit1 versus raw501/600. The pilot permits this new
stress, but does not establish an advantage of direction matching over RMS.
GLRT remains the sole candidate; all five readouts remain mandatory controls.
No retrospective winner substitution or changes to the original pilot gate.

## Frozen objects and replay

Read `results/next19/localization-pilot-v1/geometry.npz` and the original
`results/evidence_paths/path-ridge-v1/model.npz`, normal scaler and pooled q99
threshold. Reuse H, its inverse, fit RMS, loaded covariance inverse-times-H and
signature denominators. Do not refit predictor, geometry, intercept, scaler or
threshold. Do not select a new shrinkage, score, window or target subset.

Verify the complete prior manifest output map, its source/input freeze, the
original source/input hashes and successful gate/checks. The new source/input
freeze contains the three new files, all original pilot sources, all original
pilot inputs and every prior manifest output, plus its status/manifest. Hashes
are checked before and after execution. Prior scientific records remain intact.

Replay all five original normal residual/score arrays using the original8192-row
BLAS calls, all normal table fields and pooled q99 exactly. Reconstruct all600
original coordinate case rankings for all five readouts from the saved event
mean contributions and original detector curves, requiring exact table fields.
This ranking replay is deliberately a saved-statistic replay, not a new geometry
fit or a second original-atlas forward. No numerical tolerance applies to these
historical comparisons. Only the existing algebraic certificate uses
`atol=1e-12,rtol=1e-10`.

## Backgrounds and fixed832 cases

Train3 remains development. New case specifications and backgrounds do not make
this a fresh normal holdout or unseen attack test; train4 and attacks remain unread.
Use complete2048 windows with132 preceding samples, indices1..60. Exclude original
atlas indices `{1,20,40,60}` and phase indices `{1,9,17,25,34,42,50,59}`. From the
49 remaining indices select `linspace(0,48,4,dtype=int)` positions. The resulting
fixed backgrounds are **2,21,39,58**. No values, excitation or outputs participate
in this choice. These indices are distinct; their132-point context prefixes may
reuse samples elsewhere in this already observed record.

Each event is centered in its2048 window. Input computation retains the original
2180-row prefix-plus-window layout and extra21 zero slots. All perturbations are
applied in float32, to the original standardized29 inputs, before frozen LOO
prediction. Signed events use the listed amplitude without dose adaptation.

| Family | Fixed generator | Cases |
| --- | --- | ---: |
| single_bias | 4 backgrounds ×15 targets ×durations128/512 ×amplitudes.5/1 ×signs−/+ | 480 |
| flatline | 4×15, duration512; hold the value immediately before the event | 60 |
| dropout | 4×15, duration128; replace by standardized fit mean0 | 60 |
| paired_bias | 4×15 ring pairs `(j,(j+1)%15)` ×sign patterns `++,+−`; amplitude1, duration512 | 120 |
| context_bias | 4×14 original non-target inputs ×signs−/+; amplitude1, duration512 | 112 |

The ring is in the original target-column order, not a physical adjacency claim;
each target occurs in two pairs per background/sign pattern. These cases are
synthetic sensitivity/identifiability tests, not validated physical faults.
Dropout is mean replacement, not a model for missing-value telemetry. Preserve
all cases, including low-excitation or zero realized float32 change.

Save nominal support, actual changed-input support, actual changed-target support,
changed-point count and realized total RMS. A pair with only one changed target
cannot count as successful localization of two faults. Keep nominal-both-in-top2
and its strict joint counterpart alongside actual-support Recall2; never improve
a two-fault claim merely by shrinking its denominator to the realized one target.

## Fixed detector, five attribution readouts

Every case retains original `mean15(e²)` and strict `score > original q99`; one
shared detector hit/coverage is used by every readout. No routing or rejection.
Compare raw, RMS standardized, unwhitened signature match, full inverse diagnostic
and GLRT exactly as specified in `LOCALIZATION_PROTOCOL.md`. Readouts never supply
scores or thresholds. Check `delta @ ([I15;0]-B)` against the full residual change,
including context perturbations, without changing any predictor coefficients.

Rank each readout's mean contribution over the entire known event, stable ties by
original target order. Do not subtract clean residuals or clean contributions.
The paired clean trajectory is used only for integrity, background/new coverage
and algebra. Known evaluation boundaries are not an online event detector.

Save signed event-plus132-tail residuals, valid lengths, original score/alarm
curves, baseline curves and all5×15 event mean contributions per case. Zero padding
beyond valid length never enters metrics. Save all4160 case/readout rows.

## Denominators and prospective decision

All600 single-target cases form the primary denominator. Report all rank,
unconditional Hit1/3/5, joint detection-and-Hit1/3/5 and conditional Hit given a
detected event; misses count0 in joint metrics. A zero-dose case may have a nominal
rank for description but **never** counts as a correct localization. Retain it in
the fixed600 denominator. Report nonzero, zero-dose, detected and detected-nonzero
counts. Conditional primary denominator is all detected cases; an additional
nonzero-conditional field states its smaller denominator. Undefined conditional
metrics are null, not fabricated zero or removed cases. Report overall, each
family, all15 targets, four backgrounds, requested dose/duration and sign. Every case also retains baseline hit, any newly alarming point, event/background/new internal coverage. Single and paired summaries report all three coverages and both extra hit counts; joint-new-Hit is descriptive only. The gate retains the original detector hit definition.

For120 paired cases retain actual-support Recall2 (null when support is empty),
its all120 denominator version with undefined cases counted0, and joint Recall2
including missed events as0. Retain nominal both-in-top2, actual-two-in-top2 and
joint counterparts. Joint nominal both requires both nominal targets actually
changed. These are diagnostic, not promotion conditions.

For112 context cases there is no T15 source label: report fixed detection and
coverage plus the distribution of target-only top recommendations among detected
cases. Do not report target accuracy or claim these recommendations identify the
physical source. Existing algebra shows context changes can mimic target mixtures.
All ranking arms still report; no post hoc context-based abstention is introduced.

The sole GLRT candidate passes this development stress iff:

- Its jointHit1 count over all600 exceeds raw by at least30 (5pp).
- Its jointHit1 count is not below RMS.
- At least10/15 targets have nondecreased jointHit1 versus raw (40 cases each).
- Each family loses no more than5pp: bias at most24/480, flatline/dropout at most3/60.
- All frozen detector, historical replay, algebra and provenance checks pass.

The decision is `PASS_DEVELOPMENT_STRESS` or `STOP`; neither is unseen-data success.
The original pilot gate and this new600-case gate are separate. If weak anomalies
leave insufficient detection headroom, report STOP without changing the score,
threshold, amplitude, family or denominator. Pair/context results cannot rescue a
failed gate, and a stronger control cannot replace GLRT. Any tie with RMS remains
a tie and supplies no GLRT-specific advantage. A positive observed joint-count difference is only that observed difference, not a significance or practically valuable advantage claim. All controls and failures stay.

## Execution and scope

Parent creates `LOCALIZATION_STRESS_FREEZE.json` from the script's
`--root /path/to/dm --list-freeze-paths`, binds actual hashes and commits before
scheduling. Output must be the fresh `results/next19/localization-stress-v1`;
overwrite is refused. Use debug CPU4/8GiB/5minutes, no GPU request,4 BLAS threads,
CUDA hidden, Python240s and shell TERM260s/KILL280s. This is a short CPU validation,
not a new training run. Hashing/replay is included in the budget. Save failed case,
phase, partial rankings and failure arrays; no automatic continuation or relaxed
comparison. Actual Slurm receipt and application RSS/timing remain separate.
