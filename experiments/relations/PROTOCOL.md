# Paired controller context after the mask audit — frozen 2026-10-16

Question: does the existing HAIEnd controller view add useful information for the
same15 measured targets, beyond copies and irrelevant dimensions, when normal
training/calibration covers two operating records? Separate context, architecture
and score definition. This is an independent extension, not official reproduction.

## Semantic and data gates

Reuse the15 targets,14 existing HAI context inputs and21 End outputs selected in
the earlier normal-only pilot. Inspect the pinned official digital graphs and
manual before training. For each End output record direct inputs, upstream sensor/
controller boundaries and explicit alarm/deviation paths. Stop graph traversal at
HMI/EWS/GATEOPEN and physical I/O: reachability through a shared HMI must not be
misinterpreted as a measured causal dependency. Graph reachability does not provide
the block transfer function, physical units, current timing, or causal ground truth.

Many End variables process the same measured targets. They are controller-state/
processed-signal context, not automatically independent sensors. Retain this fact
and numerical redundancy results. Do not silently call the earlier21 features
fully semantically certified or claim all controller logic is alarm-free.

Use exact timestamp intersections already verified for normal train1/2/3; no row
shifts, interpolation, record concatenation for window construction, or train4.
For each of train1 and train2 define paired-row intervals:

| Role | Half-open indices | Points per recording |
|---|---|---:|
| fit |0:196608|196608|
| gap |196608:198656|2048|
| validation |198656:231424|32768|
| gap |231424:233472|2048|
| calibration |233472:266240|32768|

Both records already informed development. These are new training/validation roles,
not fresh holdouts. Normal train3 is a development transfer check (whole2048-point
prefix124928), train4 stays untouched. Fit all input scalers on the combined fit
portions only. No earlier model/threshold is overwritten; direct cross-round metric
comparison would confound coverage, scaling, context and training budget.

## Normal-only redundancy audit

For all21 predefined End signals, fit Ridge(alpha1) on every8th fit row to predict
the standardized signal from the29 existing inputs. Compare instantaneous inputs
with current plus causal lags1/8/32, on the same rows after dropping32 points from
each segment. Report per-signal R²/NRMSE and input/parameter counts. This diagnoses
predictability, not conditional independence or proof of a physical function.
Lagged models have more parameters, so their gain cannot establish a memory effect
in isolation. Do not select or delete features based on train3 performance.

## CATCH context comparison

All variants contain50 channels:15 targets,14 existing context,21 added slots.
Use raw standardized End outputs instead of their earlier15 PCA components, keeping
signal provenance visible. Four variants, fixed before results:

1. `existing`:21 zero-valued slots, no extra observed information.
2. `real`:the21 aligned standardized End outputs.
3. `duplicate`:target columns cyclically repeated to fill21 slots (indices0..14,0..5).
4. `noise`:independent standard Gaussian slots, per-record seeds fixed and saved.

The zero-slot control preserves architecture/parameter count but is not equivalent
to physically removing tokens. Duplicate/noise controls match dimension, not all
autocorrelation or frequency statistics. A real-context effect remains conditional
on these representations. Duplicates are regenerated if their source target is
perturbed; otherwise copying could become an artificial independent measurement.

Use the unchanged2048 backbone, stable[a,-a] mask sampler and previously verified
strict exclusion. Only the frequency-specific mask is used in this first stage;
no context×mask×prior grid. Target-only reconstruction loss; the unchanged contrastive
term involves all50 inputs in every group. Parameters, initialized weights and
dropout/Gumbel draws are paired. All variants use the same fit windows, stride128,
batch32,12 epochs (a common maximum budget, no per-method early termination), Adam
mainlr1e-4/masklr1e-5. Select each checkpoint by minimum target validation MSE on
both normal validation segments, with the same fixed inference RNG. Save full
learning curves and best epoch; a final-epoch best is not evidence of convergence.

First an ordinary-GPU preflight verifies finite forward/backward, blocked mass0,
target-only reconstruction, matching RNG and exact duplicate/zero construction.
Then one ordinary A800 job trains the four variants sequentially,2h hard cap.
Stop at nonfinite values and preserve batch/RNG/model/optimizer. Save all outcomes.

Report both normal calibration records separately as well as pooled q99(strict>),
normal train3 MSE/FPR/alarm episodes, and per-channel residual concentration.
Preserve all point residuals. Evaluate time, frequency and fixedjoint(time+.05freq)
scores using the already tested scorer and identical windows; no weight search.
Fit matching15-target PCA95% and IF100trees,max_samples256 baselines on the same
expanded fit data, including PCA fixedjoint scoring. No attack labels enter this job.

Use8 uniformly spaced train3 windows for a bounded actual-forward sensitivity check:
all15 targets,±3 expanded-fit SD,central128-point shifts, matched inference RNG.
Report pre-existing alarms, new coverage, Hit@1/3 and joint success. Also cyclically
replace only added real context between these windows, keeping targets/base context
unchanged; report target output change and alarm change. These synthetic cases are
dependent and need not be physically achievable; retain valve0..100 violations.

## GDN comparator and later evaluation

Pin the author repository d-ailin/GDN at9853899da860682669a134e4af315d036aab4eca.
Inspect its architecture and scoring separately. A modern PyTorch implementation
must be checked against an independent edge-wise calculation before training;
label it an adapted implementation, not the official benchmark's reproduction.
Use target-only loss and the same normal fit/validation/calibration boundaries.
Keep5-step causal prediction,64 embedding/hidden dimensions,topk5 and dropout.2
from the author's demo; select checkpoint only on normal validation. Include a
last-value persistence predictor. Training details and deviations are frozen in a
separate GDN addendum before submission. Do not copy test-residual normalization
or best-test-F1 reporting into the shared frozen-calibration comparison.

Only after these models freeze may both already-observed attack records be scored,
with all variants and controls retained. These new results are exploratory, never
a renewed holdout. No further training/threshold/score selection on attack labels.
Map End attack timestamps explicitly before use. Report52 detection events and
the existing13 partially-covered direct-target events for localization; do not
relax truth mappings to improve ranks. Three seeds/soft priors require a useful,
stable signal and an explicit bounded next protocol; do not spend train4 now.
