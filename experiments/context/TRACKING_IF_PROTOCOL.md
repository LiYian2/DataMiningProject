# Tracking features and normal coverage — frozen development experiment

Prepared 2026-10-15 before fitting or scoring the new candidates. The preceding
train3 failure motivates this experiment; train2 and train3 are development data.
Normal train4 and real attack files are not read. All computation uses ordinary
CPU Slurm on dm1. Preserve all outcomes, including failures.

## Fixed comparisons

Use the same 15 boiler targets, original train1 fit rows [0,170393), and normal
threshold rows [239616,266240). Each score uses its own strict > empirical q99
threshold. No threshold/feature/hyperparameter selection on train2 or train3.

1. Existing IF on the 15 fit-standardized targets, replayed without refitting.
2. IF on those targets plus six raw valve commands (21 features).
3. IF on those targets plus six tracking errors Z-D, in percentage points.
4. IF on those targets plus Z-D using a fixed cyclic permutation of commands.
5. IF on those targets plus six independent standard-normal noise features.

The valve order is FCV01, FCV02, FCV03, LCV01, PCV01, PCV02; shuffled command for
valve i is command (i+1) mod 6. The manual documents all six D/Z pairs in percent.
These tracking features are an independently specified baseline, not a verified
implementation of DOI10.3390/fi18060308. They are not conservation laws, and finite
actuator delay/deadband means instantaneous Z=D is not an exact physical law.

All new forests have 100 trees, max_samples=256, max_features=1.0, seed=2021,
bootstrap=False and four CPU workers, matching the old IF. Added dimensions have
fit-only standardization; no clipping. Noise uses independent record seeds 12021,
12022,12023 and is fixed during counterfactuals. Report actual tree nodes, feature
split counts, runtime and memory. The four 21-dimensional candidates control the
change in feature-selection opportunity. Raw commands and correctly paired
tracking errors carry the same information conditional on the targets: D=Z-(Z-D).
Any advantage between them is representational, not additional information.

## Data and interventions

Use the previously verified exact paired timestamp ranges for normal records
1/2/3, although End signals themselves are unnecessary here. Assert lengths and
boundaries; do not interpolate or cross recording boundaries. Keep validation,
threshold and independent-record statistics separate.

Repeat the existing fixed intervention: 16 evenly spaced complete 2048-point
windows per record, each of all 15 targets separately shifted +/-3 original fit
SD, for central 128 or whole 2048 points. Regenerate tracking features from the
perturbed target and unchanged command. Report clean/changed coverage, new alarms
excluding pre-existing alarms, event hit, and valve/non-valve summaries. IF has
no residual channel ranking: do not manufacture Hit@k or causal localization.

For the six valve pairs only, also apply whole-window command-only changes and
coordinated D/Z changes, with the same absolute shift as the target intervention.
The latter leaves the correct tracking error exactly unchanged, but changes the
raw target; this checks feature invariance, not that the whole detector is invariant.
No clipping of artificial values: report out-of-[0,100] fractions. These are algebraic
stress tests, not certified physically realizable attacks or normal trajectories.
Joint-feature IF alarms under command-only corruption cannot identify a bad sensor.
No independent-sample significance tests on correlated synthetic cases.

## Normal coverage and lag audit

For all six pairs and all five periods (fit, validation, threshold, train2, train3),
report actual-unit mean/SD/ranges, tracking bias/RMSE, command variation and range
coverage. For every target report how +/-3 fit SD compares with its own observed
variation; near-constant scaling is evidence to investigate, not permission to
drop a difficult channel. Measurement precision/observed increments are not a
certified physical sensor noise floor.

Inspect only causal lags {0,1,2,4,8,16}s: compare Z(t) with D(t-lag), with all lags
using the same rows after dropping the first 16 seconds of each period. Show all
lags. Select a lag by minimum fit-period identity RMSE (ties choose smaller lag),
then report its unchanged validation/train2/train3 error. Do not use future command
values or fit affine gains/offsets in this audit. No lag feature is added to the
forest in this frozen experiment. Separately report stationary-command rows
(exactly unchanged for the prior 16 seconds), where these lag choices are identical.

## Decision

Compare both false alarms and added target sensitivity against raw-command,
shuffled and noise controls, and retain the existing PCA comparison. A gain confined
to the six hand-constructed perturbation pairs is not general anomaly-detection
superiority. A candidate must not buy sensitivity through materially worse normal
false alarms on either development record. No three-seed expansion or train4 use
until this decision is recorded. The audit informs a bounded next CATCH experiment;
it does not complete trained context/mask or soft-prior proposal items.
