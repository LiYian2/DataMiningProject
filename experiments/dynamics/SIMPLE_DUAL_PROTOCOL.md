# One necessary fusion control after the pilot: self + frozen PCA

The original pilot separated self/correction/context and an equal-rule dualscore.
PCA beats shuffled-dual on normalFPR and128point newcoverage, but synthetic joint
Hit1 differs (66.67% vs100%). A comparison only against PCA alone could attribute
the self predictor's local sensitivity to the new graph. Therefore add exactly
one no-training comparator: frozen self2021 + frozen PCA from the matched prior
round, with the IDENTICAL validationq99-normalized max and calibrationq99 rule.

Use the15target scaler, periods,720shift and288semantic cases unchanged. Thresholds
of standalone components stay fixed. The new max-score threshold is derived only
from the two normal calibration segments, before any interventions. There is no
weight grid, model refit, training, attack/test4 access or seed search. Per-time
attribution uses the winning branch's normalized channel energies, exactly as in
the neural dualscore. All component/dual outcomes are retained.

Verify saved self/PCA normal residual/score replay before probes. Recompute self
forecasts from altered histories, PCA from altered measured targets. A command-only
change cannot affect either component; a coordinated change equals position-only
for these observation-limited components. That is an information boundary, not
proof that command anomalies are unimportant or that their alarms are false.

This is an explicitly post-pilot control prompted by the observed negative-control
ordering. It is not a preregistered novel method or a claim of an unseen-data win.
One ordinary dm1A800job,5mincap, no optimizer. Preserve every original result.
