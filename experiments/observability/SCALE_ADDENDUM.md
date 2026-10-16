# Residual scale versus structural blindness — follow-up freeze, 2026-10-17

This is explicitly motivated AFTER the initial atlas, which found no improvement
passing the two-dataset triage. It is not retroactively preregistered. Preserve the
initial results. No additional models, datasets, attack data or train4.

Ranked explanations for weak SWaT coverage:
1. A small set of normally difficult channels dominates the pooled calibration
   tail. Predict: normal tail energy concentrates; scaling each residual by its
   validation RMS reduces that domination and changes continuous-channel coverage.
2. Averaging across51 channels dilutes isolated deviations. Predict: after exactly
   the same RMS scaling, maximum aggregation helps some isolated cases, with a
   separately measured normal-FPR/localization cost.
3. Some changes lie in a model's low-response directions. Predict: per-channel
   scaling cannot create a response to an exactly zero residual change, regardless
   of aggregation. Deliberate retained-PCA-direction probes distinguish this case.

Freeze two existing models Q and LOO; for each, compute each channel's residual
second moment on the original pooled NORMAL VALIDATION periods. Scale e_j^2 by
max(E_validation[e_j^2],1e-12), without recentering or test adaptation. The floor
only handles exact/near-constant residuals and is reported. Compare mean and max
aggregation; each threshold is its original pooled NORMAL CALIBRATION q99. Four
scoring variants/dataset, no scale/quantile grid or model refitting. All channels
remain scored. Reuse all680 HAI/1680 SWaT cases, shape/direction/amplitude/background.
Original Q/LOO mean scores and per-case new coverage must replay exactly.
Channel rankings use scaled squared residual energy; neither means causal truth.

Audit all channels, raw and scaled normal residual energy, the raw calibration
top1% energy contributions, and fit-only unique value counts. <=4 distinct values
is an empirical low-cardinality category, NOT certified actuator semantics.
Keep normal FPR, interior/new coverage, joint localization and coordinated probes.
The same advancement requirements apply; compare each variant to its raw parent,
and always show PCA Q as an independent baseline. Passing is a pilot signal only.

This is classical residual normalization/aggregation, consistent with the need to
separate models and scores in Garg et al. (https://arxiv.org/abs/2109.11428), not
a new detector claimed from renaming. Earlier empirical-tail scoring negatives
remain valid; this is a different fixed second-moment scaling check.
One ordinary CPU job,4cores,16GB,20min cap, both datasets sequentially.
