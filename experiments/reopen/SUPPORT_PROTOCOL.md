# Target-excluded normal-support feasibility audit

Frozen before new results on 2026-10-18. Post-hoc motivation is disclosed: the
previous DC and state/identity attempts failed, and LOO overpredicts PCV02 in
train3 even though ordinary CATCH follows its normal level. All 15 targets and
five normal periods remain in the diagnostic. No normal/attack classification
claim is inferred from a support score.

## Fixed data, estimator and support definition

Reuse the original float32 `results/relations/normal-data-2021/train{1,2,3}_real.npy`
and scaler. Only the first 29 columns are used. Fit moments on train1 and train2
`[0,196608)` (393216 points). Read validation1/2 `[198656,231424)`, calibration1/2
`[233472,266240)` and train3 `[0,124928)`. No rows are reclassified as untouched;
train3 is already observed development data. Do not read train4 or raw attack files.

For each context index set K, use squared regularized Mahalanobis distance
`d_K(x)=(x_K-mu_K)' (Cov_K + 0.001 I)^(-1) (x_K-mu_K)` in the unchanged
fit-standardized units. Moments use all fit points, float64 arithmetic. No
regularizer/feature/quantile search. This global ellipsoidal proxy is not proof
of density support, conditional coverage, or physical plausibility.

Two deliberately distinct access sets:

1. For each target j, all other 28 base variables, excluding j.
2. One common set of the 14 non-target base variables (indices 15 through28).

The second excludes every scored target. Neither set is certified exogenous:
commands and other measurements can indirectly depend on the target and can be
affected by real faults. A coordinate-only digital change does not model that.
Calibrate each distance cutoff at pooled calibration1/2 q99, strict `>`.
Calibration-period percentages are descriptive calibration values, not validation.
Also report context fit-min/max range violations as a descriptive check that does
not depend on ellipsoid orientation. It is not an alternative selected detector.

## Saved predictors and diagnostics

Use fixed seed2021 `reference-2021-v1` CATCH TIME and `path-ridge-v1` LOO29.
Read their saved normal residuals, scores and thresholds only. Recompute mean
squared15-target scores and require exact equality; require exact old pooled
calibration thresholds. No neural model or checkpoint is loaded, no predictor
is trained and no anomaly threshold changes.

Retain every target and period. Report support distance/cutoff, unsupported
fraction, context range violations, target own fit-range violations, and target
mean shift in old fit units. On all/supported/unsupported points report each
model's target residual mean/MSE (in original fit-standardized units) and fixed
pooled normal alarm rate.
Report explicitly, for each support definition and each original alarm mask:
`alarm & unsupported`, `alarm & supported`, `alarm | unsupported`, support-only
and alarm-only fractions, all divided by the complete period size. Unsupported
points remain in the denominator; they are never silently relabeled normal.
Also report per2048-window unsupported fraction and model error/alarm rates so
temporal concentration is not disguised by pooled point counts. No iid p-values,
confidence bounds or probability-of-error guarantees are produced.

Also retain the union of the15 target-specific support flags and the flag for
each model's largest-residual target. The union is not a1% support alarm: its
constituents were calibrated separately. The largest-residual-target view is
descriptive and uses the observed residual to select a target; it is not a
target-independent deployed gate. Include both accepted-set conditional FPR
and the accepted alarm fraction over all points. Never report only the former.
Store fit min/max/constant status, covariance eigenvalues/effective rank and
regularized/unregularized condition numbers; regularization and unseen nonlinear
combinations limit what the global distance can establish.

Necessary implementation checks: finite symmetric covariance and distances;
393216 fit rows; exact target order; old saved-score/threshold replay; a fixed
16-point target-change fixture must leave its target-excluded distance exactly
unchanged; changes to all15 targets must leave non-target14 distance unchanged.
Persist original source/input hashes before and after. New output path must not
exist. Stop on failed checks; retain traceback instead of retrying blindly.

## Decision and cost

This audit has no candidate promotion gate and selects no new alarm rule. If
context support misses the known normal shift, a simple support gate lacks the
claimed explanatory information. If it flags almost all normal transfer points,
abstention may have unacceptable operational cost. Either outcome limits the
next design. Report all targets/periods even if the motivating valve is atypical.
Any later support-aware detector must separately measure retained anomaly
coverage and review burden, with normal-only fitting and frozen perturbations;
current normal evidence cannot establish that benefit.

One ordinary CPU Slurm job, 4 CPUs, 8 GB, 10-minute cap; no GPU, new model fit,
attack labels or train4. Expected computation is under a few minutes, not a
promise of queue time. No continuous monitor or new chat is required.

## Relevant prior art and scope

- Tibshirani et al., NeurIPS2019, [Conformal Prediction Under Covariate Shift](https://arxiv.org/abs/1904.06019): weighted guarantees require assumptions beyond a q99 heuristic. This audit makes no conformal claim.
- Chen et al., [Calibration of Time-Series Forecasting](https://arxiv.org/abs/2310.14838): context/residual dependence and contextual adaptation already have precedent; generic conditioning is not claimed novel. Abstract verified, not a reproduction of SOLID.
- Kamulete, UAI2022, [Test for non-negligible adverse shifts](https://proceedings.mlr.press/v180/kamulete22a.html): detected distribution change and harmful change are different questions. This distance audit is not that paper's statistical test.
