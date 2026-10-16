# Frozen CATCH conditional-mean feasibility experiment

This protocol is fixed after the normal-only linear pilot, before CATCH scores for
this experiment. It is an exploratory mechanism experiment, not a new trained
frequency/context architecture, completed proposal ablation or real-attack result.
No attack CSV or labels are read. No hyperparameters, threshold quantiles or score
weights are chosen from the perturbation outcomes.

Reuse the saved stable-mask, RevIN CATCH checkpoint from HAI expanded-2021, trained
on the original86 channels. All variants share exactly that checkpoint,86-input
backbone and15 boiler scoring targets from pilot_config.json. Additional End signals
enter ONLY the conditional mean predictor, not the CATCH transformer. Reuse the
already frozen pointwise Ridge predictors from conditional-pilot-2021 without refit;
the average of their pointwise predictions is the linear prediction of window mean.
Their target standardization must match the corresponding CATCH scaler columns.

For one complete2048-point window, let e=x-CATCH(x), a=e-mean_time(e), and mu=mean(x).
Compare, on the same15 targets:
- original reconstruction residual e;
- centered residual a (dynamic-only control);
- a+mu (global-mean-zero anchor);
- a+mu-mean(g_SCADA(context));
- a+mu-mean(g_internal(context,End));
- a+mu-mean(g_noise(context,noise));
- a+mu-mean(g_duplicate(context,target_copies)).
Each score is the mean squared residual over the same15 targets. The centered
residual has zero temporal mean, so total window residual energy separates into
dynamic and mean-consistency terms without a fitted fusion weight. Predictions
from the duplicate inputs are recomputed after perturbing their source targets.
This mean replacement is distinct from the previously failed scalar-score fusion.

Thresholds: strict greater-than the normal score99th percentile of train1
[239616:266240),13 complete windows; this interval remains outside model fitting
and checkpoint selection. Normal transfer: train2's complete2048-point prefix,
290816points, with783 trailing points excluded by divisibility only. Also report
the seven CPU pilot models on this identical prefix with their already frozen
thresholds, without refitting or combining them.

Use seed2021. CATCH stochastic mask draws are deterministic per record/window,
reset to2021+100000+calibration_window_id and2021+200000+train2_window_id respectively.
Clean and changed copies of one window receive the same random stream. This is a
new paired-inference protocol, not exact replay of the previous86-target scores.
Record initialization, parameters, source/checkpoint/protocol hashes and cost.

Use the same16 evenly spaced windows and all15 targets, +/-3 fitSD, central128 or
full2048-point shifts as the CPU pilot. Context remains fixed except regenerated
target copies. Recompute CATCH for partial shifts. For full-window shifts, exploit
the analytically established RevIN invariance after checking actual paired model
calls on the first and last targets, both signs, in the first selected window.
Save the maximum disagreement and stop if it exceeds5e-4 in standardized residuals.
Report point coverage, NEW alarm coverage relative to the clean window, event hit,
Hit@1/3 and joint detection/retrieval including missed cases. These correlated
synthetic cases do not constitute independent real attacks or confidence samples.

Context stress: cyclically substitute each selected window's additional End context
with the next selected window's End context while keeping targets and existing
context unchanged. Recompute only the internal conditional mean predictor. Report
alarms assigned to the unchanged targets; do not claim the residual identifies
which side of the inconsistent relationship is at fault.

Stop after this single saved-checkpoint GPU experiment. A benefit is only a reason
to consider a properly trained target-preserving extension with matched masks and
context controls. If normal false alarms or synthetic sensitivity remain poor,
retain the result and investigate the specific failure before further GPU training.
