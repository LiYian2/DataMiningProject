# Strong simple baseline for the CATCH information-path pilot

2026-10-17. One fixed mean-loss Ridge control; no hyperparameter search. This
control uses the original relations/CATCH fit range and scaler exactly, unlike
the independent three-context utility screen which refits scales and excludes
a2048-row prefix. Do not merge those two baselines as if their contracts matched.

## Data and estimator

Open only normal-data-2021 train1/2/3_real.npy. Preserve the original float32
values, target order, and first29 original HAI columns. The stored50-token input
has unused End columns; the existing-context contract sets those final21tokens
to zero. No raw dataset, attack file or train4 is loaded; do not refit a scaler.

Fit every point in train1[0,196608) and train2[0,196608),393216points total. For
each of the15fixed targets j predict its current value from the other28current
HAI columns. Its own current value is excluded. Use mean squared error plus
.001 times squared weights, unpenalized intercept. Fit in float64 from the
unchanged float32 inputs. There are435 free coefficients/intercepts total;
the29×15 saved coefficient matrix has exactly zero on its15self entries.

This shares the CATCH fit region, input scaler, target set and evaluation
timestamps. It does not share parameter count, optimization/compute budget or
weighting induced by CATCH's overlapping training windows. It is a strong simple
baseline, not a pure architecture ablation. Current other targets and controller
outputs may carry indirect target information; no independent causal source
claim is made.

## Normal scores and calibration

Use relations' five complete2048-block periods: validation1/2[198656,231424),
calibration1/2[233472,266240), train3[0,124928). Save15residuals per point, scores
and every target's MSE, mean residual bias and variance. The score is the mean
of15squared residuals in the original fit-standardized units. Threshold is pooled
calibration1/2 q99, strict greater-than, fixed before all controlled probes.

No validation or development label is used; normal development is already an
observed exploratory period and is not renamed an untouched test.

## Exactly the existing680 controlled cases

Reuse observability/hai-cpu-v1 case_specs.json and directions.npz, including all
five temporal shapes, all15coordinate targets, both signs, four backgrounds and
the two coordinated directions. Inputs retain the original50-token existing
background,2048width and132history. Change only the15target columns exactly with
observability.common.changed_window; existing controller inputs stay fixed.

Use observability.common.case_metrics without changing its event/internal
coverage or localization definitions. Apply the same normal threshold to every
case. Save all680case rows, including negative outcomes and coordinated cases
without a unique target. Event hits cannot replace sustained internal coverage.
Save event-plus-post-tail score curves and all15mean event-channel energies;
case_curves.npz uses zero padding outside its explicit valid_lengths.

Report actual residual-response energy/input-displacement energy over the event
and after its first132points. Decompose the event response into channels with
nonzero applied displacement and the remaining, unperturbed-channel spillover.
For coordinate probes also report the selected target contribution and the
maximum difference between that residual response and its applied displacement.
Because j never predicts itself, its own prediction is invariant under a change
to j alone; other predictions may still respond and produce spillover or misrank
the target. A large total response is not automatically correct localization.

## Necessary checks and evidence

Require completed original normal/atlas packages, exact target order, finite
float32 input slices, full period alignment, equal393216fit count, exact zero
self coefficients and exact own-prediction invariance under a fixed input change.
Assert680case IDs and reuse all specifications. Save model.npz, all small tables,
normal residual/score arrays, source closure and SHA256 of input arrays, original
scaler/manifest and atlas. New output results/evidence_paths/path-ridge-v1 must
not exist; preserve traceback/partial evidence on failure.

This run fits and evaluates only this specified baseline. It does not choose
a CATCH arm, change anomaly shapes or proceed to attack/train4 evaluation.
