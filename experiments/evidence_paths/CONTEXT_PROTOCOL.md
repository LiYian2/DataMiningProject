# Three additional HAIEnd observations: fixed normal-only utility test

2026-10-17. Prospective small follow-up to the full225 normal audit. This does not
reopen the stopped RMS-score direction, add a dataset, or select a context using
attack labels. No train4 or attack file is loaded. All five arms are reported.

## Fixed observation and target contract

Use the original15 targets and29 HAI inputs, with order taken from
`results/relations/normal-data-2021/columns.json`. Add exactly these three End
variables, together: DM-PWIT-03, DM-HT01-D, DM-TWIT-04. The manual identifies tank
pressure, heater start command, and return-tank temperature. They are candidates,
not certified independent measurements or proven useful anomaly information.
Pressure's previous fit standard deviation was only .001531bar on a0–10bar
range. Save physical scales; low predictability alone does not establish value.

For each target j predict its current value from the other14 target values,
the14 existing context values, and three extra inputs:31 inputs per target.
The target's current value is always excluded, including from duplicate inputs.
There are no target histories, nonlinear models or test-window normalization.
Indirect feedback information in the other29 columns is not claimed absent.

Five arms have the same nominal480 parameters (15×(31+1)), target rows and mean
MSE Ridge penalty.001; intercept is unpenalized:

- zero: extra columns zero;
- real: the three synchronized End columns;
- copy: for target j, extra columns are targets(j+1,j+2,j+3)mod15;
- noise: three independent standard-normal columns, fixed seed2021+10000×record;
- stale: the three real extra columns delayed2048rows inside each fit/validation/
  calibration/development segment separately.

All arms discard the first2048rows of EVERY segment. The stale operation is
exactly `roll(segment,+2048)[2048:]`, so the wrapped future rows are discarded.
No record or split boundary is crossed. Copy duplicates already visible inputs;
it does not retain an unmodified target as privileged truth. Effective ranks
differ across zero/copy/noise arms despite equal nominal width and parameters.

## Data, fit and evaluation

Reuse exact paired-normal timestamp intersection and checks from relations.
Train1/2 fit[0,196608); validation[198656,231424); calibration[233472,266240).
Train3 development[0,124928). Apply the shared2048prefix exclusion afterwards.
Thus every arm has389120fit examples,30720points per validation/calibration
segment and122880development points. All31-input predictions use the same rows.

Fit base and real-extra StandardScalers only on the retained fit1/fit2 target
rows, shared by all arms. The stale arm uses the real scaler to isolate alignment
from scaling. Noise is prescribed standard Gaussian; copy uses standardized base.
Preserve all input names, raw physical scales, source hashes, row indices, models,
normal residuals/scores, and source closure. Existing official outputs are untouched;
the new output directory must not exist.

For each arm and all five normal periods report every target's standardized MSE,
mean residual bias, residual variance, and original-unit MSE/bias. Score is fixed
mean squared residual across15targets. Set a separate threshold per arm to pooled
aligned calibration1/2 q99, strict `>`. Report normal FPR, score quantiles, alarm
run count and longest alarm run. No residual-RMS scaling or threshold search.

For descriptive sensitivity, jointly permute ONLY the three added input columns
within each retained period using one saved fixed row permutation, shared across
arms. Base inputs/targets/model/threshold stay fixed. For copy, permute its three
duplicate inputs while leaving the corresponding base columns fixed. Report
prediction change and all error/score/FPR changes; this contradictory-input/OOD
probe is not an additional trained arm or proof of causal/useful context.

Tiny checks assert target/copy exclusion and stale prefix semantics. Runtime
checks require exact target-exclusion prediction invariance and exact zero-arm
permutation invariance, finite fits/scores, equal sample counts, unique continuous
1Hz paired clocks, and disjoint records. Preserve failures with traceback.

## Interpretation and stopping

This run evaluates normal conditional prediction value and false-alarm stability,
not anomaly utility. No automatic candidate choice or attack evaluation occurs.
If real adds no consistent improvement over zero/copy/noise/stale across both
validation periods and train3, report the negative result and stop this fixed
combination. If improvement appears, first inspect per-target and physical-unit
effects and calibration stability before deciding on one preregistered anomaly
probe and a stronger full-HAI information comparison. Do not select individual
columns, penalty, lag or threshold using these results. Normal prediction gain,
large permutation sensitivity and low context R² do not imply detection gain.

Run inside the user's allocated container through its existing task-spooler
wrapper; this script itself does not manage queue slots or launch subprocesses.
Example: `uv run --no-sync python experiments/evidence_paths/context_utility.py`.
Use `--output` only for a fresh, explicitly recorded suffix. `--check-only` uses
tiny synthetic fixtures and never opens any dataset.
