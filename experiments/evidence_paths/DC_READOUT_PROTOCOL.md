# Frozen normal-only DC/AC readout screen — 2026-10-17

This is a separate output-readout hypothesis. It does not change or reopen the
four target-path cells, their training, or their failed-family stopping rule.
All existing observations are exploratory. No claim of independent replication
or new algorithmic novelty is made for DC/AC decomposition itself.

The shape source is exactly `reference-2021-v1`, seed2021: the ordinary
existing-context CATCH reference with its original RevIN and trained local
prediction. It is deliberately **not** hidden-fixed. Preserve the existing
representation and intervene only in the prediction's window mean; no identity
token, mask-generator, normalization or decoder repair. Inference requires one
CATCH forward per2048-point window, not the selected-target pilot's15 views.
Use exactly the frozen435-parameter `path-ridge-v1` as the contextual mean
predictor. No seed mixing, new regression fitting, mixture weight or variance head.

## Fixed predictors and five outputs

Let C be the reference prediction, R the LOO prediction, and m(.) the mean across
the2048 time points separately for each target. `C_AC = C - m(C)`, `R_DC = m(R)`.
The fixed constant u is the15-target mean over the original normal-fit rows
`train1[0:196608]` and `train2[0:196608]`, computed in float64 from the original
fit-standardized float32 arrays. It is only the constant control; no scaler refit.

1. `reference`: C.
2. `loo29`: R.
3. `catch-ac-loo-dc`: C_AC + R_DC (the only candidate).
4. `catch-ac-constant-dc`: C_AC + u (same shape, constant-level control).
5. `loo-dc-only`: R_DC broadcast over the window (same level, no predicted shape).

The frozen LOO diagonal coefficients must be exactly zero. Thus
`R_DC,j = b_j + sum(k != j) W_kj * m(x_k)`. This level estimate excludes the
selected channel's direct values, while context descendants may remain. Ordinary
CATCH AC still depends on the selected target's shape and scale. Consequently
the hybrid is **not** an arbitrary target-excluding imputer. Its DC intervention
addresses whole-window translation; partial anomalies can still affect its AC
prediction, and those responses require a separately frozen later evaluation.
This is window-based, noncausal inference; no deployment latency claim is made.

## Inputs, equations and outputs

Use only `results/relations/normal-data-2021`, the two specified frozen predictor
directories, and their source/provenance files. The exact five periods are:

| Period | Record | Half-open rows |
|---|---|---|
| validation1/2 | 1/2 | [198656,231424) |
| calibration1/2 | 1/2 | [233472,266240) |
| train3 | 3 | [0,124928) |

The reference residuals must be float32 `[window,2048,15]`; LOO residuals must be
float64 `[point,15]`. Preserve these values while doing readout arithmetic in
float64. If eC=x-C and eR=x-R, the new residuals are respectively
`center(eC)+m(eR)`, `center(eC)+m(x)-u`, and `x-m(x)+m(eR)`.
Explicit prediction formulas independently check these identities and verify the
LOO DC formula against the original29 observed channels. Recomputed original
reference/LOO scores and q99 thresholds must match saved originals **exactly**.
Algebraic rearrangements use fixed `rtol=1e-12, atol=1e-10`; record maximum
differences and fail without relaxing tolerances if a check fails.

Hash the normal arrays, original scaler/column manifest, saved residuals/scores,
reference checkpoint bytes, LOO coefficients and source/protocol files before
analysis. Before submission, record the SHA256 of `dc_readout.py` and this protocol
in `DC_READOUT_FREEZE.json` as basename-to-hash entries. The script verifies both
at startup and snapshots that freeze file. Copy small source/provenance/model
files into the output source tree.
No checkpoint deserialization or neural forward occurs. Preserve every readout's
residual and point-score array for every period, plus all15-channel and pooled
decompositions, equation checks, normal FPR/alarm episodes, fixed constants,
thresholds, input/output hashes, gate verdict and CPU/wall time. Failures preserve
their phase and traceback. Existing artifacts are never overwritten.

For residual e, report
`MSE = mean_windows(m(e)^2) + mean_windows,time((e-m(e))^2)`.
The candidate's DC error term equals LOO's, and its AC error term equals CATCH's;
verify both identities for every period and channel. All five readouts use the
same mean15 squared-residual score. Each gets its **own** pooled
calibration1/2q99 threshold, with strict score>threshold decisions. No threshold
or scoring choice is selected from attacks or the synthetic atlas.

## Fixed decision and stopping rule

All four conditions must pass:

- Reference AC MSE <=0.9*LOO AC MSE on validation1.
- The same inequality separately on validation2.
- The same inequality separately on normal train3.
- The candidate's normal train3 FPR <=2% using its own frozen calibration q99.

MSE is pooled equally over all time points and15 targets within the named period;
do not average the two validation periods to hide a failed condition. The10%
margin is a practical triage rule, not statistical significance. All five normal
periods and every channel remain reported regardless of the decision.

If any condition fails, stop this readout hypothesis and retain the result. If
all pass, the root agent may separately freeze one bounded evaluation on the
already-approved atlas, retaining all five outputs and measuring alarms outside
the injected interval. This script does not implement or launch that evaluation.
No attacks, atlas cases, new training, GPU work, extra seeds or train4 are read or
run by this normal-only screen.

Run with the existing CPU Python environment:
`python experiments/evidence_paths/dc_readout.py`.
Output: `results/evidence_paths/dc-readout-normal-v1`.
