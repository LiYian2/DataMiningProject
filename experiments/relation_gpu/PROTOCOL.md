# Local GPU confirmation of the signed-relation CPU screen

2026-11-09. The user has enabled the local GPU and authorized execution. Use the
RTX 4060 8GB through the existing Python3.12/torch2.7.1 environment. No SSH/HPC,
remote messages or automatic architecture search. Earlier freezes remain intact.

## Fixed scientific comparison

Confirm the CPU observation using three NEW paired data/training seeds
81111/82222/83333. Role offsets30M/31M/32M/33M separate fit/validation/calibration/
test from all earlier rounds. Unchanged A2 generator: stationary same-sign and
opposing signed relations, four channels,128 samples. Normal sizes remain
1024/256/2048/2048. Same samples/initial CPU weights/order within each seed.
Arms are released upstream, strictly channel-independent and privileged true
pair0/1. This is18 fits, not18 independent data replicates. The pair is identical
across bands; no frequency-varying binary graph necessity claim is possible.

All backbone dimensions, three losses/weights, both optimizers, batch64 and
mask-update ordering match the CPU screen. All variants consume the full CUDA
mask RNG count. Keep FP32, deterministic algorithms, disable TF32 and mixed
precision, set CUBLAS_WORKSPACE_CONFIG=:4096:8. This does not promise CPU/GPU RNG
equivalence; compare arms on the same backend and do not attribute cross-device
differences to a particular module. Fixture checks compare exact CPU adapter
outputs and fixed-mask CPU/CUDA outputs within stated numerical tolerance.

Normal validation rules stay unchanged: minimum40/maximum150 epochs,20 epochs
without >0.5% relative significant improvement; select absolute minimum normal
MSE. Operational plateau is not global convergence. Unequal stopping epochs are
not equal-update ablation. Budget180s/fit,2400s total training. Record capped or
unstarted fits; no automatic retries, budget enlargement or seed replacement.
A seed999 fixture profile precedes formal execution,20 warmup/50 timed updates.

Fit ALL models and calibration q95 thresholds before generating ANY test data.
Retain every original A2 anomaly/benign family, all time/frequency/joint scores,
with joint primary. Four A2 classical/privileged controls receive the identical
float32 observations converted back to float64. Full-window AP at50% prevalence,
recall and actual normal/benign FPR; no point adjustment. Report each paired seed,
mean and sample SD, not a significance claim from3 repeats. Preserve prediction-
following diagnostics, all failures and all per-fit histories.

## Prespecified interpretation and next-stage boundary

Report, per seed, same-sign and opposing oracle AP, oracle-minus-independent AP
in each condition, and the difference of those paired contrasts. Descriptive
repeatability flag: every same-sign oracle AP>=0.90, opposing oracle AP within
[0.40,0.60], and every same-sign oracle-minus-independent AP>=0.30. A failed flag
does not trigger tuning or selective deletion. Report normal/benign joint FPR>8%
and non-plateau fits separately; do not hide them with favorable averaged AP.

The optional next authorized stage is a SMALL partner-task neural diagnostic:
true per-band graph, true shared union and all-open, with a separate frozen
protocol before any formal draws. Do not start a full learned-mask/nuisance grid
or claim a new detector from this confirmation. First inspect repeatability and
training adequacy, preserve the shared-union counterexample, and report any
remaining confounding of representation and optimization.

## Provenance and replay

Commit this source/config/protocol before fixture or formal GPU execution. Verify
old dependencies plus new source hashes on entry/exit. Save weights/raw arrays
under ignored results/relation_gpu; archive original small JSON/CSV receipts and
logs. Replay saved GPU inference and normal calibration, recompute AP/counts with
independent arithmetic; do not rerun unchanged neural training for validation.
