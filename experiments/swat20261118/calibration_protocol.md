# SWaT independent normal calibration: six new fits

This is the separately retrained adaptation specified in redesign §4.2, after the completed MAIN package. It is not a replacement for the released-profile Table 2, nor a reuse of its six checkpoints. All detailed choices below precede these six fits. Earlier SWaT test results are already observed; no claim of a newly unseen benchmark is made.

## Fixed identities and data

`calibration-{score,label}-{2021,3021,4021}` are the six identities. The course-provided converted SWAT.csv has 944,919 rows and 51 channels in the exact cached order, including spaces in names. Raw CSV SHA is `a8bad2c5f770dbd04e7ad44f58f565caf1c4fe1a68ab62d2d8625adb4d4cdceb`; cache SHA values are fixed in `calibration_common.py`. No CATCH source or older package is modified.

The first 495,000 rows are normal. This module explicitly adopts a common 2,047-row embargo, supplementing §4.2's 60/20/20 specification. Bounds are zero-based, end-exclusive:

| Role | Bounds | Points |
|---|---|---:|
| fit | [0, 297000) | 297000 |
| discarded gap | [297000, 299047) | 2047 |
| normal validation | [299047, 396000) | 96953 |
| discarded gap | [396000, 398047) | 2047 |
| independent normal calibration | [398047, 495000) | 96953 |
| test | [495000, 944919) | 449919 |

Split first, then construct windows; no window crosses a role or gap. StandardScaler fits only the fit rows. Its actual mean/variance/scale and sample count are saved. Calibration values are not read by training or checkpoint selection. Full-file byte hashing, cache headers and historical metadata are not new attack performance inspection. The original date column is an integer index, not an original timestamp. Test labels contain 54,621 positive points and 35 positive label-runs; these runs are not verified attack IDs. No hourly rates or report-clock claims are made.

## Released model and training behavior

Both complete published configurations are parsed from their own scripts and expanded defaults; no capacity, batch, epoch, optimizer or loss selection is performed here. Key distinctions:

| Profile | L | batch | maximum epochs | heads | d_ff | training auxi_lambda | score_lambda |
|---|---:|---:|---:|---:|---:|---:|---:|
| score | 2048 | 32 | 3 | 2 | 256 | 0 | 0 |
| label | 192 | 64 | 5 | 16 | 128 | .005 | .05 |

The unchanged official `detect_fit` executes. A scoped runtime adapter replaces only its `train_val_split(frame, .8, None)` result with the explicit fit/validation frames and records checkpoints/history. Released shuffled stride-1 training/validation windows, incomplete final batches, losses, RevIN, finite-mask attention and mask optimizer step before the current backward remain unchanged. The released validation criterion is all-channel TIME MSE. Its EarlyStopping uses patience 3 and saves again on an exactly equal minimum: retain the last such tie. Save best, terminal, scaler, post-training CPU/CUDA RNG, each validation loss and actual epoch/update counts. Terminal is an audit artifact, not an additional evaluation candidate. A targeted CPU normal-only fixture checks this adapter against the unchanged training loop under identical data/seed and compares tensor states and RNG. The local fixture bypasses unrelated forecast/metric package initializers only when unused optional forecaster/statsmodels dependencies are absent locally; actual CATCH, data-loader and timefeatures source execute unchanged. Formal jobs use the complete existing pinned uv environment.

Every formal fit starts in `released` mode. Any failed attempt is preserved. Only an actual `FloatingPointError` in released forward/validation/selected-state finiteness permits a separately named `stable` attempt using the previously audited algebraic `[a,-a]` mask repair. There is no automatic retry, hyperparameter rescue, OOM batch reduction or data shortening. All successful and failed attempt identities remain visible.

## Normal calibration and test gate

Freeze all six completed native fits, selected checkpoint/scaler/RNG bytes and completed outer jobs before normal calibration. For both trained profiles, use the unchanged official `detect_score` formula exactly once per complete nonoverlapping `thre` window. This preserves TIME + that profile's score_lambda × native FREQ, all-channel means, native frequency residual/count semantics and stochastic mask sampling. Do not call `detect_label`: its preliminary overlapping passes and train+test pooled threshold are excluded by this adaptation. There is one draw, no project MC averaging and no post hoc score choice.

Restore each fit's post-training RNG before calibration, save before/after states, and freeze the after state as the start of test inference. Model construction occurs before restoration. Both q99 (primary) and q97 (3% nominal, explicitly secondary) come from the same saved normal score vector, converted to float64 for NumPy `method="linear"`; comparisons explicitly promote scores to float64 and use strict `>` (avoiding NumPy2 scalar downcasting at adjacent float32 values). These quantiles are operating points, not guarantees about future normal FPR. All twelve thresholds and all six calibration products/outer jobs must be frozen before any new test feature or label values are read. A calibration retry or auxiliary pass must not silently advance the official test RNG stream.

| Split/profile | Scored points | Unscored tail |
|---|---:|---:|
| calibration / score | 96256 | 697 |
| calibration / label | 96768 | 185 |
| test / score | 448512 | 1407 |
| test / label | 449856 | 63 |

No zero padding, overlap aggregation, partial window or tail inference is added. Primary point metrics use each profile's entire valid native support. A separate common-prefix table uses the first 448,512 test points. The common-prefix table does not replace the native-support results. Preserve all 35 label-runs from the full test label vector, including any partially/unscored run; record coverage and offline threshold hits, without calling them online timely reports. A tail-positive fixture checks that unscored runs remain misses with coverage zero.

Save raw scores, predictions at both quantiles, RNG states and source/data/checkpoint/threshold joins. Report unadjusted point AP, ROC AUC, precision/recall/F1, native affiliation F1, normal-calibration exceedance and normal-labeled test FPR. Undefined affiliation is explicit null. Do not point-adjust predictions. Three-seed means/sample SD are descriptive. They do not imply three independent plants or statistical significance. Relative to the earlier released Table 2, fit amount, scaler, validation support, threshold and tail convention all change; observed differences cannot be attributed solely to removal of threshold leakage. q99 versus q97 within the same new model is an operating-point comparison.

## Execution and evidence

All formal stages accept `--package-dir` and `--job-name`; `--threads` is fixed/default 2. They must be direct children of `experiments.redesign20261118.job`, which binds exactly one GPU for fit/calibrate/evaluate or the CPU queue for metadata. This module never changes queue capacity or submits tasks. The root scheduler controls the six fit submissions and concurrency. Existing partial, failed or completed output paths are never overwritten.

```sh
PY=.venv/bin/python
MOD=experiments.swat20261118.calibration_run
P=results/swat20261118/calibration-v1
$PY -B -m $MOD freeze --package-dir "$P" --job-name swat-calibration-freeze-v1 \
  --main-receipt results/redesign20261118/main-package-receipt.json
$PY -B -m $MOD fit --package-dir "$P" --id calibration-score-2021 \
  --job-name swat-calibration-score-2021-fit-v1
# Repeat only the six fixed identities. After all native+outer completions:
$PY -B -m $MOD freeze-models --package-dir "$P" --job-name swat-calibration-freeze-models-v1
$PY -B -m $MOD calibrate --package-dir "$P" --id calibration-score-2021 \
  --job-name swat-calibration-score-2021-calibrate-v1
# After all six normal calibration jobs:
$PY -B -m $MOD freeze-tests --package-dir "$P" --job-name swat-calibration-freeze-tests-v1
$PY -B -m $MOD evaluate --package-dir "$P" --id calibration-score-2021 \
  --job-name swat-calibration-score-2021-evaluate-v1
```

The displayed commands are child commands; invoking them outside their job wrapper is rejected. The default cache is the existing `.cache/swat`. `freeze` requires committed declared dependencies, the authenticated final MAIN receipt and exact raw/cache hashes. Byte-based source guards tolerate unrelated later commits. Progress remains the official stdout line every 100 updates, each epoch's validation, and durable native/outer receipts. No additional GPU smoke is requested. Local CPU analytic/normal fixtures are excluded from formal identities and may not satisfy any formal gate.

A later independent CPU consumer will verify every saved threshold and metric from original scores, the 35-run population, six identities and native/outer receipt joins, then produce raw and three-seed tables/figures plus a final six-fit receipt. This consumer does not change the frozen scientific producers. Large arrays/checkpoints stay remote; original small tables, figures, logs, receipts and SHA inventory are archived under `evidence/calibration-v1/`. Human clean-checkout replay remains a separate team action.
