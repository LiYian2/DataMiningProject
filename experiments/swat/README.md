# SWaT: CATCH reproduction and two classical baselines

Goal: reproduce the released SWaT CATCH settings and establish a transparent
comparison with PCA reconstruction and Isolation Forest for AIAA3111.
Results are observations, including failed reproductions; do not tune on test labels.

## Fixed experiment

`protocol.json` is the specification, frozen before seeing the results.

- Input: `dataset/anomaly_detect/data/SWAT.csv`. The preparation step verifies
  all 52 long-table blocks have the same 944,919 ordered indices, then uses
  the upstream conversion without resampling, dropping startup data or removing channels.
  SHA-256, column names, constant channels and class counts are saved in the manifest.
- Official normal segment: indices `[0,495000)`. As in CATCH, model fitting and
  scaler fitting use `[0,396000)` and checkpoint selection uses `[396000,495000)`.
  PCA/IF use exactly the same fitting segment and StandardScaler convention.
- Calibration: `[396000,494304)`, 98,304 normal observations. Threshold is the
  empirical 99th percentile (`numpy.quantile` default), with strict `score > threshold`.
  Ties may make the achieved validation FPR lower than 1%. This validation period
  also selects CATCH's checkpoint; it is not a separate calibration dataset.
- Common test support: the first 448,512 observations of `[495000,944919)`.
  This is the largest prefix covered by BOTH released non-overlapping CATCH
  window sizes (192 and 2,048). Every model uses the identical support for the
  main comparison; the final 1,407 observations are excluded and reported.
- No added features, parameter sweeps, score reversal, test threshold selection,
  point adjustment or label-dependent alarm merging. Offline reconstruction;
  scores within a window may depend on later observations. No online detection
  latency is claimed.

## Two CATCH profiles, kept separate

Hyperparameters are parsed directly from the checked-out official `CATCH.sh`
for `detect_score/SWAT_script` and `detect_label/SWAT_script`. Missing values
use upstream defaults; the fully resolved config is saved per run.

1. `catch-score`: released score profile, window 2,048, batch 32, default 3 epochs.
   `auxi_lambda=0` and `score_lambda=0` disable the frequency reconstruction loss
   term and frequency score term, NOT the frequency-domain backbone.
2. `catch-label`: released label profile, window 192, batch 64, 5 epochs, 16 heads,
   anomaly ratio 3%. The upstream threshold pools scores from overlapping train
   and test windows. This uses test score distribution, although not test labels.
   Keep its published-protocol metrics out of the frozen-validation-threshold table.

`detect_fit`, `detect_score` and `detect_label` are called directly; their training,
windowing and score formulas are unchanged. The thin runner replaces EarlyStopping
only to save the same selected state and validation history to disk. Existing
NumPy-2/Slurm compatibility patches are archived. The official benchmark's
zero-padding of uncovered test tails is retained ONLY for published-protocol metrics.
Main metrics use actual scored observations, never zero-padding.

The test prediction call precedes the extra validation scoring call, preserving
upstream seed-2021 RNG order. Masks are stochastic even at inference in the original
code. CPU/CUDA RNG states before test inference are saved with the checkpoint and scaler.
Modern Python/PyTorch versions differ from the paper; reproduction is not expected
to be bitwise identical across hardware/software stacks.

Reference: [CATCH arXiv v5](https://arxiv.org/html/2410.12261v5), Table 2:
SWaT CATCH ROC-AUC **0.345**, affiliation F1 **0.755**. These are reference values,
not results of this experiment. Table 9 reports unadjusted CATCH F1 **0.087**.

## Baseline definitions

- **PCA reconstruction**: standardize on fit segment, full-SVD PCA retaining 95%
  training variance, score = mean squared standardized reconstruction residual.
  The retained component count is recorded. Full SVD is deterministic; fit once,
  do not fabricate a three-seed standard deviation.
- **Isolation Forest**: sklearn implementation, 100 trees, 256 samples/tree,
  all features, no bootstrap. Score = `-score_samples`, so larger means more anomalous.
  The estimator's built-in contamination threshold is not used. Seeds 2021–2023.

These are the project's explicitly defined baselines. The paper's TODS PCA detector
and Merlion IF wrappers have different scoring/preprocessing, so their paper-table
numbers must not be presented as exact targets for these sklearn implementations.

## Metrics and evidence

Primary: average precision (AP), also called PR-AUC in the proposal/upstream;
this is sklearn average precision, not trapezoidal PR integration. Also report ROC-AUC,
unadjusted precision/recall/F1, normal-point FPR, event recall and false-alarm episodes
per normal hour at the frozen threshold. An event is a contiguous positive label run;
one flagged point is a hit. A false alarm is a maximal contiguous predicted-positive
episode with no overlap with any labeled event. No gap merging is applied. This
event metric is permissive and must be interpreted together with pointwise metrics.

The CSV has sequential indices, not original timestamps or attack IDs. Hourly rates
assume 1 Hz; label-run counts are not claimed to equal the original attack count.
`events.csv` records detection coverage per run, including missed runs. Do not infer
physical root causes from these labels alone.

Each run saves config, code snapshot, upstream commit/diff, data hash, versions,
checkpoint/model, scores, metrics, timings, host RSS and CATCH peak GPU allocation.
Inference timing for `catch-label` includes its expensive upstream threshold pass;
calibration time is reported separately. CATCH uses seeds 2021–2023, reported individually
and as mean/sample standard deviation. Failures remain in their original directories.

## Commands (remote `~/dm`)

```bash
# Minimal evaluation checks; no additional test framework.
.venv/bin/python experiments/swat/check_metrics.py

# Data audit/cache on a CPU compute node; note the returned job ID.
sbatch --partition=debug --gres=none --time=00:10:00 experiments/swat/run.sbatch prepare

# After preparation succeeds, run the classical models on CPU.
sbatch experiments/swat/baselines.sbatch

# Full-data CATCH, separate fits for the two released profiles.
for profile in score label; do
  for seed in 2021 2022 2023; do
    sbatch experiments/swat/run.sbatch run --model "catch-$profile" --seed "$seed"
  done
done

# After runs complete, write per_seed.csv and summary.csv.
.venv/bin/python experiments/swat/run.py summarize
```

Use Slurm `--dependency=afterok:JOBID` when scheduling before preparation finishes.
For a necessary compatibility/time pilot add `--pilot` and use the debug partition
with a 30-minute limit. Pilots use only 12,000 normal observations, one epoch and
an 8,192-point test slice around the first labeled event; they are NEVER full results.

Run directories are `results/swat/{pilot,full}/{model}-{seed}` and cannot be overwritten.
For a deliberate fresh rerun, first move the previous directory to a clearly named
archive and retain the logs. Source files belong in Git; data/cache/checkpoints do not.
