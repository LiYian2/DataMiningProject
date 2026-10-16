# SWaT mechanism study and HAI pilot — 2026-10-13

This is an experiment record, not a completed-method claim or a course submission.

## Research question

When does window-local normalization hide sustained level anomalies from CATCH,
and can retaining global operating-state information improve detection without
losing sensitivity to short transients or causing excessive false alarms?

SWaT is now exploratory: its test results generated this hypothesis. HAI test1 is
also a development pilot. HAI test2 is reserved for a later frozen-method check;
do not call the pilot an untouched confirmatory experiment.

## Evidence already available

- Original SWaT reproduction completed for both official CATCH profiles and three
  seeds. PCA and Isolation Forest use explicitly specified sklearn implementations.
- A single 35,900-point labeled run contains 65.7% of positive points. These are
  contiguous label intervals, not verified original attack IDs.
- Normal-validation synthetic probe: FIT101 shifted by +1/+3 train standard
  deviations over an entire 2048-point window leaves the score unchanged up to
  about 2.7e-7. A shift over only half the window changes the score. Four normal
  validation windows, seed 2021, paired Gumbel randomness; this is not an attack
  performance benchmark and does not establish the cause of the real long run.
- Upstream CATCH calls RevIN unconditionally. `revin=0` is not a working ablation.
- Checkpoint replay on A40 differs slightly from original A800 scores. The strict
  replay check failed and no reconstruction case plots were accepted from that
  attempt. A800 replay subsequently passed (max absolute difference 9.54e-7).
  Original benchmark results remain unchanged.

## Updated observations and next sequence

- A800 replay completed. In the longest labeled run, the first/last 2048 samples
  have 14.77% alarm coverage; the remaining interior has 4.29%. This is descriptive
  evidence, not a causal attribution to normalization.
- Direct no-RevIN training produced NaN losses by epoch 2, logged at iteration
  600. Job 12998205_0 was stopped and marked invalid. Do not report its scores.
  Localize the first non-finite operation before rerunning; any numerical-stability
  change needs a matched baseline check. Window controls and HAI remain scheduled.

Next: (1) numerical diagnosis and case evidence; (2) complete bounded SWaT/HAI
controls; (3) test one minimal global-state/local-dynamics extension, including a
simple score-fusion comparator; (4) expand selected valid experiments to three
seeds and more normal training runs, then freeze before HAI test2; (5) consider
HAIEnd context and channel attribution only if the central mechanism holds.

## Frozen follow-ups

1. **Checkpoint diagnostic:** original score-profile seed 2021, strict replay,
   longest event plus three events selected by duration quartiles, channel plots
   ranked by standardized mean displacement. Compare boundary/interior coverage.
2. **SWaT controls:** score-profile seed 2021, full original normal training data,
   original epochs/optimizer/scaler/threshold rule. Three separate interventions:
   replace RevIN with identity; change only window to 1024; change only window to
   4096. Baseline 2048 uses the existing completed run. Identity disables norm,
   denorm and auxiliary `transform`; global train-fitted StandardScaler remains.
3. **Common evaluation:** 446464 test points for all four controls (divisible by
   all window sizes, contains all 54621 positive points), unchanged normal-only
   calibration. Primary reproduction table keeps its original 448512-point prefix.
4. **HAI pilot:** pinned official HAI 23.05 revision; train1 first 40960 points,
   fit first 32768, calibrate last 8192. All 86 process features, no timestamps or
   labels as features. Evaluate largest 2048-divisible prefix of complete test1;
   report excluded tail labels. Same data for PCA, IF and CATCH. CATCH uses official
   SWaT score settings, 3 epochs, seed 2021. No file-boundary-crossing windows.

Window changes also alter frequency-bin resolution, patch count, reconstruction
head capacity and slightly the number of training updates. Record parameter count
and runtime; this is configuration sensitivity, not a capacity-matched causal
estimate. Do not interpret published score-vs-label differences as window effects.

## Decision after results

Inspect AP, plain F1, test-normal point FPR, event coverage and duration-stratified
behavior together. No point adjustment. Event hit alone can hide poor coverage;
false alarm episode count alone can hide a long continuous false alarm.

If removing RevIN improves sustained-event coverage at tolerable normal FPR while
hurting short-event detection, prioritize a two-component score or representation
that preserves global level and local dynamics. Choose its combination/calibration
using normal validation only, then freeze before test2. A null or negative result
is retained and would redirect the extension toward contextual relationships.

Do not run a broad hyperparameter search on SWaT or HAI test1. Expand promising
controls to three seeds only after this bounded diagnostic round. HAIEnd alignment
and localization are subsequent steps, not claimed completed by the HAI pilot.

## Running and artifacts

Run from remote `~/dm`, using `.venv/bin/python`; train only through Slurm.

- `experiments/swat/mechanism.sbatch --output mechanism-a800` (submit on A800)
- `experiments/swat/controls.sbatch` (array, one GPU at a time)
- `experiments/swat/controls_summary.sbatch` (afterany dependency; reports failures)
- `experiments/hai/download.py` (pinned Git LFS SHA256 validation)
- `experiments/hai/pilot.sbatch --audit-only` (CPU audit)
- `experiments/hai/pilot.sbatch` (GPU pilot, after successful audit)

Artifacts stay under ignored `results/` and `dataset/`. Existing runs are never
silently overwritten. Failed replay attempt is preserved for reproducibility.
