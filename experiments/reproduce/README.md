# Clean normal-data reproduction

This recipe starts from six raw HAI 23.05 / HAIEnd 23.05 normal CSVs and freshly
fits CATCH seed 2021, PCA reconstruction, and Isolation Forest. It reproduces the
**ordinary existing-context research reference**, whose CATCH backbone is the
official implementation with the documented frequency-mask control, strict
blocked-edge attention, a loss on the fixed 15 targets, and 50 input slots
(15 targets + 14 existing context + 21 zeros). It is not a claim to reproduce an
unmodified official benchmark or a new model. The 21 old HAIEnd channels are read
only to rebuild/authenticate the historical 50-column scaler/cache; they are
zeroed before every CATCH forward pass. PCA and IF use the first 15 targets.

`prepare.py` and `normal.py` never read previous result folders, trained models,
labels, train4, or test/attack CSVs. `compare.py` is a separate, optional operation
that reads historical outputs only after the new run finishes. No thresholds or
hyperparameters are changed by comparison. Normal-array reproduction alone is
not evidence of anomaly-detection accuracy. Synthetic and attack evaluation are
outside this first clean-run lane; none are implicitly marked as reproduced.

## Required files and environment

- The source root contains `CATCH/`, `experiments/context/trained_mask_model.py`,
  this `experiments/reproduce/` folder, `pyproject.toml`, and the actual `uv.lock`.
  Keep the full CATCH import tree. Its upstream revision is
  `3647c69be5eb56649b072596cf89098e689e20c3`; preserve the existing runtime branch
  and compatibility patches. `runtime_source.json` checks the exact 11 CATCH
  package files and mask helper used by the reference. No patch is applied here.
- The six raw paths and SHA256s are in `contract.json`; their data source is the
  HAI repository revision `2a814cebc9a66b06c9e5cd545e2d72e65d383737`. They are
  `dataset/hai-23.05/hai-train{1,2,3}.csv` and
  `dataset/haiend-23.05/end-train{1,2,3}.csv`. No licensed SWaT archive is needed.
- Use the project's locked environment (`uv sync --frozen`) and an allocated
  GPU compute node/container. The comparison anchor used Python 3.13.16,
  PyTorch 2.13.0+cu126 and NVIDIA A40. NumPy, pandas and scikit-learn versions
  also matter for exact equality. The run records versions and copies/hashes
  `pyproject.toml` and `uv.lock` when present. Existing outputs remain untouched.

`contract.json` is a versioned protocol asset, not a fabricated historical
manifest. It explicitly freezes column order, raw hashes, intersection counts,
periods, updates, parameter count, and the initializer digest.
`backbone_config.json` is the full literal final configuration: no loader or
default is inherited from an old experiment. These assets were transcribed from
the completed normal-data and reference2021 audit records. Their origin does not
make those result directories execution dependencies. This folder's snapshots
and source hashes are recorded separately from the original scripts.

## Run in the authorized GPU container

From the project root, with a fresh output name:

```bash
bash experiments/reproduce/run.sh results/reproduce/hai-normal-2021-v1
```

The single argument is required and must name a new directory. Relative paths
are relative to the project root. The launcher only runs these two stages; it
does not perform historical comparison or read previous results:

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python -u experiments/reproduce/prepare.py \
  --out results/reproduce/hai-normal-2021-v1/data
.venv/bin/python -u experiments/reproduce/normal.py \
  --data results/reproduce/hai-normal-2021-v1/data \
  --out results/reproduce/hai-normal-2021-v1/run
```

Both commands accept `--root /path/to/project` if source/data are elsewhere.
The caller owns scheduling; these scripts never SSH or submit jobs. Use one such
training task at a time unless measured capacity supports more. The reference
took about 340 seconds to fit on A40, with roughly 7.74 GB peak allocated GPU
memory. This is an estimate, not a runtime promise; `catch/profile.json` reports
the first 20 updates' observed step cost. A checkpoint is about 1.55 GB. Preserve
several GB of free disk for fresh outputs and a potential failure snapshot.

The commands refuse existing output directories. If preparation fails an input,
alignment or cache-hash check, stop and inspect `status.json`; do not suppress the
check. Training checks the initializer before the first update, checks finite
forwards/loss/gradients, saves a failure state on error, and does not retry a
failing run automatically.

## Frozen numerical contract

Raw CSV timestamps must be unique, monotonic 1 Hz. Preparation independently
intersects HAI and HAIEnd timestamps, checks each exact start/end/count, and fits
`StandardScaler` on train1 and train2 rows `[0,196608)` only, totaling 393216.
The output cache is float32. The rebuilt `.npy` files must match the independently
versioned historical SHA256s before any training. The scaler is both pickled and
saved as explicit mean/scale/variance/count arrays.

For each of train1 and train2, validation is `[198656,231424)` and calibration is
`[233472,266240)`. Train3 evaluates `[0,124928)`. Every normal scoring period is a
whole number of 2048-point windows. The two 2048-row gaps remain unused. Neither
the scaler nor any model is fitted on validation, calibration or train3.

CATCH uses 2048-point training windows with stride128, batch32, 12 epochs and
1152 Adam updates (backbone lr1e-4, mask lr1e-5). The objective is target15 MSE
plus 0.005 times the original contrastive loss; no learning-rate schedule or
early stop is introduced. The selected checkpoint minimizes the mean validation
MSE over train1/2. Initialization, epoch permutation and per-step/inference RNGs
match the reference; masks remain sampled at inference with fixed window seeds.
An infinite gradient-norm limit checks finiteness without clipping gradients.

PCA fits float32 target15 data with `n_components=.95, svd_solver='full'` (the
anchor retained 8 components); IF uses 100 trees, 256 sampled fit rows per tree,
seed2021 and four jobs. There is no baseline search. Residuals are observation
minus reconstruction. Time score is mean squared residual over target15;
frequency score is the mean absolute FFT residual in 256-point patches, assigned
back using their geometric covering count at stride32; joint is time + .05
frequency. IF score is negative `score_samples`. Each scoring rule freezes its
own q99 on the union of calibration1/2, and alarms use strict `score > threshold`.

The five normal periods, full score/residual arrays, all 15 channel MSEs,
thresholds, training orders, history and selected checkpoint are saved. No
point adjustment or anomaly labels participate in fitting or scoring.

## Optional exact verification against existing anchors

```bash
.venv/bin/python -u experiments/reproduce/compare.py \
  --data results/reproduce/hai-normal-2021-v1/data \
  --run results/reproduce/hai-normal-2021-v1/run \
  --anchor-data results/relations/normal-data-2021 \
  --anchor-catch results/evidence_paths/reference-2021-v1 \
  --anchor-baselines results/relations/baselines-2021 \
  --out results/reproduce/hai-normal-2021-v1/comparison
```

This reads saved arrays and model states on CPU; it does no fitting or forward
passes. It compares prepared arrays, scaler state, all five normal residuals and
scores, thresholds, metric tables, window/epoch orders, optimization history,
all selected CATCH tensors, PCA components and the 100 IF tree states. Runtime
durations are excluded. Checkpoint tensor contents are compared directly;
pickle/ZIP archive bytes are not treated as model equality. Differences are
retained with exact-equality flags and numeric maximum differences where defined,
without selecting a tolerance afterward. A completed comparison means the audit
ran; `comparison.json:all_exact` determines whether it reproduced exactly.

## Verified history and current local readiness (2026-11-10)

The later [clean-run receipt](../completion/CLEAN_RUN_VERIFICATION.json)
supersedes the initial source-only status: a fresh normal-data run completed
1,152 updates and all 314 unique comparison checks were exact. The subsequent
[raw-attack receipt](../completion/RAW_ATTACK_VERIFICATION.json) records the
representative CATCH attack replay, with 16 exact comparison checks and four
byte-exact CSVs. Both used the existing shared environment. They do not establish
fresh-environment installation, independent member reproduction, new holdout
performance, or reruns of every exploratory model.

On the current local workspace, the six normal raw CSVs, four attack/label CSVs,
project `.venv`, and `results/reproduce/` are absent. Some historical comparison
anchors are also incomplete locally. Source and small receipts are available;
restore the documented data/environment and, for full exact comparison, the
required anchors before attempting this workflow. No training or inference was
rerun during this readiness check. The detailed course-report readiness matrix
is retained locally and is not part of this experiment-only publication.
