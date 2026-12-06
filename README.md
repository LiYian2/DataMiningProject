# CATCH for Multivariate Time-Series Anomaly Detection

## Group 23

### Members: 

- Boyi Zhang (50013590)
- Enji Xiong (50012443)
- Weifeng Chen (50013332)
- Weiran Chen (50026341)

  All authors contributed equally and are listed in alphabetical order by firstname.

This research code studies how access to controller observations and frequency-specific channel relationships affects anomaly detection in industrial time series. The HAI experiments compare a base input, additional controller observations, and a dimension-matched copy control. A second factorial varies whether a model can read the target it reconstructs. The SWaT experiments use the released CATCH profiles as a benchmark and examine calibration and implementation choices separately.

This is a source distribution. It includes the study code, experimental specifications, and the CATCH runtime. Datasets, checkpoints, predictions, figures, and run records are obtained or generated separately.

## Repository layout

| Location | Purpose |
| --- | --- |
| `CATCH/` | Vendored CATCH implementation and benchmark configurations |
| `experiments/redesign20261118/` | HAI data preparation, model variants, training, calibration, and evaluation |
| `experiments/swat/` | SWaT benchmark preparation, CATCH, PCA, and Isolation Forest |
| `experiments/swat20261118/` | Independent normal calibration and the SWaT label implementation bridge |
| `experiments/optional20261118/` | HAI training, copy and synthetic controls, and the GDN comparison |
| `scripts/` | Data setup, HAI event-catalog extraction, and smoke tests |

The other experiment directories retain the source of earlier studies. The main design is specified in the [HAI protocol](experiments/redesign20261118/PROTOCOL.md), [data contract](experiments/redesign20261118/DATA_CONTRACT.md), and [implementation contract](docs/collaboration/CATCH_PAPER_CODE_CONTRACT_2026-11-17.md).

## Environment

Use Linux x86-64, Git, and [uv](https://docs.astral.sh/uv/getting-started/installation/). The lockfile specifies Python 3.13.16 with the CUDA 12.6 PyTorch wheel. CUDA training requires a compatible NVIDIA driver. CPU checks and the scikit-learn baselines use the same Python environment. Run commands from the repository root.

```bash
uv sync --frozen
PY="$PWD/.venv/bin/python"
```

For the additional upstream benchmark dependencies, use `uv sync --frozen --extra baselines`. The vendored tree already includes the NumPy and scheduler-device patches.

If using the ZIP, initialize a local Git snapshot before running controllers that record source hashes and commit IDs. Skip this step if using a Git checkout of this distribution.

```bash
git init
git add .
git commit -m "Record the CATCH study source snapshot"
```

## Data acquisition

### HAI and HAIEnd 23.05

The downloader retrieves the paired HAI/HAIEnd feature files, HAI labels, and label summaries from the [official HAI repository at the pinned revision](https://github.com/icsdataset/hai/tree/2a814cebc9a66b06c9e5cd545e2d72e65d383737). It validates Git LFS objects by SHA-256 and writes a download manifest. Install `curl` and Poppler's `pdftotext` to download the objects and extract event metadata from the official manual.

```bash
HAI=experiments.redesign20261118
RAW="$PWD/dataset/hai-pinned"
R="$PWD/results/redesign20261118"
PREP="$R/prepared-v2"
REV=2a814cebc9a66b06c9e5cd545e2d72e65d383737

mkdir -p "$RAW"
"$PY" -m "$HAI.download" --out "$RAW" --workers 4
curl -fL -o "$RAW/hai_dataset_technical_details.pdf" \
  "https://raw.githubusercontent.com/icsdataset/hai/$REV/hai_dataset_technical_details.pdf"
"$PY" scripts/build_hai_catalog.py \
  --manual "$RAW/hai_dataset_technical_details.pdf" \
  --out experiments/context/attack_catalog.csv
"$PY" -m "$HAI.data" \
  --raw-root "$RAW" --raw-manifest "$RAW/redesign_download_manifest.json" \
  --out "$PREP"
"$PY" -m "$HAI.data_checks" --data-dir "$PREP" --out "$R/data-checks"
```

Raw inputs reside in `dataset/hai-pinned/hai-23.05/` and `dataset/hai-pinned/haiend-23.05/`. The catalog is generated from the official event table. Preparation aligns feature records on unique one-second timestamps, preserves gaps as segment boundaries, and fits the scaler on normal fitting data. The normal validation and calibration segments serve different roles. Test labels are aligned to the original feature record before selecting the paired support.

### SWaT benchmark

Obtain the preprocessed benchmark archive from the [CATCH data-preparation section](https://github.com/decisionintelligence/CATCH#data-preparation).

For the study's exact input, obtain the original `CATCH_dataset.zip` from the course data provider if the public mirror does not yield the matching file.
The SHA-256 of the required extracted `SWAT.csv` is checked below.

The source dataset is [SWaT.A1, December 2015](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/dataset-characteristics/swat/). The [iTrust request form](https://www.sutd.edu.sg/itrust/request-for-datasets/) provides access to the original release. The original iTrust files are not in the benchmark's preprocessed long-table format.

Save the archive as `dataset/CATCH_dataset.zip`. If it already contains `dataset/anomaly_detect/data/` at its top level, use the first command below.
If the provider supplies the extracted files, place them directly under `dataset/anomaly_detect/` (including any benchmark metadata), then run `ln -s ../dataset CATCH/dataset` for the upstream CLI. The study runner reads the root dataset path directly.

```bash
"$PY" scripts/prepare_catch.py
printf '%s  %s\n' \
  a8bad2c5f770dbd04e7ad44f58f565caf1c4fe1a68ab62d2d8625adb4d4cdceb \
  dataset/anomaly_detect/data/SWAT.csv | sha256sum -c -
"$PY" -m experiments.redesign20261118.official prepare
```

Preparation creates `.cache/swat/` with aligned features, labels, and a source manifest. This cache is shared by the SWaT workflows.

## Running experiments

### CPU checks

```bash
"$PY" -B experiments/redesign20261118/evaluation_checks.py
"$PY" -B experiments/swat/check_metrics.py
# The HAI catalog step above enables this additional check.
"$PY" -B -m experiments.redesign20261118.data_checks --self-test
```

### HAI training and evaluation

The main factorial crosses the base, controller, and copy views with frequency-specific and shared masks. The target-access study uses separate fits. All formal cells use seeds 2021, 3021, and 4021. Pointwise and report-time evaluation use their corresponding scored support and calibration rules.

On an allocated CUDA device, the following command fits one normal-only window pilot. Repeat for lengths 512 and 2048, changing both the length and output path.

```bash
CUDA_VISIBLE_DEVICES=0 "$PY" -m "$HAI.train" \
  --data-dir "$PREP" --out "$R/pilots/window-L256" \
  --input B --mask frequency --access ordinary --length 256 \
  --updates 2000 --seed 9001 --batch-size 32 --threads 2
```

The full campaign selects window length, update budget, and inference draws on normal validation before formal fits. The supplied campaign controller uses Task Spooler (`tsp`) with one queue per device for a two-GPU allocation. Run it in a dedicated compute environment, or use the individual payloads with a local scheduler. Wait for each submitted stage before invoking the dependent stage.

```bash
"$PY" -m "$HAI.campaign" select-window
"$PY" -m "$HAI.campaign" budget-submit --updates 2000
"$PY" -m "$HAI.campaign" budget-select --updates 2000
# If no budget was selected, repeat submit/select at 4000, then at 8000.
"$PY" -m "$HAI.campaign" mc-submit
"$PY" -m "$HAI.campaign" mc-select
"$PY" -m "$HAI.campaign" formal-submit
```

After the fits finish, register the cases and freeze the checkpoints. The inference controller orders normal prediction, baseline fits, calibration, and test prediction before evaluation. Its submission stages support `--dry-run`.

```bash
PKG="$R/inference/all"
"$PY" -m "$HAI.cases" register --data-dir "$PREP" --out "$R/CASE_REGISTRY.json"
"$PY" -m "$HAI.inference_control" freeze-checkpoints --block all \
  --package-dir "$PKG" --data-dir "$PREP"
# Run one line at a time, waiting for submitted jobs before the next line.
"$PY" -m "$HAI.inference_control" normal-submit --package-dir "$PKG"
"$PY" -m "$HAI.inference_control" baselines-submit --package-dir "$PKG"
"$PY" -m "$HAI.inference_control" calibration-submit --package-dir "$PKG"
"$PY" -m "$HAI.inference_control" freeze-attacks --package-dir "$PKG"
"$PY" -m "$HAI.inference_control" attack-submit --package-dir "$PKG"
"$PY" -m "$HAI.inference_control" evaluation-submit --package-dir "$PKG"
"$PY" -m "$HAI.inference_control" complete --package-dir "$PKG"
```

Keep predictions under `results/`. Analysis modules consume those newly generated outputs.

### SWaT benchmark profiles

The score and label profiles retain the published model configurations. The label profile uses the native pooled-score threshold and padded tail. The separate [independent calibration protocol](experiments/swat20261118/calibration_protocol.md) uses disjoint normal fit, validation, and calibration segments. The
[implementation bridge](experiments/swat20261118/bridge_PROTOCOL.md) varies attention masking and the optimizer update rule.

The following fresh benchmark workflow trains both published profiles at each seed and freezes all six completed fits before evaluation. Run on an allocated CUDA device. PCA and Isolation Forest can be run on CPU from the same SWaT cache.

```bash
OFFICIAL=experiments.redesign20261118.official_control
SW="$PWD/results/swat-fresh"
fits=()
for profile in score label; do
  for seed in 2021 3021 4021; do
    fit="$SW/$profile-$seed"
    "$PY" -m "$OFFICIAL" fit-auto --profile "$profile" --seed "$seed" --out "$fit"
    fits+=(--fit "$fit")
  done
done
"$PY" -m "$OFFICIAL" freeze "${fits[@]}" --out "$SW/freeze.json"
for profile in score label; do
  for seed in 2021 3021 4021; do
    "$PY" -m "$OFFICIAL" evaluate \
      --fit "$SW/$profile-$seed" --freeze "$SW/freeze.json"
  done
done

"$PY" experiments/swat/run.py run --model pca --seed 2021
"$PY" experiments/swat/run.py run --model iforest --seed 2021
```

The historical SWaT admission, bridge, calibration v2, and other archive replay modules retain their original artifact dependencies. To run those historical workflows, supply the authenticated checkpoints and receipts identified in their protocols. Fresh fits do not substitute for an archived identity.

## Citation

- Wu et al. (2025). *CATCH: Channel-Aware Multivariate Time Series Anomaly Detection via Frequency Patching*. ICLR. [Paper](https://openreview.net/forum?id=m08aK3xxdJ)
- Shin et al. (2020). *HAI 1.0: HIL-based Augmented ICS Security Dataset*. CSET. [Dataset and release citations](https://github.com/icsdataset/hai#citation)
- iTrust, Singapore University of Technology and Design. *Secure Water Treatment (SWaT)*. [Dataset documentation](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/dataset-characteristics/swat/)
