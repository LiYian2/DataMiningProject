# Data acquisition

## HAI and HAIEnd 23.05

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

## SWaT benchmark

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
