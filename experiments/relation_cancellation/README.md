# A2: signed band cancellation

[RESULTS.md](RESULTS.md) contains the outcome and limits. This CPU-only stage
validates a synthetic task that separates pooled from band-conditioned linear
regression. It does not validate CATCH, change its source, or test changing
binary mask connectivity. Both development and fresh-draw confirmation passed.

## Files and data

- `config.json`, `PROTOCOL.md`, `FREEZE.json`: fixed before all formal draws.
- `data.py`: complete synthetic dataset generator; no download, private data,
  missing data or sample-only exception is involved.
- `baselines.py`, `metrics.py`, `run.py`: normal-only fits and full evaluation.
- `checks.py`:8 fixture checks; fixture seeds are separate from both phases.
- `audit.py`: deterministic data regeneration/refitting, exact score replay,
  independent AP/count calculation and evidence verification. This post-freeze
  audit does not alter the frozen scientific implementation.
- `evidence/`: complete small original CSV/JSON evidence, logs and audit receipts.
  The raw manifests cover original products; later audit/check receipts are
  additional files. SHA256s remain unchanged in the copied evidence.
- `figures/`: inspected PNG previews and vector PDF exports from confirmation.
- `results/relation_cancellation/`: ignored raw scores and fitted parameter arrays.
  Signal copies are generated on demand. `data_sha256.json` records each logical
  signal array using dtype + shape + contiguous bytes, not a compressed-file hash.

All4096 test records in each cell are used. Anomaly/benign records are paired
transformations of these backgrounds, not independent new datasets. Each normal
calibration set also has4096 records. The two data conditions share random draws.

## Environment

Observed: Python3.14.6, NumPy2.4.6, SciPy1.18.0, scikit-learn1.9.0,
matplotlib3.11.0. Actual interpreter: `/home/wrrr/anaconda3/bin/python3`.
No torch, GPU package or network access is required at execution time.
Dependencies were already installed; this work did not modify that environment.

An isolated installation route is below; a fresh installation has not been
tested. Recorded exact replay uses the observed environment. This workflow
does not use the repository's main Python3.13 `uv.lock`.

```bash
cd /home/wrrr/files/DataMiningProject
python3.14 -m venv .cache/cancellation-venv
uv pip install --python .cache/cancellation-venv/bin/python \
  --cache-dir .cache/uv -r experiments/relation_cancellation/requirements-cpu.txt
```

## Reproduce the fixed workflow

Use a new output directory each time; the runner refuses to overwrite evidence.
The full workflow produces all data internally. No binary input artifact is
required to recreate the reported numerical experiment.

```bash
cd /home/wrrr/files/DataMiningProject
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export XDG_CACHE_HOME="$PWD/.cache"
CANCELLATION_PY=/home/wrrr/anaconda3/bin/python3
# Or use the isolated installation:
# CANCELLATION_PY="$PWD/.cache/cancellation-venv/bin/python"

"$CANCELLATION_PY" experiments/relation_cancellation/checks.py
"$CANCELLATION_PY" experiments/relation_cancellation/run.py \
  --phase development --out results/relation_cancellation/repro-development
"$CANCELLATION_PY" experiments/relation_cancellation/run.py \
  --phase confirmation --development results/relation_cancellation/repro-development \
  --out results/relation_cancellation/repro-confirmation
"$CANCELLATION_PY" experiments/relation_cancellation/audit.py \
  --run results/relation_cancellation/repro-confirmation \
  --out results/relation_cancellation/repro-confirmation-audit
"$CANCELLATION_PY" experiments/relation_cancellation/plot.py \
  --evidence results/relation_cancellation/repro-confirmation \
  --out results/relation_cancellation/repro-figures
```

Confirmation refuses entry unless development is complete, all its gates pass,
its files match its manifest, and the scientific source freeze is unchanged.
The documented commands replay already seen seeds; they are not a new blind
confirmation. Original development evidence/decision was committed before the
first confirmation, as recorded in `DEVELOPMENT_DECISION.md` and `jobs.json`.

For audit without a new scientific run, substitute the existing
`results/relation_cancellation/development-v1` or `confirmation-v1` as `--run`,
and use a new audit output path. This regenerates records and refits only the
small normal-only baselines, with no new test seeds. Models, scores and thresholds
are compared exactly; AP is recomputed independently with tied scores grouped.

The runner enforces a180-second wall limit per phase and records a failure rather
than retrying or using GPU. On the observed machine each phase took about8s;
this is not a portable speed guarantee. Eight fixture checks cover analytic
cancellation, matching, power preservation, benign invariance and serialization.

Do not overwrite `FREEZE.json` to include later plotting/audit code. Any new
scientific variant needs a new version, protocol, freeze, pre-run commit and fresh
confirmation draws. Existing A1/A2 evidence and their distinct outcomes remain.
