# Extension A — known frequency-dependent relations

Read [RESULTS.md](RESULTS.md) first. The CPU pilot is complete; its scientific
gate failed, and no method is promoted. GPU confirmation is deferred. The pilot
uses entirely generated data, so there is no private dataset download requirement.

## Evidence and boundaries

- Frozen scientific protocol: [PROTOCOL.md](PROTOCOL.md), [config.json](config.json),
  [FREEZE.json](FREEZE.json); source commit `da5b451`.
- [evidence/cpu-v1/](evidence/cpu-v1/) contains all small tables, original manifests,
  histories, logs, calibration diagnosis and replay receipt. Original evidence
  is copied without editing; the input manifest lists the original 94 products.
  Later audit/check logs and aggregate training curves are additional files.
- [figures/](figures/) provides PNG previews and vector PDFs. The CPU execution
  and historical scientific STOPs elsewhere in this repository are distinct.
- Raw arrays and weights: `results/relation_ground_truth/cpu-v1/` (ignored by Git).
  Their original hashes remain in `evidence/cpu-v1/manifest.json`.
- [jobs.json](jobs.json) records scope, commands, resources and status. No GPU or
  remote compute was used; a CUDA-capable torch wheel does not imply GPU usage.

## Runtime

The observed run used Python 3.12.3, torch 2.7.1+cu126, NumPy 2.2.6,
scikit-learn 1.6.1, SciPy 1.18.1 and einops 0.8.1. The read-only interpreter was
`/home/wrrr/files/DeeplearningPJ/.venv/bin/python`; that environment was not modified.
Only einops was installed in this project's ignored `.cache/extension-a-deps/`.
The plotter uses matplotlib 3.10.3 and does not require pandas.

For a separate CPU environment, the following is the documented installation
route. A fresh installation and bitwise equivalence of the CPU wheel have **not**
been tested; the recorded replay used the observed environment. This isolated
Python 3.12 runner does not use the repository's main Python 3.13 `uv.lock`.

```bash
cd /home/wrrr/files/DataMiningProject
python3.12 -m venv .cache/extension-a-venv
uv pip install --python .cache/extension-a-venv/bin/python \
  --cache-dir .cache/uv torch==2.7.1 \
  --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .cache/extension-a-venv/bin/python \
  --cache-dir .cache/uv -r experiments/relation_ground_truth/requirements-cpu.txt
```

The repository and its pinned CATCH submodule must both be present (see the root
README). `backbone.py` imports the upstream model through namespace stubs, avoiding
unrelated benchmark CLI dependencies. It does not modify the CATCH submodule.

## Run, verify and plot

For the already installed local runtime:

```bash
cd /home/wrrr/files/DataMiningProject
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/.cache/extension-a-deps"
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export XDG_CACHE_HOME="$PWD/.cache"
EXTENSION_A_PY=/home/wrrr/files/DeeplearningPJ/.venv/bin/python
# For the separate environment above, instead use:
# EXTENSION_A_PY="$PWD/.cache/extension-a-venv/bin/python"

"$EXTENSION_A_PY" experiments/relation_ground_truth/checks.py
"$EXTENSION_A_PY" experiments/relation_ground_truth/run.py \
  --out results/relation_ground_truth/cpu-reproduction
"$EXTENSION_A_PY" experiments/relation_ground_truth/audit.py \
  --run results/relation_ground_truth/cpu-reproduction \
  --out results/relation_ground_truth/cpu-reproduction-audit
"$EXTENSION_A_PY" experiments/relation_ground_truth/plot.py \
  --evidence experiments/relation_ground_truth/evidence/cpu-v1 \
  --out results/relation_ground_truth/replotted-archive
```

The runner and auditor require a new output directory, preventing accidental
replacement of previous results. The plot command above reproduces the archived
figures. For a new run's figures, copy its `summary.csv` and the audit's
`training_curves.csv`/`calibration_diagnostic.csv` into a separate evidence directory
and use that directory as `--evidence`.

To replay the **existing** raw run without training:

```bash
"$EXTENSION_A_PY" experiments/relation_ground_truth/audit.py \
  --run results/relation_ground_truth/cpu-v1 \
  --out results/relation_ground_truth/cpu-v1-replay-new
```

The audit regenerates all records, reruns inference, recalibrates from normal
data, independently calculates AP/threshold counts, and verifies all original
file hashes. It never modifies the run or trains a model. AP recomputation handles
tied scores as a group. This is automated reproducibility, not an independent
replication. Fresh execution runtime/checkpoint serialization metadata need not
have the same file hashes as the archived run, even if numerical results agree.

Do not re-run `freeze.py` merely to generate figures. `FREEZE.json` preserves the
pre-experiment training/configuration/protocol hashes; post-result `audit.py` and
`plot.py` are versioned separately. Any new scientific configuration needs its
own directory, protocol, source freeze, data splits and pre-run commit.
