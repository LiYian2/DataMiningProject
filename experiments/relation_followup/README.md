# Two follow-up tasks — completed CPU stages

Start with [RESULTS.md](RESULTS.md), then [NEURAL_RESULTS.md](NEURAL_RESULTS.md)
and [PARTNER_RESULTS.md](PARTNER_RESULTS.md). The first is a single-seed CATCH
screen with normal-validation stopping; the second is a developed and confirmed
linear feature-selection task. Neither is a promoted new detector or proof of
unconstrained superiority of frequency-varying binary masks.

## Provenance and data

- `FREEZE_neural.json` pins the CATCH screen to source341ddab plus the unchanged
  A2 generator/config/baselines and exact upstream CATCH sources. Source files
  inside the submodule were not edited.
- `FREEZE_partner.json` pins the partner task to sourcef902af8. The development
  evidence/confirmation decision was committed asf9fdc36 before new confirmation
  draws; the source/config freeze remained unchanged.
- `support.py` imports the frozen A2 generator from the sibling experiment;
  preserve that directory when transferring this workflow. No private dataset
  download is required. Full signals are generated from recorded seeds.
- `evidence/` holds all small original CSV/JSON products, logs and later audit
  receipts. Raw manifests describe original products; audits/check receipts are
  additional artifacts. Original small evidence is copied without editing.
- Raw models and scores are in ignored `results/relation_followup/` subdirectories
  `neural-cpu-v1`, `partner-development-v1`, and `partner-confirmation-v1`.
  `data_sha256.json` records logical dtype/shape/contiguous-byte hashes; complete
  signals are regenerated rather than duplicated in the repository.
- `figures/` contains inspected PNG previews and vector PDF figures. `jobs.json`
  records actual execution and resource counts; `NEXT_COMPUTE.md` is only a
  future candidate list, not submitted work.

## Two observed runtimes

The small CATCH screen and its audit use the already installed read-only
`/home/wrrr/files/DeeplearningPJ/.venv/bin/python`: Python3.12.3, torch2.7.1+cu126,
NumPy2.2.6, SciPy1.18.1, scikit-learn1.6.1, einops0.8.1. The CUDA-capable wheel
ran CPU tensors only. Einops is in this repository's `.cache/extension-a-deps`;
the other project's environment was not modified.

The partner task and all plots use `/home/wrrr/anaconda3/bin/python3`:
Python3.14.6, NumPy2.4.6, SciPy1.18.0, scikit-learn1.9.0, matplotlib3.11.0.
No dependency installation was needed this round. These isolated workflows do
not use the root project's Python3.13 `uv.lock`.

For a fresh environment, `requirements-neural.txt` and `requirements-partner.txt`
record observed versions. Install torch2.7.1 from the official CPU wheel index
if GPU libraries are unnecessary. A fresh installation and cross-wheel numerical
equivalence have not been tested; the recorded audits use the observed runtimes.
Example setup (not executed here):

```bash
cd /home/wrrr/files/DataMiningProject
python3.12 -m venv .cache/followup-neural-venv
uv pip install --python .cache/followup-neural-venv/bin/python --cache-dir .cache/uv \
  torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .cache/followup-neural-venv/bin/python --cache-dir .cache/uv \
  -r experiments/relation_followup/requirements-neural.txt
python3.14 -m venv .cache/followup-partner-venv
uv pip install --python .cache/followup-partner-venv/bin/python --cache-dir .cache/uv \
  -r experiments/relation_followup/requirements-partner.txt
```

## Replay existing artifacts without neural retraining

```bash
cd /home/wrrr/files/DataMiningProject
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export PYTHONPATH="$PWD/.cache/extension-a-deps"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export XDG_CACHE_HOME="$PWD/.cache"
FOLLOWUP_TORCH_PY=/home/wrrr/files/DeeplearningPJ/.venv/bin/python
FOLLOWUP_CPU_PY=/home/wrrr/anaconda3/bin/python3

"$FOLLOWUP_TORCH_PY" experiments/relation_followup/audit.py --task neural \
  --run results/relation_followup/neural-cpu-v1 \
  --out results/relation_followup/neural-replay-new
"$FOLLOWUP_CPU_PY" experiments/relation_followup/audit.py --task partner \
  --run results/relation_followup/partner-confirmation-v1 \
  --out results/relation_followup/partner-replay-new
```

Audits regenerate all signals, refit classical baselines, rerun inference, verify
raw hashes and independently calculate AP/threshold counts/Wilson intervals.
The neural audit also checks selected checkpoint validation values, stopping
receipts, initial states and order-prefix hashes. It does not repeat neural
training. This is same-environment replay, not independent human replication.

## Reconstruct the full fixed workflow from source

Using the variables above, choose new output paths:

```bash
"$FOLLOWUP_TORCH_PY" experiments/relation_followup/checks_neural.py
"$FOLLOWUP_TORCH_PY" experiments/relation_followup/run_neural.py --profile \
  --out results/relation_followup/repro-profile
"$FOLLOWUP_TORCH_PY" experiments/relation_followup/run_neural.py \
  --out results/relation_followup/repro-neural

"$FOLLOWUP_CPU_PY" experiments/relation_followup/checks_partner.py
"$FOLLOWUP_CPU_PY" experiments/relation_followup/run_partner.py --phase development \
  --out results/relation_followup/repro-partner-development
"$FOLLOWUP_CPU_PY" experiments/relation_followup/run_partner.py --phase confirmation \
  --development results/relation_followup/repro-partner-development \
  --out results/relation_followup/repro-partner-confirmation
```

Confirmation requires passing development, matching file hashes and unchanged
source. Repeating these already seen seeds is reproduction, not a new blind test.
The original scientific development/confirmation ordering and intervening commit
remain documented. Every run/audit refuses to overwrite an output directory.

CPU budgets are fixed: neural60s/fit and600s total training; partner180s/phase.
If a slower machine hits the neural budget, its capped result is not equivalent
to the archived plateau run. A full rerun's timing/serialization metadata need
not match; compare actual numerical metrics and stopping outcomes to the archive.
Fresh full neural retraining was not part of the reported audit.

## Figures and future changes

```bash
"$FOLLOWUP_CPU_PY" experiments/relation_followup/plot.py --task neural \
  --evidence experiments/relation_followup/evidence/neural-cpu-v1 \
  --out results/relation_followup/replotted-neural
"$FOLLOWUP_CPU_PY" experiments/relation_followup/plot.py --task partner \
  --evidence experiments/relation_followup/evidence/partner-confirmation-v1 \
  --out results/relation_followup/replotted-partner
```

Do not regenerate scientific freezes just to plot/audit. Any new architecture,
training budget, GPU backend, seed pool, target score or construction needs a
new version and pre-run commit. No new GPU/SSH job is pending. Existing A1/A2
findings, including failed gates, remain intact.
