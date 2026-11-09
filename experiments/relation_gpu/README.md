# Local GPU follow-up

This directory keeps the GPU work separate from the completed CPU screen.
`PROTOCOL.md` and `FREEZE_neural.json` specify the three-seed signed-relation
confirmation. `PARTNER_PROTOCOL.md` and its separate freeze specify the small
partner diagnostic. Read `RESULTS.md` and `jobs.json` for actual outcomes and
execution status; protocols describe planned scope, not proof of completion.

## Environment and provenance

Local NVIDIA RTX4060 Laptop GPU,8GB, driver580.178.04. The already installed
read-only `/home/wrrr/files/DeeplearningPJ/.venv/bin/python` provides Python3.12.3,
torch2.7.1+cu126, NumPy2.2.6, SciPy1.18.1 and scikit-learn1.6.1. Einops0.8.1 is in
this repository's `.cache/extension-a-deps`. Neither environment was modified.
Version pins are also recorded in `../relation_followup/requirements-neural.txt`;
fresh environment installation and cross-machine numerical equivalence were not
tested here. The root Python3.13 uv.lock is a different environment.

CUDA must be exposed to the process. In the agent filesystem sandbox the NVIDIA
driver was invisible; authorized GPU commands ran outside it. Do not interpret
a sandbox-only `torch.cuda.is_available()==False` as a broken system driver.
The runner checks for CUDA and fails rather than silently falling back to CPU.
FP32, deterministic algorithms, no TF32/mixed precision, two CPU threads.

Old A1/A2/CPU sources and the CATCH submodule remain unchanged. The main adapter
is derived from the frozen CPU code; fixture checks establish exact CPU inference
equivalence and fixed-mask CPU/GPU tolerance. Stochastic CUDA masks need not match
CPU RNG draws. Each comparison uses the same device and paired seed schedule.
`partner_adapter.py` temporarily binds the frozen partner generator's import names
while loading it, restoring the GPU modules afterward. Preserve sibling experiment
directories and the pinned CATCH submodule when moving this workflow.

## Execution

From the repository root, use unused output paths; runners refuse overwrites:

```bash
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/.cache/extension-a-deps"
GPU_PY=/home/wrrr/files/DeeplearningPJ/.venv/bin/python

"$GPU_PY" experiments/relation_gpu/checks.py --out results/relation_gpu/repro-fixture/checks.json
"$GPU_PY" experiments/relation_gpu/run_neural.py --profile --out results/relation_gpu/repro-profile
"$GPU_PY" experiments/relation_gpu/run_neural.py --out results/relation_gpu/repro-confirmation
"$GPU_PY" experiments/relation_gpu/analyze.py --run results/relation_gpu/repro-confirmation
```

Inspect all confirmation outcomes before the separate diagnostic:

```bash
"$GPU_PY" experiments/relation_gpu/checks_partner.py --out results/relation_gpu/repro-partner-fixture/checks.json
"$GPU_PY" experiments/relation_gpu/run_partner.py --out results/relation_gpu/repro-partner
```

Repeating the archived seeds is reproduction, not fresh confirmation. The
confirmation runner enforces180s/fit and2400s total training; the partner runner
has three fits each capped at180s. A capped rerun is not equivalent to a plateau
result. Do not regenerate freezes to bypass a mismatch; changes require a new
version and a pre-run source/config/protocol commit.

## Saved-output replay and figures

```bash
"$GPU_PY" experiments/relation_gpu/audit.py --task neural \
  --run results/relation_gpu/confirmation-v1 --out results/relation_gpu/replay-confirmation
"$GPU_PY" experiments/relation_gpu/audit_partner.py \
  --run results/relation_gpu/partner-v1 --out results/relation_gpu/replay-partner

export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export XDG_CACHE_HOME="$PWD/.cache"
/home/wrrr/anaconda3/bin/python3 experiments/relation_gpu/plot.py --task confirmation \
  --evidence experiments/relation_gpu/evidence/confirmation-v1 --out results/relation_gpu/replotted
/home/wrrr/anaconda3/bin/python3 experiments/relation_gpu/plot.py --task partner \
  --evidence experiments/relation_gpu/evidence/partner-v1 --out results/relation_gpu/replotted
```

Replay regenerates signals, refits classical models, reruns saved CUDA inference,
checks raw hashes/checkpoints/thresholds, and independently recalculates AP/counts.
It does not repeat neural training or represent independent human replication.
Plots use the already installed Python3.14.6/NumPy2.4.6/matplotlib3.11.0 runtime.
PNG and editable-text SVG outputs are generated from committed metric tables only.

Small original JSON/CSV/log evidence is archived under `evidence/`. Manifests hash
the original run outputs; later assessments/audits are separate artifacts. Bulk
checkpoints and NPZ scores stay ignored under `results/relation_gpu/`; signals can
be rebuilt from frozen seeds and checked against logical dtype/shape/byte hashes.
No remote HPC, Slurm or SSH allocation is used by these entry points.
