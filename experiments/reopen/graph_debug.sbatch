#!/bin/bash
#SBATCH --job-name=catch-graph-stage-a
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a40:1
#SBATCH --mem=32G
#SBATCH --time=00:06:00
#SBATCH --output=logs/reopen-graph-stage-a-%j.out
#SBATCH --error=logs/reopen-graph-stage-a-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONDONTWRITEBYTECODE=1
# Record allocation provenance before the unchanged 300-second experiment.
.venv/bin/python -B - <<'PY'
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess

names = ('SLURM_JOB_ID', 'SLURM_JOB_PARTITION', 'SLURM_JOB_NODELIST',
         'SLURM_CPUS_PER_TASK', 'SLURM_JOB_GPUS', 'CUDA_VISIBLE_DEVICES')
record = {'allocation': {k: os.environ.get(k) for k in names},
          'hostname': socket.gethostname(),
          'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
          'launcher_sha256': hashlib.sha256(Path('experiments/reopen/graph_debug.sbatch').read_bytes()).hexdigest(),
          'graph_freeze_sha256': hashlib.sha256(Path('experiments/reopen/GRAPH_FREEZE.json').read_bytes()).hexdigest(),
          'scientific_hard_limit_seconds': 300, 'slurm_limit_seconds': 360,
          'training': False, 'user_requested_debug': True}
path = Path('results/reopen') / ('graph-debug-allocation-' + os.environ['SLURM_JOB_ID'] + '.json')
path.parent.mkdir(parents=True, exist_ok=True)
with path.open('x') as f:
    json.dump(record, f, indent=2)
    f.write('\n')
print(json.dumps(record), flush=True)
PY
exec bash experiments/reopen/graph_run.sh
