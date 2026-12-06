#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
out=results/reopen/graph-stage-a-v1
mkdir -p results/reopen
mkdir "$out" # Refuse any existing attempt, including FAILED; never resume/overwrite.
printf '%s\n' '{"status":"RUNNING","phase":"launch"}' > "$out/status.json"
set +e
# Python stops at285s to preserve the failure fixture. A stuck native call gets
# TERM at290s and KILL at300s. Cleanup below is CPU-only and never retries.
timeout --signal=TERM --kill-after=10s 290s .venv/bin/python -u experiments/reopen/graph_stage_a.py
code=$?
set -e
if (( code != 0 )); then
    .venv/bin/python - "$out" "$code" <<'PY'
import json
from pathlib import Path
import sys
path = Path(sys.argv[1]) / 'status.json'
try:
    status = json.loads(path.read_text())
except (OSError, ValueError):
    status = {}
status.update(status='FAILED', launcher_exit_code=int(sys.argv[2]), automatic_continuation=False)
path.write_text(json.dumps(status, indent=2) + '\n')
PY
fi
exit "$code"
