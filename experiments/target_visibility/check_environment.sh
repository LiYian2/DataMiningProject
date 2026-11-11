#!/usr/bin/env bash
set -euo pipefail
cd /home/wrrr/files/DataMiningProject
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONPATH="$PWD/.cache/extension-a-deps"
/home/wrrr/files/DeeplearningPJ/.venv/bin/python -u experiments/target_visibility/checks.py --out results/target_visibility/doc-witness-v2/checks.json
