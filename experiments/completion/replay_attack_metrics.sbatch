#!/bin/bash
#SBATCH --job-name=catch-attack-metric-replay
#SBATCH --partition=i64m512u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/completion-attack-metric-replay-%j.out
#SBATCH --error=logs/completion-attack-metric-replay-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
# Frozen predictions/labels only; no weights, model forward, fitting or new threshold.
# For a capsule, pass --root CAPSULE --out a fresh directory outside it.
.venv/bin/python -B -u experiments/completion/replay_attack_metrics.py "$@"
