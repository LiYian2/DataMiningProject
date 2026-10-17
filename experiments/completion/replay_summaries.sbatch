#!/bin/bash
#SBATCH --job-name=catch-summary-replay
#SBATCH --partition=i64m512u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/completion-summary-replay-%j.out
#SBATCH --error=logs/completion-summary-replay-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
# Submit with afterok dependency on the packaging job. Existing bundle is read-only;
# all replay tables, comparisons and command logs go to a fresh outside directory.
.venv/bin/python -B -u experiments/completion/replay_summaries.py "$@"
