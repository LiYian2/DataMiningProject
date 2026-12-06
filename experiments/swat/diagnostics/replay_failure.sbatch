#!/bin/bash
#SBATCH --job-name=swat-captured-replay
#SBATCH --partition=i64m1tga800u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --output=logs/captured-replay-%j.out
#SBATCH --error=logs/captured-replay-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg
.venv/bin/python -u experiments/swat/diagnostics/replay_failure.py "$@"
