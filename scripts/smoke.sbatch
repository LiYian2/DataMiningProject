#!/bin/bash
#SBATCH --job-name=catch-smoke
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/smoke-%j.out
#SBATCH --error=logs/smoke-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script from the dm project root}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export MPLBACKEND=Agg
nvidia-smi
"$PWD/.venv/bin/python" -u scripts/smoke_catch.py --require-cuda
