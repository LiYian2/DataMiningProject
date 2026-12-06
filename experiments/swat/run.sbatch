#!/bin/bash
#SBATCH --job-name=swat
#SBATCH --partition=i64m1tga40u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/swat-%j.out
#SBATCH --error=logs/swat-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the dm project root}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MPLBACKEND=Agg
"$PWD/.venv/bin/python" -u experiments/swat/run.py "$@"
