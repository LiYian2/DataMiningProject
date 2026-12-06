#!/bin/bash
#SBATCH --job-name=swat-control
#SBATCH --partition=i64m1tga800u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=16:00:00
#SBATCH --array=0-2%1
#SBATCH --output=logs/control-%A_%a.out
#SBATCH --error=logs/control-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg
variants=(no-revin window-1024 window-4096)
.venv/bin/python -u experiments/swat/controls.py "${variants[$SLURM_ARRAY_TASK_ID]}"
