#!/bin/bash
#SBATCH --job-name=swat-stable-mask
#SBATCH --partition=i64m1tga800u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --array=0-1%1
#SBATCH --output=logs/stable-mask-%A_%a.out
#SBATCH --error=logs/stable-mask-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg
variants=(revin norevin)
.venv/bin/python -u experiments/swat/diagnostics/repaired_controls.py "${variants[$SLURM_ARRAY_TASK_ID]}"
