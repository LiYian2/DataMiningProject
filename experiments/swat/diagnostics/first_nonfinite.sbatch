#!/bin/bash
#SBATCH --job-name=swat-nan-diagnosis
#SBATCH --partition=i64m1tga800u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/first-nonfinite-%j.out
#SBATCH --error=logs/first-nonfinite-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg
.venv/bin/python -u experiments/swat/diagnostics/first_nonfinite.py
