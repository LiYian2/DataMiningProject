#!/bin/bash
#SBATCH --job-name=catch-triage-diagnosis
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --output=logs/triage-diagnosis-%j.out
#SBATCH --error=logs/triage-diagnosis-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
exec timeout --signal=TERM --kill-after=20s 260s .venv/bin/python -B experiments/triage/diagnose.py
