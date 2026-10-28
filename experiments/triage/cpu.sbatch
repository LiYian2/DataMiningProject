#!/bin/bash
#SBATCH --job-name=catch-triage-cpu
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/triage-cpu-%j.out
#SBATCH --error=logs/triage-cpu-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
exec timeout --signal=TERM --kill-after=20s 560s .venv/bin/python -B experiments/triage/run_cpu.py
