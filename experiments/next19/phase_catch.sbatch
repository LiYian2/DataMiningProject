#!/bin/bash
#SBATCH --job-name=catch-phase-response
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a40:1
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --output=logs/next19-phase-catch-%j.out
#SBATCH --error=logs/next19-phase-catch-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
# Python stops at540s and saves the last input/RNG. TERM/KILL bound CUDA stalls.
exec timeout --signal=TERM --kill-after=20s 560s .venv/bin/python -B experiments/next19/phase_catch.py
