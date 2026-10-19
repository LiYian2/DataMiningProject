#!/bin/bash
#SBATCH --job-name=catch-localization-stress
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --output=logs/next19-localization-stress-%j.out
#SBATCH --error=logs/next19-localization-stress-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
exec timeout --signal=TERM --kill-after=20s 260s .venv/bin/python -B -u experiments/next19/localization_stress.py
