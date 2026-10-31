#!/bin/bash
#SBATCH --job-name=catch-c3-evaluate
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a40:1
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --output=logs/repeat-evaluate-%j.out
#SBATCH --error=logs/repeat-evaluate-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
exec timeout --signal=TERM --kill-after=20s 560s .venv/bin/python -B experiments/repeatability/run_evaluate.py
