#!/bin/bash
#SBATCH --job-name=hai-mask-diagnose
#SBATCH --partition=i64m1tga800u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=00:10:00
#SBATCH --output=logs/context-mask-diagnosis-%j.out
#SBATCH --error=logs/context-mask-diagnosis-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python -u experiments/context/diagnose_masks.py
