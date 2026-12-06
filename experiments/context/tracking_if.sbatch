#!/bin/bash
#SBATCH --job-name=hai-tracking-if
#SBATCH --partition=i64m512u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --output=logs/context-tracking-if-%j.out
#SBATCH --error=logs/context-tracking-if-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python -u experiments/context/tracking_if.py
