#!/bin/bash
#SBATCH --job-name=hai-local-prior
#SBATCH --partition=i64m512u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=00:05:00
#SBATCH --output=logs/context-local-prior-%j.out
#SBATCH --error=logs/context-local-prior-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python -u experiments/context/local_prior.py
