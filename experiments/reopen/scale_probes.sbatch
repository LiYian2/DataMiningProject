#!/bin/bash
#SBATCH --job-name=catch-scale-probes
#SBATCH --partition=i64m512u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/reopen-scale-probes-%j.out
#SBATCH --error=logs/reopen-scale-probes-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
exec .venv/bin/python -B -u experiments/reopen/scale_probes.py
