#!/bin/bash
#SBATCH --job-name=catch-graph-response
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:03:00
#SBATCH --output=logs/reopen-graph-response-%j.out
#SBATCH --error=logs/reopen-graph-response-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
exec .venv/bin/python -B -u experiments/reopen/graph_response_audit.py
