#!/bin/bash
#SBATCH --job-name=hai-mask-check
#SBATCH --partition=i64m1tga800u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=00:10:00
#SBATCH --output=logs/context-mask-check-%j.out
#SBATCH --error=logs/context-mask-check-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export CATCH_PROVENANCE_FILE="$PWD/.cache/provenance/norevin-diagnostic-dm1-datasetdir.json"
.venv/bin/python -u experiments/context/trained_mask.py --preflight
