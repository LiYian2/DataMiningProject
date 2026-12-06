#!/bin/bash
#SBATCH --job-name=hai-context-catch
#SBATCH --partition=i64m1tga800u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=logs/relations-catch-%j.out
#SBATCH --error=logs/relations-catch-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export CATCH_PROVENANCE_FILE="$PWD/.cache/provenance/norevin-diagnostic-dm1-datasetdir.json"
.venv/bin/python -u experiments/relations/train_catch.py "$@"
