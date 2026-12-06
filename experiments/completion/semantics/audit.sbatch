#!/bin/bash
#SBATCH --job-name=catch-semantic-audit
#SBATCH --partition=i64m512u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=00:10:00
#SBATCH --output=logs/completion-semantics-%j.out
#SBATCH --error=logs/completion-semantics-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python -B -u experiments/completion/semantics/audit.py \
  --dataset-root dataset --output results/completion/semantics-v1
