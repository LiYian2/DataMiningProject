#!/bin/bash
#SBATCH --job-name=catch-completion-package
#SBATCH --partition=i64m512u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/completion-package-%j.out
#SBATCH --error=logs/completion-package-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
# Submit only after mask evaluation/summary, the terminal loop family, semantics,
# and clean comparison are complete. Python also validates these gates itself.
.venv/bin/python -B -u experiments/completion/package.py "$@"
