#!/bin/bash
#SBATCH --job-name=catch-inspection-repair
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --output=logs/inspection-%j.out
#SBATCH --error=logs/inspection-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export MPLCONFIGDIR="${TMPDIR:-/tmp}/catch-inspection-${SLURM_JOB_ID}"
exec timeout --signal=TERM --kill-after=15s 280s .venv/bin/python -B experiments/inspection_cases/analyze.py --out results/inspection_cases/cpu-v2 --freeze experiments/inspection_cases/FREEZE-v2.json --compare-tables results/inspection_cases/cpu-v1
