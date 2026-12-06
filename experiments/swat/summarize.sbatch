#!/bin/bash
#SBATCH --job-name=swat-summary
#SBATCH --partition=i64m512u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=logs/swat-summary-%j.out
#SBATCH --error=logs/swat-summary-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the dm project root}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export MPLBACKEND=Agg
"$PWD/.venv/bin/python" -u experiments/swat/run.py summarize
