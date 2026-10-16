#!/bin/bash
#SBATCH --job-name=swat-baselines
#SBATCH --partition=i64m512u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/swat-baselines-%j.out
#SBATCH --error=logs/swat-baselines-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the dm project root}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MPLBACKEND=Agg
python_bin="$PWD/.venv/bin/python"
"$python_bin" -u experiments/swat/run.py run --model pca --seed 2021
for seed in 2021 2022 2023; do
    "$python_bin" -u experiments/swat/run.py run --model iforest --seed "$seed"
done
"$python_bin" experiments/swat/run.py summarize
