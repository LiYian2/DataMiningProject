#!/bin/bash
#SBATCH --job-name=swat-catch
#SBATCH --partition=i64m1tga800u
#SBATCH --array=0-2%2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/swat-%A_%a.out
#SBATCH --error=logs/swat-%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the dm project root}"
seed=$((2021 + SLURM_ARRAY_TASK_ID))
bash experiments/swat/run.sbatch run --model "${1:?catch-score or catch-label}" --seed "$seed"
