#!/bin/bash
#SBATCH --job-name=catch-soft-loop-family
#SBATCH --partition=i64m1tga40u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/completion-loop-family-%j.out
#SBATCH --error=logs/completion-loop-family-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash experiments/completion/run.sh run_loop_family.py
