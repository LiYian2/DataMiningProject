#!/bin/bash
#SBATCH --job-name=catch-loop-preflight
#SBATCH --partition=i64m1tga40u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --output=logs/completion-loop-preflight-%j.out
#SBATCH --error=logs/completion-loop-preflight-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash experiments/completion/run.sh loop_train.py --preflight
