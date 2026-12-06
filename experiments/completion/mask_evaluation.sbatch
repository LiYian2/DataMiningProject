#!/bin/bash
#SBATCH --job-name=catch-mask-evaluation
#SBATCH --partition=i64m1tga40u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=logs/completion-mask-evaluation-%j.out
#SBATCH --error=logs/completion-mask-evaluation-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bash experiments/completion/run.sh mask_evaluate.py
bash experiments/completion/run.sh mask_summary.py
