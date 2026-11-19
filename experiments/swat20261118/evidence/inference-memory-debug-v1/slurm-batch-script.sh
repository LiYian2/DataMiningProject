#!/bin/bash
#SBATCH --job-name=catch-swat-score-memory
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:a40:1
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/hpc2hdd/home/wchen330/jhspoolers/DataMiningProject-redesign-20261118/results/swat20261118/inference-debug-%j.out
#SBATCH --error=/hpc2hdd/home/wchen330/jhspoolers/DataMiningProject-redesign-20261118/results/swat20261118/inference-debug-%j.err
set -euo pipefail
cd /hpc2hdd/home/wchen330/jhspoolers/DataMiningProject-redesign-20261118
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
for profile in score label; do
  .venv/bin/python -B -m experiments.swat20261118.calibration_inference_probe \
    --profile "$profile" --threads 2 \
    --smoke-dir "results/swat20261118/calibration-v2-gpu-smoke-${profile}-v1" \
    --out "results/swat20261118/inference-memory-${profile}-debug-v1"
done
