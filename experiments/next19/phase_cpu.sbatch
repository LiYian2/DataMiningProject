#!/bin/bash
#SBATCH --job-name=catch-phase-cpu
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/next19-phase-cpu-%j.out
#SBATCH --error=logs/next19-phase-cpu-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
exec .venv/bin/python -B -u experiments/next19/phase_pilot.py
