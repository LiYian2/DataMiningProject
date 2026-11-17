#!/bin/bash
#SBATCH --partition=debug
#SBATCH --job-name=catch-normal-check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a40:1
#SBATCH --mem=16G
#SBATCH --time=00:20:00

set -euo pipefail
# Submit from the shared frozen worktree; caller supplies --output/--error.
# Arguments: unique job name, L256 pilot BEST checkpoint, fresh output, draws.
test "$#" -eq 4
test -n "${SLURM_JOB_ID:-}"
test -n "${CUDA_VISIBLE_DEVICES:-}"
exec .venv/bin/python -m experiments.redesign20261118.job \
  --name "$1" --gpu slurm --threads 4 -- \
  .venv/bin/python -m experiments.redesign20261118.normal_acceptance \
  --data-dir results/redesign20261118/prepared-v2 \
  --checkpoint "$2" --out "$3" --draws "$4" --threads 4
