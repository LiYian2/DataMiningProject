#!/bin/bash
#SBATCH --partition=debug
#SBATCH --job-name=catch-cost-check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:a40:1
#SBATCH --mem=16G
#SBATCH --time=00:20:00

set -euo pipefail
# Submit from the shared worktree, with --output/--error paths supplied by caller.
# Arguments: unique job name, checkpoint path, fresh output directory, draws.
test "$#" -eq 4
test -n "${SLURM_JOB_ID:-}"
exec .venv/bin/python -m experiments.redesign20261118.job \
  --name "$1" --gpu slurm --threads 2 -- \
  .venv/bin/python -m experiments.redesign20261118.cost \
  --data-dir results/redesign20261118/prepared-v2 \
  --checkpoint "$2" --out "$3" --draws "$4" --threads 2
