#!/bin/bash
#SBATCH --partition=debug
#SBATCH --job-name=catch-validation-batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:a40:1
#SBATCH --mem=16G
#SBATCH --time=00:29:00

set -euo pipefail
# Source must be committed/synchronized before submission. One fit folder per job.
# Arguments: unique job name, completed access pilot folder, NEW output directory,
# then optional benchmark flags (e.g. --scopes validation prediction).
test "$#" -ge 3
test -n "${SLURM_JOB_ID:-}"
test -n "${CUDA_VISIBLE_DEVICES:-}"
job_name="$1"
fit_folder="$2"
output_folder="$3"
shift 3
exec .venv/bin/python -m experiments.redesign20261118.job \
  --name "$job_name" --gpu slurm --threads 2 -- \
  .venv/bin/python -m experiments.redesign20261118.validation_batch_benchmark benchmark \
  --data-dir results/redesign20261118/prepared-v2 \
  --fit "$fit_folder" --out "$output_folder" --threads 2 "$@"
