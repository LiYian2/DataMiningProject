#!/bin/bash
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a40:1
#SBATCH --mem=40G
#SBATCH --time=00:25:00
#SBATCH --output=logs/issue4-%j.out
#SBATCH --error=logs/issue4-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
case "$1" in
    profile) exec .venv/bin/python -Bu experiments/issue4/compute_pilot.py ;;
    synthetic-profile) exec .venv/bin/python -Bu experiments/target_visibility/run.py --profile --out "results/issue4/synthetic-profile-$SLURM_JOB_ID" ;;
    synthetic) shift; exec .venv/bin/python -Bu experiments/issue4/synthetic.py "$@" ;;
    industrial) shift; exec .venv/bin/python -Bu experiments/issue4/industrial.py "$@" ;;
    evaluate) shift; exec .venv/bin/python -Bu experiments/issue4/evaluate.py "$@" ;;
    latency) exec .venv/bin/python -Bu experiments/issue4/report_latency.py ;;
    *) exit 2 ;;
esac
