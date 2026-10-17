#!/bin/bash
#SBATCH --job-name=catch-clean-reproduce
#SBATCH --partition=i64m1tga40u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=logs/completion-clean-%j.out
#SBATCH --error=logs/completion-clean-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
project_root="$PWD"
run_root="$project_root/results/reproduce/hai-normal-2021-v1"
.venv/bin/python experiments/completion/setup_clean.py --revision "${1:?committed source revision}" --out "$run_root"
cd "$run_root/checkout"
bash experiments/reproduce/run.sh "$run_root/artifacts"
.venv/bin/python -u experiments/reproduce/compare.py \
  --data "$run_root/artifacts/data" --run "$run_root/artifacts/run" \
  --anchor-data "$project_root/results/relations/normal-data-2021" \
  --anchor-catch "$project_root/results/evidence_paths/reference-2021-v1" \
  --anchor-baselines "$project_root/results/relations/baselines-2021" \
  --out "$run_root/comparison"
