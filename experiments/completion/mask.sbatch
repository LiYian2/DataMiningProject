#!/bin/bash
#SBATCH --job-name=catch-mask-closure
#SBATCH --partition=i64m1tga40u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=logs/completion-mask-%j.out
#SBATCH --error=logs/completion-mask-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
# Recheck exact anchor replay on the replacement A40 runtime; keep old preflight.
.venv/bin/python -u - <<'PY'
import sys
sys.path.insert(0, 'experiments/completion')
import mask_closure as experiment
experiment.PREFLIGHT = experiment.BASE / 'preflight-slurm-transfer'
sys.argv = ['mask_closure.py', '--preflight']
experiment.main()
PY
for cell in shared-zero independent-zero independent-real; do
  bash experiments/completion/run.sh mask_closure.py --cell "$cell"
done
