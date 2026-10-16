#!/bin/bash
#SBATCH --job-name=catch-msl
#SBATCH --partition=i64m1tga800u
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/catch-%j.out
#SBATCH --error=logs/catch-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script from the dm project root}"
dm_root="$PWD"
dataset_name="${1:-MSL}"
detect_mode="${2:-detect_label}"
if [[ "$detect_mode" != detect_label && "$detect_mode" != detect_score ]]; then
    echo "Mode must be detect_label or detect_score" >&2
    exit 2
fi
experiment="scripts/multivariate_detection/$detect_mode/${dataset_name}_script/CATCH.sh"
test -f "CATCH/$experiment"
export PATH="$dm_root/.venv/bin:$PATH"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export MPLBACKEND=Agg
"$dm_root/.venv/bin/python" -c 'import torch; assert torch.cuda.is_available(), "A CUDA GPU is required"; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
cd "$dm_root/CATCH"
bash "$experiment"
