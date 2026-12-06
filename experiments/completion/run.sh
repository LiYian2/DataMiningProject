#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
exec .venv/bin/python -u "experiments/completion/$@"
