#!/usr/bin/env bash
# One explicit fresh destination; no historical comparison or hidden data setup.
set -euo pipefail
if [[ $# -ne 1 ]]; then
    printf 'Usage: bash experiments/reproduce/run.sh NEW_OUTPUT_DIRECTORY\n' >&2
    exit 2
fi
cd -- "$(dirname -- "$0")/../.."
output=$1
if [[ -e "$output" || -L "$output" ]]; then
    printf 'Refusing existing output: %s\n' "$output" >&2
    exit 2
fi
mkdir -p -- "$(dirname -- "$output")"
mkdir -- "$output"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python -u experiments/reproduce/prepare.py --out "$output/data"
.venv/bin/python -u experiments/reproduce/normal.py --data "$output/data" --out "$output/run"
