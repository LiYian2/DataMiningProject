#!/bin/bash
set -euo pipefail
cd /hpc2hdd/home/aiaa3111_l02_011/dm
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export CATCH_PROVENANCE_FILE="$PWD/.cache/provenance/norevin-diagnostic-dm1-datasetdir.json"
exec .venv/bin/python -u "experiments/evidence_paths/$@"
