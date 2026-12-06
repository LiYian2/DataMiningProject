#!/usr/bin/env bash
# One explicit stage at a time; this script never waits then silently opens tests.
set -euo pipefail
stage=${1:?stage required}; package=${2:?fresh package path required}
shift 2
python_path=${GDN_PYTHON:-.venv/bin/python}
exec "$python_path" -B -m experiments.optional20261118.gdn_control "$stage" --package "$package" "$@"
