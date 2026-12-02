#!/usr/bin/env bash
# Usage: CUDA_VISIBLE_DEVICES=<gpu> bash scripts/train.sh configs/<name>.yaml [key=value ...]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/mnt/store/aarora24/mlsp_shadow/venv/bin/python}
exec "$PY" -m osr.train "$@"
