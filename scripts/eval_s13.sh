#!/usr/bin/env bash
# S13: CULane with estimated masks minus YOLOP vehicle boxes. Usage: bash scripts/eval_s13.sh <tag> <seed> <method> [ckpt]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/mnt/store/aarora24/mlsp_shadow/venv/bin/python}
TAG=$1; SEED=$2; METHOD=$3; EXTRA=(); [ -n "${4:-}" ] && EXTRA=(--ckpt "$4")
T="${TAG}yx_s${SEED}"
for sp in shadow normal; do
  "$PY" -m eval.culane_apply --list data/splits/culane_${sp}_300.txt --method "$METHOD" "${EXTRA[@]}" --tag "$T" --mask yolo_excl
  "$PY" -m eval.run_culane --list data/splits/culane_${sp}_300.txt --split ${sp}_300 --method "$T" --img_root "runs/culane_out/$T" --img_ext png
done
