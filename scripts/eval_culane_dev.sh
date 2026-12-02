#!/usr/bin/env bash
# CULane *dev* evaluation (round 2, R3 mask/model selection; never the 300-frame test lists):
# data/splits/culane_{shadow,normal}_dev.txt = the 630 official shadow-split frames not in culane_shadow_300
# and 300 normal-split frames not in culane_normal_300 (seed 301).
# Usage: CUDA_VISIBLE_DEVICES=<g> bash scripts/eval_culane_dev.sh <tag> <mask> <method> [ckpt|beta]
#   e.g. bash scripts/eval_culane_dev.sh A2c_silt silt ckpt runs/R1_A2_50k_lr4e-4_s0/last.pt
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/mnt/store/aarora24/mlsp_shadow/venv/bin/python}
TAG=$1; MASK=$2; METHOD=$3; EXTRA=${4:-}
ARGS=(--method "$METHOD" --mask "$MASK")
if [ "$METHOD" = ckpt ]; then ARGS+=(--ckpt "$EXTRA"); elif [ "$METHOD" = B2 ]; then ARGS+=(--beta "$EXTRA"); fi
for sp in shadow normal; do
  "$PY" -m eval.culane_apply --list data/splits/culane_${sp}_dev.txt "${ARGS[@]}" --tag "dev_${TAG}"
  "$PY" -m eval.run_culane --list data/splits/culane_${sp}_dev.txt --split ${sp}_dev --method "dev_${TAG}" \
    --img_root "runs/culane_out/dev_${TAG}" --img_ext png
  rm -rf "runs/culane_out/dev_${TAG}"
done
