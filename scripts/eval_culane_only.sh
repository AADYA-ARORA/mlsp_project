#!/usr/bin/env bash
# CULane shadow_300 / normal_300 for one method with mask $MASK (est | silt | det:<run>).
# Usage: CUDA_VISIBLE_DEVICES=<g> MASK=silt bash scripts/eval_culane_only.sh <tag> <seed> <method> [ckpt|beta]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/mnt/store/aarora24/mlsp_shadow/venv/bin/python}
TAG=$1; SEED=$2; METHOD=$3; EXTRA=${4:-}; MASK=${MASK:-est}
ARGS=(--method "$METHOD")
if [ "$METHOD" = ckpt ]; then ARGS+=(--ckpt "$EXTRA"); elif [ "$METHOD" = B2 ]; then ARGS+=(--beta "$EXTRA"); fi
CT="${TAG}_s${SEED}"; [ "$MASK" != est ] && CT="${TAG}_${MASK//:/_}_s${SEED}"
for sp in shadow normal; do
  "$PY" -m eval.culane_apply --list data/splits/culane_${sp}_300.txt "${ARGS[@]}" --mask "$MASK" --tag "$CT"
  "$PY" -m eval.run_culane --list data/splits/culane_${sp}_300.txt --split ${sp}_300 --method "$CT" \
    --img_root "runs/culane_out/$CT" --img_ext png
done
