#!/usr/bin/env bash
# Round-2 final test evaluation of one method (R8; only after results/final_selection.md is committed):
# synthetic test + hard test (image quality, YOLOP), CULane shadow_300 / normal_300 with mask $MASK
# (est | silt | det:<run>; joint models use their own mask), and the controlled CULane test.
# Usage: CUDA_VISIBLE_DEVICES=<g> MASK=est bash scripts/eval_final.sh <tag> <seed> <method> [ckpt|beta]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/mnt/store/aarora24/mlsp_shadow/venv/bin/python}
TAG=$1; SEED=$2; METHOD=$3; EXTRA=${4:-}; MASK=${MASK:-est}
ARGS=(--method "$METHOD")
if [ "$METHOD" = ckpt ]; then ARGS+=(--ckpt "$EXTRA"); elif [ "$METHOD" = B2 ]; then ARGS+=(--beta "$EXTRA"); fi
for sp in test test_hard; do
  S=data/raw/osr_synth/$sp
  ystem=data/splits/test.txt
  "$PY" -m eval.run_synth "${ARGS[@]}" --tag "$TAG" --seed "$SEED" --split $sp --save_outputs
  "$PY" -m eval.run_yolop --stems $ystem --images "runs/outputs/${TAG}_s${SEED}/$sp" --masks $S/mask \
    --method "${TAG}_s${SEED}" --split synth_$sp
done
CT="${TAG}_s${SEED}"; [ "$MASK" != est ] && CT="${TAG}_${MASK//:/_}_s${SEED}"
for sp in shadow normal; do
  "$PY" -m eval.culane_apply --list data/splits/culane_${sp}_300.txt "${ARGS[@]}" --mask "$MASK" --tag "$CT"
  "$PY" -m eval.run_culane --list data/splits/culane_${sp}_300.txt --split ${sp}_300 --method "$CT" \
    --img_root "runs/culane_out/$CT" --img_ext png
done
bash scripts/eval_culane_synth.sh "$TAG" "$SEED" "$METHOD" "$EXTRA"
