#!/usr/bin/env bash
# Full test evaluation of one method: image quality (synthetic test), YOLOP (synthetic test), CULane F1.
# Usage: CUDA_VISIBLE_DEVICES=<gpu> bash scripts/eval_method.sh <tag> <seed> <method> [ckpt|beta]
#   e.g. bash scripts/eval_method.sh A3 0 ckpt runs/A3_lr2e-4_s0/last.pt
#        bash scripts/eval_method.sh B2 0 B2 0.01
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/mnt/store/aarora24/mlsp_shadow/venv/bin/python}
TAG=$1; SEED=$2; METHOD=$3; EXTRA=${4:-}
ARGS=(--method "$METHOD")
if [ "$METHOD" = ckpt ]; then ARGS+=(--ckpt "$EXTRA"); elif [ "$METHOD" = B2 ]; then ARGS+=(--beta "$EXTRA"); fi
S=data/raw/osr_synth/test
"$PY" -m eval.run_synth "${ARGS[@]}" --tag "$TAG" --seed "$SEED" --split test --save_outputs
"$PY" -m eval.run_yolop --stems data/splits/test.txt --images "runs/outputs/${TAG}_s${SEED}/test" --masks $S/mask \
  --method "${TAG}_s${SEED}" --split synth_test
for sp in shadow normal; do
  "$PY" -m eval.culane_apply --list data/splits/culane_${sp}_300.txt "${ARGS[@]}" --tag "${TAG}_s${SEED}"
  "$PY" -m eval.run_culane --list data/splits/culane_${sp}_300.txt --split ${sp}_300 --method "${TAG}_s${SEED}" \
    --img_root "runs/culane_out/${TAG}_s${SEED}" --img_ext png
done
