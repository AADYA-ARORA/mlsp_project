#!/usr/bin/env bash
# Round-2 val-only mask-robustness / hard-shadow check for one model (R2-R6 selection).
# Usage: CUDA_VISIBLE_DEVICES=<g> bash scripts/val_robust.sh <tag> <method> [ckpt]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/mnt/store/aarora24/mlsp_shadow/venv/bin/python}
TAG=$1; METHOD=$2; EXTRA=${3:-}
ARGS=(--method "$METHOD" --tag "$TAG" --seed 0)
[ "$METHOD" = ckpt ] && ARGS+=(--ckpt "$EXTRA")
for mm in exact erode7 dilate7 noisy estimated silt; do
  "$PY" -m eval.run_synth "${ARGS[@]}" --split val --mask_mode $mm
done
"$PY" -m eval.run_synth "${ARGS[@]}" --split val_hard
