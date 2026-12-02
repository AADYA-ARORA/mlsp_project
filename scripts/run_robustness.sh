#!/usr/bin/env bash
# S11: evaluate one method under every mask perturbation on the synthetic test set.
# Usage: CUDA_VISIBLE_DEVICES=<gpu> bash scripts/run_robustness.sh <tag> <seed> <method> [ckpt]
cd "$(dirname "$0")/.."
PY=${PY:-/mnt/store/aarora24/mlsp_shadow/venv/bin/python}
TAG=$1; SEED=$2; METHOD=$3; CKPT=${4:-}
EXTRA=(); [ -n "$CKPT" ] && EXTRA=(--ckpt "$CKPT")
DEV=cuda; [ "$METHOD" = B1 ] && DEV=cpu
for mode in erode3 erode7 erode15 dilate3 dilate7 dilate15 noisy estimated; do
  "$PY" -m eval.run_synth --method "$METHOD" "${EXTRA[@]}" --tag "$TAG" --seed "$SEED" --split test --mask_mode $mode --device $DEV
done
