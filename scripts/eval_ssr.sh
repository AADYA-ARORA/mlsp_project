#!/usr/bin/env bash
# R15 (extra): StableShadowRemoval (B4, pretrained, mask-free) on our synthetic test, hard test and CULane.
# Usage: CUDA_VISIBLE_DEVICES=<g> bash scripts/eval_ssr.sh <tag> <checkpoint dir> [culane]
#   e.g. bash scripts/eval_ssr.sh B4istd /mnt/store/aarora24/mlsp_shadow/bench/ssr/ckpt/istd_plus culane
# Image quality -> results/image_quality.csv, YOLOP -> results/yolop.csv, CULane -> results/culane_f1.csv
# (same harness and rows as B0-B3). Outputs kept in runs/outputs/<tag>_s0/ for YOLOP and figures.
set -euo pipefail
cd "$(dirname "$0")/.."
PYS=${PYS:-/mnt/store/aarora24/mlsp_shadow/venv_ssr/bin/python}   # authors' diffusers fork
PY=${PY:-/mnt/store/aarora24/mlsp_shadow/venv/bin/python}
TAG=$1; CK=$2; CUL=${3:-}
for sp in test test_hard; do
  S=data/raw/osr_synth/$sp
  "$PYS" -m eval.run_synth --method B4 --ckpt "$CK" --tag "$TAG" --seed 0 --split $sp --save_outputs
  "$PY" -m eval.run_yolop --stems data/splits/test.txt --images "runs/outputs/${TAG}_s0/$sp" --masks $S/mask \
    --method "${TAG}_s0" --split synth_$sp
done
if [ "$CUL" = culane ]; then
  for sp in shadow normal; do
    "$PYS" -m eval.culane_apply --list data/splits/culane_${sp}_300.txt --method B4 --ckpt "$CK" --tag "${TAG}_s0"
    "$PY" -m eval.run_culane --list data/splits/culane_${sp}_300.txt --split ${sp}_300 --method "${TAG}_s0" \
      --img_root "runs/culane_out/${TAG}_s0" --img_ext png
  done
fi
