#!/usr/bin/env bash
# Controlled CULane test (eval/culane_synth.py): methods get the exact synthetic mask.
# Usage: CUDA_VISIBLE_DEVICES=<gpu> bash scripts/eval_culane_synth.sh <tag> <seed> <method> [ckpt|beta]
#        bash scripts/eval_culane_synth.sh ref   (raw + shadowed rows)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/mnt/store/aarora24/mlsp_shadow/venv/bin/python}
LIST=data/splits/culane_synth_list.txt
if [ "$1" = ref ]; then
  "$PY" -m eval.run_culane --list $LIST --split csynth --method raw
  "$PY" -m eval.run_culane --list $LIST --split csynth --method shadowed --img_root runs/culane_synth/shadow --img_ext png
  exit 0
fi
TAG=$1; SEED=$2; METHOD=$3; EXTRA=${4:-}
ARGS=(--method "$METHOD")
if [ "$METHOD" = ckpt ]; then ARGS+=(--ckpt "$EXTRA"); elif [ "$METHOD" = B2 ]; then ARGS+=(--beta "$EXTRA"); fi
T="csyn_${TAG}_s${SEED}"
"$PY" -m eval.culane_apply --list $LIST "${ARGS[@]}" --tag "$T" --src_root runs/culane_synth/shadow --src_ext png \
  --mask_dir runs/culane_synth/mask
"$PY" -m eval.run_culane --list $LIST --split csynth --method "$T" --img_root "runs/culane_out/$T" --img_ext png
