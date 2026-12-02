#!/usr/bin/env bash
# Hard-shadow test (extra setting): baselines B0-B3 (image quality + YOLOP) and the YOLOP references
# (clean images = "original", shadowed input = "shadowed"). Usage: CUDA_VISIBLE_DEVICES=<g> bash scripts/eval_hard_refs.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/mnt/store/aarora24/mlsp_shadow/venv/bin/python}
S=data/raw/osr_synth/test_hard
"$PY" -m eval.run_yolop --stems data/splits/test.txt --images $S/clean --masks $S/mask --method original --split synth_test_hard
"$PY" -m eval.run_yolop --stems data/splits/test.txt --images $S/shadow --masks $S/mask --method shadowed --split synth_test_hard
for m in B0 B1 B3 "B2 0.0"; do
  set -- $m
  extra=(); [ "$1" = B2 ] && extra=(--beta "$2")
  "$PY" -m eval.run_synth --method $1 "${extra[@]}" --tag $1 --seed 0 --split test_hard --save_outputs
  "$PY" -m eval.run_yolop --stems data/splits/test.txt --images runs/outputs/$1_s0/test_hard --masks $S/mask --method $1_s0 --split synth_test_hard
done
