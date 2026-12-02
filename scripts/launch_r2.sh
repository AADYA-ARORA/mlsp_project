#!/usr/bin/env bash
# Round-2 modification runs at a given budget/lr (seed 0 unless SEEDS is set). Each run gets its own tmux session.
# Usage: GPUS="0 2 6" LR=4.0e-4 IT=20 bash scripts/launch_r2.sh <base-variant> <kind> [<kind> ...]
#   kinds: clip | gain | aug | joint | v2 | v12 | L
cd "$(dirname "$0")/.."
V=$1; shift
read -r -a G <<< "${GPUS:-0}"
IT=${IT:-20}; LR=${LR:-4.0e-4}; SEEDS=${SEEDS:-0}; i=${GI:-0}
VE=$([ "$IT" -ge 50 ] && echo 5000 || echo 2500)
for kind in "$@"; do for s in $SEEDS; do
  case $kind in
    clip)  extra="clip: 1.0\nwarmup: 1000" ;;
    aug)   extra="mask_aug: true" ;;
    joint) extra="joint: true" ;;
    gain)  extra="out_mode: gain" ;;
    v2)    extra="data: v2" ;;
    v12)   extra="data: v1+v2" ;;
    L)     if [ "$V" = A1 ]; then extra="widths: [41, 82, 164, 328]"; else extra="widths: [38, 75, 150, 300]"; fi ;;
    *)     extra="${EXTRA:?}" ;;
  esac
  n=R2${kind}${NT:-}_${V}_${IT}k_lr${LR/.0/}_s$s
  [ -f runs/$n/DONE ] && continue
  [ -f configs/$n.yaml ] && [ "${REUSE:-}" = 1 ] || printf "name: $n\nvariant: $V\nlr: $LR\nseed: $s\niters: ${IT}000\nval_every: $VE\n$extra\n" > configs/$n.yaml
  [ "${NT:-}" = g ] && echo "out_mode: gain" >> configs/$n.yaml
  [ "${NT:-}" = c ] && printf "clip: 1.0\nwarmup: 1000\n" >> configs/$n.yaml
  g=${G[$((i % ${#G[@]}))]}; i=$((i+1)); mkdir -p runs/$n
  tmux has-session -t $n 2>/dev/null && continue
  tmux new-session -d -s $n "CUDA_VISIBLE_DEVICES=$g bash scripts/train.sh configs/$n.yaml 2>&1 | tee -a runs/$n/log.txt"
  echo "$n -> GPU $g"
done; done
