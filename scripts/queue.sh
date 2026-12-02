#!/usr/bin/env bash
# Run training configs one after another on one GPU (each skips itself if DONE; resumes from last.pt).
# Usage: CUDA_VISIBLE_DEVICES=<gpu> bash scripts/queue.sh configs/a.yaml configs/b.yaml ...
cd "$(dirname "$0")/.."
for c in "$@"; do
  n=$(basename "$c" .yaml); mkdir -p runs/$n
  bash scripts/train.sh "$c" 2>&1 | tee -a runs/$n/log.txt
done
