#!/usr/bin/env bash
# Quick status: crashed runs (RUNNING without a live tmux session), progress of selected runs, disk.
cd "$(dirname "$0")/.."
for d in runs/R*/; do n=$(basename $d)
  if [ -f $d/RUNNING ] && ! tmux has-session -t $n 2>/dev/null && ! tmux has-session -t ${n}_fin 2>/dev/null; then echo "CRASHED $n"; fi; done
for f in ${@:-runs/R2v12c_*50k*/log.txt}; do echo "$(basename $(dirname $f)) $(grep '^step' $f | tail -1 | cut -d' ' -f2) | $(grep '^val step' $f | awk '{print $5}' | tr '\n' ' ')"; done
df -h /data | tail -1 | awk '{print "/data free", $4}'; date +%H:%M
