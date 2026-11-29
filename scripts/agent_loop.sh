#!/usr/bin/env bash
# Keeps Claude Code working on this repo: whenever a session ends or crashes,
# a new one starts with prompts/agent.md and picks up from the README + PROGRESS.md.
#
# Run it inside tmux so it survives SSH drops:
#   tmux new -s agent "bash scripts/agent_loop.sh"
# Stop it gracefully:   touch STOP        (the current session finishes first)
# Stop it now:          tmux kill-session -t agent
set -u
cd "$(dirname "$0")/.."
mkdir -p agent_logs

MODEL="${MODEL:-opus}"                  # Opus for planning and debugging quality
PERM_MODE="${PERM_MODE:-auto}"          # 'auto' = no prompts, risky actions screened; fallback: bypassPermissions
MAX_TURNS="${MAX_TURNS:-300}"           # ends long sessions so a fresh one restarts with clean context

fails=0
while true; do
  if [ -f STOP ]; then echo "$(date) STOP file found, exiting." | tee -a agent_logs/loop.log; break; fi
  if grep -q "ALL_TASKS_DONE" README.md; then echo "$(date) all tasks done, exiting." | tee -a agent_logs/loop.log; break; fi

  git pull --rebase -q || true
  ts=$(date +%Y%m%d_%H%M%S)
  start=$(date +%s)
  echo "$(date) starting session $ts" | tee -a agent_logs/loop.log

  claude -p "$(cat prompts/agent.md)" \
    --model "$MODEL" \
    --permission-mode "$PERM_MODE" \
    --max-turns "$MAX_TURNS" \
    --output-format stream-json --verbose \
    > "agent_logs/session_$ts.jsonl" 2>&1
  code=$?

  dur=$(( $(date +%s) - start ))
  echo "$(date) session $ts ended (exit $code) after ${dur}s" | tee -a agent_logs/loop.log

  # Quick exits usually mean rate limits, auth or network trouble: back off.
  if [ "$dur" -lt 120 ]; then fails=$((fails + 1)); else fails=0; fi
  if   [ "$fails" -eq 0 ]; then wait_s=30
  elif [ "$fails" -lt 6 ]; then wait_s=$(( 60 * fails * fails ))
  else wait_s=1800; fi
  echo "$(date) next session in ${wait_s}s (quick failures: $fails)" | tee -a agent_logs/loop.log
  sleep "$wait_s"
done
