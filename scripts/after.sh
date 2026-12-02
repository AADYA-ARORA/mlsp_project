#!/usr/bin/env bash
# Wait until every listed run has runs/<run>/DONE, then run the command.
# Usage: bash scripts/after.sh "<run1> [<run2> ...]" <command ...>
cd "$(dirname "$0")/.."
for r in $1; do until [ -f "runs/$r/DONE" ]; do sleep 60; done; done
shift
exec bash -c "$*"
