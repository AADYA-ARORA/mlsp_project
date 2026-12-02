# Rules for the agent working in this repo

You are running unattended on a shared lab GPU server, restarted automatically by `scripts/agent_loop.sh` whenever you exit or crash. Every session starts with no memory. **Work so that a fresh session can continue exactly where you stopped, using only the files in this repo.**

## 0. Start of every session (always, first)
1. `git pull --rebase`, then read `README.md` (STATUS + NEEDS AADYA) and the last 60 lines of `PROGRESS.md`.
2. Check the time: `TZ=America/New_York date`. After **Thu 12/3 23:59 ET**, do only Phase 4 work (figures, demo video, SLIDES_KIT, README cleanup).
3. Check what is running: `tmux ls`, `nvidia-smi`, `ls runs/*/RUNNING runs/*/DONE 2>/dev/null`.
4. **Never relaunch a job whose tmux session is alive.** If a run has `RUNNING` but no live tmux session, it crashed: resume it from `last.pt`.
5. Continue with the first unfinished task in STATUS, in phase order. If you're blocked on one, move to the next that can start.

## 1. Long jobs never run in the foreground
- Anything longer than ~2 minutes runs detached:
  `tmux new-session -d -s <run_name> "bash scripts/train.sh <config> 2>&1 | tee -a runs/<run_name>/log.txt"`
- Then poll with short commands (`tail -n 20 ...`, `nvidia-smi`), sleeping at most 5 minutes between checks. While jobs run, do other useful work.
- Never run a command that can hang waiting for input. Use `-y` flags and `timeout` for downloads.

## 2. Every job is resumable and idempotent
- Training saves `runs/<name>/last.pt` (model, optimizer, scheduler, step, RNG states) every 500 iterations and at the end, atomically (write `.tmp`, then `os.replace`). On start it loads `last.pt` if present.
- The launcher writes `runs/<name>/RUNNING` at start; a finished job deletes it and writes `runs/<name>/DONE` + `results/<name>.json`. Launchers **skip** runs that have `DONE`.
- Eval scripts skip outputs that already exist and append rows to `results/*.csv` keyed by (method, seed, split), so re-running never duplicates rows.

## 3. Don't crash the GPUs (shared server)
- Before launching, check `nvidia-smi`. Use any GPU with at least 8 GB free and under 70% utilization (sharing with other users is fine; our model is small); always set `CUDA_VISIBLE_DEVICES`. Never kill or touch other users' processes.
- **Smoke test** every new script/config first (50 iterations, or 10 images).
- CUDA OOM: halve the batch, keep the effective batch with gradient accumulation, log it, retry.
- Check `df -h` before large outputs. Keep only `last.pt` + `best.pt` per run. Output images for eval go under `runs/` (not git) and are deleted once their metrics are saved, except those used for figures.
- `num_workers` ≤ 8. No unbounded RAM caches.

## 4. Fail fast, don't loop
- If the same thing fails **twice for the same reason**, mark the task `FAILED (reason)`, write what you tried in PROGRESS.md, and move on. Don't spend more than ~45 minutes stuck on one problem.
- Missing data/weights: first try to get them yourself as described in DOWNLOADS.md. Ones you still can't get: mark `SKIPPED (missing X)`, add a line under **NEEDS AADYA** in the README, and continue. **Never wait for a human.** Prefer a documented workaround over SKIPPED.

## 5. Git
- Commits must look like Aadya's own work. **Never add `Co-Authored-By`, "Generated with Claude Code", session links, or any AI attribution** to commit messages, code comments, the README or results. Don't change `git config` (user.name / user.email are already set).
- Commit and push after every finished task, every new script, and at least every 45 minutes: `git add -A && git commit -m "<short, plain description>" && git push`. If a push is rejected, `git pull --rebase` and push again.
- **Never commit** data, images, checkpoints, logs or large files (see `.gitignore`). Run `git status` before committing; nothing over 20 MB, except the final demo video under `results/demo/` (≤ 50 MB).
- Never `git push --force`, never rewrite history, never `git reset --hard`.

## 6. Keep the README and PROGRESS log true
- When a task changes state, update its STATUS row and the "Last updated" timestamp (ET).
- Append to `PROGRESS.md` (never rewrite it): `## YYYY-MM-DD HH:MM ET — <task id>`, then what you did, the key numbers, problems, and the exact command.
- Generate the README RESULTS tables with `scripts/make_tables.py` from `results/*.csv`. **Never type numbers by hand.**
- Keep "How to run" current with the exact commands.

## 7. Scientific honesty
- Once created and committed, the split, test set, CULane lists and rendering seeds are fixed. Tune only on val. Never look at test numbers to choose a hyperparameter.
- All methods get the same mask. A1/A2/A3 get the same tuning budget and iterations, and similar parameter counts (log them).
- Report every result, including ones where our model loses. Don't change metric definitions after seeing results.
- If a sanity check fails, say so in PROGRESS.md and NEEDS AADYA; don't hide it.

## 8. Never do
- `rm -rf` outside `runs/` and `/tmp`; deleting datasets, split files or other runs' checkpoints.
- `sudo`, system package installs, or changes outside this repo except the project's conda/venv environment.
- New experiments after the results freeze.
