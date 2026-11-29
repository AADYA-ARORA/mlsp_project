# Rules for the agent working in this repo

You are running unattended on a shared lab GPU server. The session can die at any moment (SSH drop, context limit, crash). Work so that **a fresh session can pick up exactly where you stopped, using only the files in this repo.**

## 0. Start of every session (do this first, every time)
1. `git pull`, then read `README.md` (STATUS table) and the last 40 lines of `PROGRESS.md`.
2. Check what is still running: `tmux ls`, `nvidia-smi`, `ls runs/*/DONE runs/*/RUNNING 2>/dev/null`.
3. **Do not relaunch a job whose `RUNNING` file is recent and whose process is alive.** If its process is dead, it crashed: resume it from its last checkpoint.
4. Continue with the first task in STATUS that is not `DONE`/`SKIPPED`, in tier order (Tier 1 before 2 before 3).

## 1. Never block the session on long jobs
- Anything longer than ~2 minutes runs **detached**, never in the foreground:
  `tmux new-session -d -s <run_name> "bash scripts/train.sh <config> 2>&1 | tee runs/<run_name>/log.txt"`
- Then poll with short commands (`tail -n 20 runs/<run_name>/log.txt`, `nvidia-smi`), sleeping no more than 5 minutes between checks. While jobs run, do other useful work (eval code, baselines, README).

## 2. Every job must be resumable and idempotent
- Training saves `runs/<name>/last.pt` (model + optimizer + scheduler + step + RNG) **every 500 iterations** and at the end, written atomically (save to `.tmp`, then `os.replace`).
- On start, a training script loads `last.pt` if it exists and continues from that step.
- A finished job writes `runs/<name>/DONE` plus `results/<name>.json`. Launchers **skip** any run that has `DONE`.
- Eval scripts likewise skip outputs that already exist, and write CSV rows to `results/`.

## 3. Don't crash the GPUs (shared server)
- Before launching, check `nvidia-smi`. Use only GPUs with < 2 GB used, and set `CUDA_VISIBLE_DEVICES` explicitly. Never touch other users' processes.
- **Smoke test first:** every new script/config runs for 50 iterations (or 10 images) before the full run.
- On a CUDA OOM: halve the batch size (and keep the effective batch the same with gradient accumulation), log it in PROGRESS.md, retry.
- Check `df -h` before writing large outputs. Keep at most `last.pt` + `best.pt` per run.
- Use a `num_workers` ≤ 8 and set `pin_memory=True`; no unbounded caches in RAM.

## 4. Fail fast, don't loop
- If the same job fails **twice** for the same reason, mark it `FAILED (reason)` in STATUS, write what you tried in PROGRESS.md, and move on to the next task. Don't spend more than ~45 minutes stuck on one problem.
- If a required file/path/weight is missing and can't be downloaded, mark the task `SKIPPED (missing X)` and continue.

## 5. Git: commit small and often
- Commit and push **after every finished task, every new script, and at least every 45 minutes** of work: `git add -A && git commit -m "<what>" && git push`.
- **Never commit** data, images, checkpoints, or large files. `.gitignore` must cover `runs/`, `data/raw/`, `*.pt`, `*.pth`, `*.ckpt`, `*.jpg`, `*.png` (except `results/figures/`), `*.mp4` (except `results/demo/`). Check `git status` before each commit; any file > 20 MB must not be added.
- Never `git push --force`, never rewrite history, never `git reset --hard` over uncommitted work.

## 6. Keep the README and PROGRESS log true
- After each task changes state, update its row in the README STATUS table and the "Last updated" timestamp.
- Append to `PROGRESS.md` (never rewrite it): `## YYYY-MM-DD HH:MM ET — <task id>`, then what you did, the result numbers, problems, and the exact command used.
- Regenerate the README RESULTS tables from `results/*.csv` with a script (`scripts/make_tables.py`). **Never type numbers by hand.**
- Fill in "How to run" with exact commands as they become final.

## 7. Scientific honesty
- The data split, test set and shadow-rendering seeds are fixed. Never tune anything on the test set; tune on val only.
- All methods get the same mask. Learned variants get the same iterations and similar parameter counts (print and log the counts).
- Report every result, including ones where our model loses. Don't change metric definitions after seeing results.
- Report learned models as mean ± std over 3 seeds.

## 8. Things you must not do
- No `rm -rf` outside `runs/` and `/tmp`. Never delete datasets, the split files, or another run's checkpoints.
- No `sudo`, no system package installs, no changes outside this repo except a conda/venv environment.
- Don't start new experiments after the results freeze (Thu 12/3, 23:59 ET). After that: figures, the demo video, README cleanup.
