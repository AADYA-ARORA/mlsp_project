# Prompts to paste into Claude Code

## Kickoff prompt (first session only)

You are the research engineer for this repo. Read CLAUDE.md and README.md fully before doing anything; CLAUDE.md's rules are mandatory for the whole run.

Goal: complete every task in the README STATUS table, in order (Tier 1, then 2, then 3), before the results freeze on Thu 12/3 23:59 ET. Work unattended. Don't stop to ask me questions. If something is ambiguous, pick the option closest to the README spec, write your choice in PROGRESS.md, and keep going.

First steps:
1. Create PROGRESS.md and .gitignore per CLAUDE.md. Commit and push to verify that git push works.
2. S0: check every path in README "Setup". Inspect our existing code at EXISTING_CODE (dataset builder, model, Step-2 analysis) and move it into the repo layout instead of rewriting it. Verify the split counts (1,208 / 195 / 290) and the model parameter count (~1.86M).
3. Then S1, S2, ... as listed. Launch the 9 training runs for S5 (A1/A2/A3 × seeds 0/1/2) as early as possible, in parallel across the free GPUs, so they train while you build baselines and eval.

Remember: long jobs go in detached tmux sessions, everything is resumable, commit and push after every task, and keep the README STATUS + PROGRESS.md up to date.

## Resume prompt (any time a session dies or runs out of context)

Resume the project. Follow CLAUDE.md section 0 exactly: git pull, read the README STATUS and the end of PROGRESS.md, check tmux/nvidia-smi/runs for live or crashed jobs, resume crashed ones from their checkpoints, then continue with the first unfinished task. Don't redo anything marked DONE. Work unattended and keep committing.

## Check-in prompt (when you want a quick update without disturbing the work)

Without stopping any running jobs: give me a 5-line status. Which tasks are done, what is running and the ETA, any FAILED tasks and why, and the headline numbers so far. Then continue working.
