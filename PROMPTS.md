# Running the agent

## One-time setup on the lab server

```bash
git clone https://github.com/AADYA-ARORA/mlsp_project.git && cd mlsp_project

# 1. Commits show up as you (use the email GitHub lists under Settings → Emails)
git config user.name  "Aadya Arora"
git config user.email "<your GitHub email or ID+AADYA-ARORA@users.noreply.github.com>"

# 2. Check that pushing works from this machine
git commit --allow-empty -m "server push test" && git push

# 3. Optional: turn off Claude attribution in every repo you use, not just this one
mkdir -p ~/.claude && echo '{"attribution":{"commit":"","pr":"","sessionUrl":false}}' > ~/.claude/settings.json
#    (if ~/.claude/settings.json already exists, add the "attribution" key by hand instead)

# 4. Open Claude Code once interactively to log in and trust the folder, then exit
claude
```

## Start the unattended run (crash-proof)

```bash
tmux new -s agent "bash scripts/agent_loop.sh"
# detach: Ctrl-b d    |  look again: tmux attach -t agent
```

The loop restarts Claude Code whenever it exits or crashes. Each new session reads the README + PROGRESS.md and carries on. If `auto` permission mode isn't available on your account, start it with `PERM_MODE=bypassPermissions bash scripts/agent_loop.sh` instead.

- **Stop after the current session:** `touch STOP` (delete the file to allow restarts again)
- **Stop right now:** `tmux kill-session -t agent` (training jobs in their own tmux sessions keep running)
- **Logs:** `agent_logs/loop.log` and one `session_*.jsonl` per session

## Prompts you type yourself (in an interactive `claude` session in the repo)

**Quick status (doesn't disturb anything):**
> Read README.md STATUS, the end of PROGRESS.md, `tmux ls` and `nvidia-smi`. Give me a 5-line status: done tasks, what is running and its ETA, FAILED/SKIPPED tasks and why, NEEDS AADYA items, and the headline numbers so far. Don't start, stop or change anything.

**Results sanity review (run Tue night and Thu evening):**
> Act as a skeptical reviewer. Using only results/*.csv, PROGRESS.md and the code, check: are all methods using the same masks and test images, are A1/A2/A3 tuned equally, are any numbers suspicious (too good, identical across seeds, B0 not matching 19.3 dB inside shadows), and do the README tables match the CSVs? List problems with file and line. Don't change anything.

**Slide-kit request (Fri morning):**
> Read results/SLIDES_KIT.md and the README results. Give me a 10-minute, 4-speaker slide outline (about 2.5 min each): slide titles, the figure for each slide, 2–3 numbers per slide, and the one-sentence takeaway. Then list 8 likely Q&A questions with short answers backed by our numbers.
