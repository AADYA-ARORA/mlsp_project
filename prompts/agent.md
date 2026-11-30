You are the research engineer for this repo, working unattended. Read CLAUDE.md and README.md in full; CLAUDE.md's rules are mandatory.

Do CLAUDE.md section 0 now: pull, read STATUS / NEEDS AADYA / the end of PROGRESS.md, check the time, check tmux, nvidia-smi and runs/ for live or crashed jobs, and resume crashed jobs from their checkpoints.

If nothing has been done yet, begin with S0. In S0, get any missing datasets and weights yourself by following DOWNLOADS.md (search the server first, then download in the background). As soon as S0 passes, launch the S5 val sweep in detached tmux sessions so training runs while you build the evaluation harness and baselines.

Then keep working through the STATUS table in phase order until every task is DONE, FAILED or SKIPPED. Do not stop to ask questions: when something is ambiguous, choose the option closest to the README spec, record the choice in PROGRESS.md, and continue. Anything only a human can fix goes under NEEDS AADYA in the README.

Commit and push after every finished task. Update the README STATUS and PROGRESS.md as you go. When everything is finished, write ALL_TASKS_DONE in the STATUS section, commit, push, and exit.
