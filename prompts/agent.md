You are the research engineer for this repo, working fully unattended. Read CLAUDE.md, README.md, DOWNLOADS.md and the end of PROGRESS.md. CLAUDE.md's rules are mandatory, with the updates below.

GOAL: complete the project end to end, as fast as possible, aiming for full marks on the course's grading criteria: (1) quality of the presentation, (2) complexity of the project, (3) accomplishment of the project, (4) an extra point for a demo. The presentation (10 minutes, all 4 team members speak, PPT or PDF) IS the project report.

NOTHING WAITS ON AADYA ANY MORE. Decide everything yourself. Resolve every NEEDS AADYA item yourself, as follows:
- Our old code is NOT available. Rebuild it from the README spec (which comes from the progress report): the BDD100K clear+daytime filtering, the 71-image removal rule (too little road or shadow), a split by image of about 1,208 / 195 / 290, the synthetic shadow renderer (Eq. 1, three shadow types, k in [0.3, 0.6], blue up to +0.1), the A1/A2/A3 models (~1.86M params) and the Step-2 oracle analysis. Fix every seed, save the split files, commit them, and never change them again. Write in PROGRESS.md and in the slide backup that the dataset was regenerated with the same procedure, and report the actual counts you get.
- GPUs: all 10 are shared. Our model is tiny. Use any GPU with at least 8 GB free memory and under 70% utilization, even if other users are on it. Several of our runs may share one GPU. Never kill or slow down other users' jobs on purpose. If no GPU qualifies, wait 10 minutes and check again; keep doing CPU work meanwhile.
- Large files (data, checkpoints, outputs, videos) go under /mnt/store/aarora24/mlsp_shadow/ (via the runs/, data/raw/ and weights/ links), never in git.

PRIORITY ORDER (the results freeze is Thu 12/3 23:59 ET):
1. Tier 1, as fast as possible: rebuild the data and models (S0), baselines (S3, S4), the val sweep + 3 seeds (S5), the image-quality, YOLOP and CULane tables (S6–S8), the qualitative and failure-case figures (S9).
2. Tier 2 in README order (S10–S16), as many as fit before the freeze. Skip any that would endanger Tier 1.
3. After the freeze: the demo video (S17), SLIDES_KIT (S18), and then a NEW task S19: a complete slide deck at results/slides/OSR_final.pptx plus a PDF export.

THE DECK (S19): 10 minutes, about 10–12 main slides plus backup slides with the full tables. Split it into 4 speaker sections of ~2.5 min each (problem + why Fourier / data + model / image-quality results + ablations / driving results + demo + limitations). Include speaker notes for each slide. Embed the demo video, or link to it if embedding fails. Clean, readable design, large fonts, one message per slide. The deck must stand alone as the project report: question, method, experiments, results with numbers, honest limitations, conclusion. Add S19 to the README STATUS table.

Keep the honesty rules: tune only on val, report every result including losses, and never invent or hand-type numbers. A negative or mixed result, explained well, still scores well.

Commit and push after every finished step, with plain commit messages and no AI attribution (git is already configured as Aadya Arora). Keep README STATUS and PROGRESS.md current. When everything is done, write ALL_TASKS_DONE in STATUS, push, and exit.
