# Progress log (append-only)

## 2026-11-29 18:00 ET — setup
Repo created with README spec, CLAUDE.md rules, PROMPTS.md. No code yet.

## 2026-11-29 18:20 ET — plan
Full game plan (S0–S18, phases 0–4), agent rules, auto-restart loop, attribution off.

## 2026-11-29 18:55 ET — S0
Checked the README Setup block: every path is still a `<path>` placeholder. Searched /data/aarora24 and /mnt/store/aarora24 (depth 6–7) for BDD100K, CULane, YOLOP, UFLDv2, ShadowFormer and our existing code: nothing found. So I could not move the existing code into the repo or verify the 1,208/195/290 split or the ~1.86M param count. I did NOT rewrite the dataset builder or re-split, since the split and rendering seeds are fixed.
Other blockers: `git push` fails (no HTTPS credentials: "could not read Username"); /data is 100% full (1.5 GB free); no CONDA_ENV. GPUs with < 2 GB used: 6, 9.
S0 -> SKIPPED (missing inputs), all listed under NEEDS AADYA. S5 training can't launch without the data and existing model code.

## 2026-11-29 18:55 ET — S1 (partial)
Wrote the data-independent part of the eval harness:
- eval/image_metrics.py: PSNR (peak 1, capped at 100 dB), SSIM (Gaussian sigma 1.5, 11x11, SSIM map averaged over the region), RMSE (0–255); all / in / out regions.
- eval/det_metrics.py: box IoU, shadow fraction, greedy matching, missed-in-shadow, phantom count, VOC all-point AP@0.5, drivable mIoU (2-class confusion matrix over the set).
- eval/lane_metrics.py: Python port of the CULane F1 (spline interpolation, 30-px lanes, Hungarian matching, IoU >= 0.5). Still to be checked against the official C++ evaluator in S2.
- eval/bootstrap.py: paired bootstrap over images (1,000 resamples, 95% CI of the mean difference).
- tests/test_metrics.py: 15 unittest cases (identical images hit the PSNR cap, in/out regions partition the image, a hand-made box example for phantom/missed, AP, mIoU, lane TP/FP/FN, bootstrap CI). All pass.
Choices made (closest to the spec, fixed before any results): the soft mask is binarised at M >= 0.5 for in/out regions and box shadow fractions. RMSE is on the 0–255 RGB scale. If the progress report's 19.3 dB used a different threshold, change MASK_THRESHOLD in S2 *before* computing method numbers.
Remaining in S1: YOLOP and UFLDv2 inference wrappers (need weights + data).
Command: `/data/aarora24/miniconda3/envs/hdt2v_feat/bin/python -m unittest discover -s tests -v`

## 2026-11-29 19:00 ET — storage
Aadya approved using /mnt/store. Created /mnt/store/aarora24/mlsp_shadow/{runs,data_raw,weights} and symlinked runs/, data/raw/ and weights/ into the repo. Added the bare symlink names to .gitignore, since `runs/` only matches directories, not symlinks. Write test passed. 37 TB free.
