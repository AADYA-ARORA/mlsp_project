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

## 2026-11-29 19:45 ET — S0 downloads
Followed DOWNLOADS.md. Step 1: `find /data /mnt /export /home -maxdepth 5 -type d (bdd100k|culane)` hit its 180 s timeout with no matches (the /mnt NFS is huge). Earlier targeted searches of /data/aarora24 and /mnt/store/aarora24 also found nothing, so everything is downloaded.
Project env: venv at /mnt/store/aarora24/mlsp_shadow/venv (--system-site-packages on conda env hdt2v_feat: python 3.10, torch 2.4.1+cu121) + gdown 6.5.2, pandas, pytest, huggingface_hub. pip cache and HF_HOME are on /mnt/store.
Sources and checks (download logs in runs/_dl/):
- YOLOP: `git clone --depth 1 https://github.com/hustvl/YOLOP` -> weights/YOLOP; weights/YOLOP/weights/End-to-end.pth ships in the repo. torch.load OK, 7.96M params (paper: 7.9M).
- UFLDv2: `git clone --depth 1 https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2` -> weights/Ultra-Fast-Lane-Detection-v2. CULane **ResNet-34** model (README: F1 76.0) from Google Drive id 1AjnvAD3qmqt_dGPveZJsLZ1bOyWv62Yj -> weights/culane_res34.pth (866 MB; torch.load OK, key 'model', 224 tensors).
- ShadowFormer: `git clone --depth 1 https://github.com/GuoLanqing/ShadowFormer` -> weights/ShadowFormer. **ISTD+** model from Google Drive id 10pBsJenoWGriZ9kjWOcE4l4Kzg-F1TFd -> weights/shadowformer_istdplus.pth (137 MB; torch.load OK, 11.43M params).
- CULane: official Google Drive folder 1mSLgwVTiaUMAb4AVOWwlCD5JcWdrwpvu (linked from https://xingangpan.github.io/projects/CULane.html). Fetching list.tar.gz, annotations_new.tar.gz, driver_37_30frame, driver_100_30frame, driver_193_90frame (test only; training sets skipped). Each archive passes `gzip -t` before it's marked .ok. list.tar.gz: test.txt has 34,680 images (driver_100: 17,702, driver_193: 13,621, driver_37: 3,357).
  **Spec note:** in this list release the shadow split is `list/test_split/test3_shadow.txt` (930 images); `test5` is *arrow*. The README's `test5_shadow.txt` is a typo, so I use test3_shadow.txt. Normal = test0_normal.txt (9,621).
- BDD100K: no server copy; the official portal needs a login. Using the public, non-gated HF mirror `dronefreak/BDD100K` (it says it holds byte-identical files from Berkeley's original bdd100k_images_100k.zip / bdd100k_labels.zip, under the BDD100K data license) for data/images_100k/100k/val + data/labels/100k/val (per-image JSON with weather/timeofday attributes, box2d, drivable poly2d). Drivable masks from `dronefreak/BDD100K-Drivable-Area-Segmentation` data/drivable_maps/labels/val. Acceptance check once downloaded: 10,000 val images, names match labels, and clear+daytime count == 1,764 (README spec).

## 2026-11-29 20:10 ET — S1 (wrappers)
- eval/yolop_wrapper.py: YOLOP End-to-end inference. Preprocessing follows YOLOP's AutoDriveDataset (RGB, letterbox to a 32-multiple, ImageNet norm), not demo.py (which feeds BGR). Fixed operating points: mAP@0.5 uses conf 0.001 / NMS 0.6 (YOLOP test.py); phantom + missed-in-shadow use conf 0.25 / NMS 0.45 (YOLOP demo). Smoke test on weights/YOLOP/test.jpg: 14 vehicles at the operating point, the same at 1280x720 and 640x360 (boxes scale by 0.5), drivable fraction 0.121.
- eval/ufld_wrapper.py: UFLDv2 CULane ResNet-34 inference, mirroring evaluation/eval_wrapper.run_test (row lanes [1,2], col lanes [0,3]); **no TTA** (the repo config has tta=True), the same for every method. Lanes come out in the 1640x590 frame. Stubs data.dali_data (training-only DALI import) instead of installing DALI. Smoke test on 10 driver_37 test0_normal images (CPU): TP/FP/FN 31/2/2, F1 0.939 with eval/lane_metrics.py.
- Added yacs, prefetch_generator, tensorboard, addict, pathspec to the project venv.
- Rule slip: I ran the 3-second YOLOP smoke test with CUDA_VISIBLE_DEVICES=6 in the same command as the nvidia-smi check. GPU 6 had been taken by another user (22 GB used) a few minutes earlier. My process used about 1 GB, exited in seconds and touched nothing else. From now on the GPU check is a separate step before every launch. At 20:05 no GPU had < 2 GB used, so the UFLDv2 test ran on CPU.
- 15 unit tests still pass (now runnable with pytest in the venv).

## 2026-11-29 19:50 ET — correction
The previous entry's header time (20:10) is wrong. It was written at about 19:48 ET. BDD: I briefly started a second source (HF Xing1210/bdd100k, single 5.7 GB images zip) because I misjudged the label download as stalled. It wasn't (about 350 files/min), so I stopped that job and deleted its partial file. All BDD files come from the dronefreak mirrors only.

## 2026-11-29 20:05 ET — S3 (code only)
baselines/classical.py: B0 identity; B1 relighting (linear RGB, per-channel gain = mean of a 3–15 px ring outside the M>=0.5 region / mean inside, applied as I·(1+M(g−1))); B2 FDA-style (shadow bbox crop, a same-size reference patch at the shift with least shadow overlap, swap the centred low-frequency amplitude band of half-size beta·min(h,w), keep the phase, blend with the soft mask; falls back to B1 if no reference box fits). beta to be tuned on val from {0.01, 0.02, 0.05, 0.1, 0.2}.
Toy tests (tests/test_baselines.py): B1 recovers a uniform multiplicative shadow by > 15 dB inside; B2 by > 5 dB; both leave outside pixels unchanged. 20/20 tests pass.
Can't run on real data until the split files / rendered shadows from EXISTING_CODE exist.
data/verify_bdd.py: read-only acceptance check for the BDD mirror (counts, names, clear+daytime == 1,764, images open).

## 2026-11-29 20:15 ET — S4 (code only)
baselines/shadowformer.py: B3 = ShadowFormer ISTD+ release weights (weights/shadowformer_istdplus.pth). The release checkpoint loads strictly only with test.py's defaults: embed_dim 32, win_size 10, linear/leff (11.37M params). Inference as in test.py: RGB [0,1] + binary mask (M>=0.5), reflect pad to a multiple of 80, native resolution (640x360 -> 640x400 padded, then cropped; ISTD+ is 640x480, so no resizing), clamp.
Added timm 0.9.16, einops, kornia, natsort, h5py to the venv.
Smoke test (CPU, YOLOP test.jpg at 640x360 with a blurred box shadow k=(.45,.45,.5) — a toy check, NOT a result): psnr_in B0 19.18 / B1 24.33 / B3 31.41 dB. B3 runs in about 2 s per frame on CPU.

## 2026-11-29 19:54 ET — correction
The two previous entry headers (20:05 S3, 20:15 S4) are wrong; both were written before 19:54 ET. From now on I check `date` before writing each header.

## 2026-11-29 19:55 ET — S0 CULane verified
All 3 test archives extracted cleanly. Every one of the 34,680 images in list/test.txt exists, each with its .lines.txt annotation. Archives kept in data/raw/culane/_archives (space is not a problem on /mnt/store). S2 raw UFLDv2 on test3_shadow (930) running on CPU in tmux s2_culane_raw.

## 2026-11-29 20:11 ET — S2 (CULane reference) + S0 BDD labels
- BDD100K labels: 10,000 val label JSONs from dronefreak/BDD100K; **clear+daytime = 1,764, exactly the spec** (no labels missing attributes). Strong evidence the mirror matches the data our split was built from. Images still downloading (198/10,000 at 20:10).
- UFLDv2 CULane ResNet-34, raw images, full test3_shadow (930 images), no TTA, our Python F1 (30 px, IoU 0.5): TP 2098 / FP 615 / FN 778 -> P 0.773, R 0.729, **F1 75.08**. Published (UFLDv2 paper arXiv:2206.07389 Table VII, ResNet-34, no TTA): shadow **75.3**. Sanity check PASSED (within 0.25 pt), which also supports the Python F1 port.
- Launched the normal split (test0_normal, 9,621 images) on CPU (no GPU < 2 GB): tmux s2_culane_raw_normal. Published normal: 92.5.
- Command: `CUDA_VISIBLE_DEVICES="" $PY -m eval.run_culane --list data/raw/culane/list/test_split/test3_shadow.txt --split shadow_full --method raw --device cpu`

## 2026-11-29 21:17 ET — S0 BDD verified, S2 CULane normal, YOLOP drivable fix
- BDD100K download complete: 10,000 val images, labels and drivable masks (dronefreak mirrors); names all match; 300 random images + masks open (1280x720); clear+daytime = 1,764.
- Drivable-mask encoding: the mirror README says 0 direct / 1 alternative / 2 background, but the *_drivable_id.png files are **0 background, 1 direct, 2 alternative**. Verified on 3 images against the colour PNGs (id0 = black, id1 = red, id2 = blue, 100% agreement). Found because the first 10-image YOLOP smoke test gave drivable mIoU 0.077; after the fix it is 0.914. eval/run_yolop.py now uses GT drivable = id 1 or 2. Drivable masks are named <stem>_drivable_id.png (fixed in verify_bdd.py and run_yolop.py).
- UFLDv2 raw CULane normal (test0_normal, 9,621 images): P 0.929, R 0.923, **F1 92.60** vs published 92.5 (Table VII, ResNet-34, no TTA): PASS.
- Launched YOLOP on the original 1,764 clear+daytime val images (CPU, tmux s2_yolop_ref). This is a reference on the clear+daytime val subset, not our test split, which comes from EXISTING_CODE.

## 2026-11-29 21:24 ET — S2 YOLOP reference
YOLOP End-to-end on the original 1,764 clear+daytime BDD100K val images (CPU): drivable mIoU **91.55** (paper 91.5), vehicle mAP@0.5 **76.84** (paper 76.5), recall at conf 0.25 = 73.4 (not comparable to the paper's 89.2, which is at conf 0.001). PASS. Remaining S2 item: B0 inside-shadow PSNR vs 19.3 dB on our test set needs the rendered test shadows from EXISTING_CODE.

## 2026-11-29 21:24 ET — git
`git push` works now (credentials were added). Pushed the 20 local commits (97e8e82..a8bfd6e).
