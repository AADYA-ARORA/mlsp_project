# Getting data and weights (part of S0, done by the agent)

Everything goes under the repo's `data/raw/` and `weights/` links (they point to `/mnt/store/aarora24/mlsp_shadow/`). Run every download in a detached tmux session with `wget -c` / `timeout`, and do other S0 work meanwhile. Log the source URL of every file in PROGRESS.md.

## Step 1: look for copies already on the server (fastest)
Labs often have BDD100K and CULane already. Search before downloading, e.g.:
`find /data /mnt /export /home -maxdepth 5 -type d \( -iname "*bdd100k*" -o -iname "*culane*" \) 2>/dev/null`
If found and readable, **symlink** it into `data/raw/` (don't copy, don't modify it).

## Step 2: download what's missing

| Item | Source | Notes |
|------|--------|-------|
| YOLOP weights | `git clone https://github.com/hustvl/YOLOP` → `weights/End-to-end.pth` | Keep the clone in `weights/YOLOP/`; we use its code too |
| UFLDv2 + CULane weights | `git clone https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2`; weight links are in its README | Usually Google Drive → `pip install gdown` in the project env. Prefer the CULane ResNet-34 model, else ResNet-18; log which |
| ShadowFormer + weights | `git clone https://github.com/GuoLanqing/ShadowFormer`; weight links in its README | Prefer ISTD+, else SRD; log which |
| CULane test set | Official page: https://xingangpan.github.io/projects/CULane.html (Google Drive links) | Only need the **test** images (`driver_37_30frame`, `driver_100_30frame`, `driver_193_90frame`), their annotations, and `list` (for `test_split/test5_shadow.txt`, `test0_normal.txt`). Check names against the page. Skip the training sets |
| BDD100K | Official: https://bdd-data.berkeley.edu (needs a login) | See below |

## BDD100K (the hard one)
The official site needs a registered login, which the agent can't do. Try in order:
1. A copy already on the server (Step 1).
2. A public mirror (e.g., on Hugging Face) that contains the **10k val images** (`images/100k/val` or `images/10k/val`, whichever our split files use) and the **val detection + drivable-area labels**. Accept it only if file counts and names match what our split files expect; log the mirror URL.
3. Otherwise: add to NEEDS AADYA "download BDD100K val images + det/drivable val labels from bdd-data.berkeley.edu into data/raw/bdd100k/" and continue with the CULane/UFLDv2 parts of the pipeline.

## Rules
- Verify every download: file counts, that images open, archive integrity. Delete an archive only after it extracts cleanly.
- Google Drive "quota exceeded": retry once after 30 min, then NEEDS AADYA with the exact link.
- Never try to log in to any site, create accounts, or accept licence agreements on Aadya's behalf.
