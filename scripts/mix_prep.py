"""ISTD+ validation split for Ours-mix (fixed rule, written once before any training).

ISTD+ has no validation set. We hold out whole scenes of its training set (the scene id is the part of the
stem before '-'): every scene whose id is a multiple of 10. The other scenes stay for training.
  BENCH/index/istd_plus_trainsub.jsonl  training images of Ours-mix (ISTD+ part)
  BENCH/index/istd_plus_val.jsonl       validation images (also listed in data/splits/istd_plus_val.txt)
The ISTD+ test set is not touched.

Usage: python scripts/mix_prep.py
"""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from osr.bench import BENCH, records  # noqa: E402


def main():
    recs = records("istd_plus", "train")
    val = [r for r in recs if int(r["stem"].split("-")[0]) % 10 == 0]
    sub = [r for r in recs if int(r["stem"].split("-")[0]) % 10 != 0]
    for name, rr in (("trainsub", sub), ("val", val)):
        p = os.path.join(BENCH, "index", f"istd_plus_{name}.jsonl")
        if os.path.exists(p):
            print("exists, kept:", p)
            continue
        with open(p, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rr)
    lst = os.path.join(ROOT, "data", "splits", "istd_plus_val.txt")
    if not os.path.exists(lst):
        open(lst, "w").writelines(r["stem"] + "\n" for r in val)
    print(f"ISTD+ train {len(recs)} -> trainsub {len(sub)}, val {len(val)} "
          f"({len({r['stem'].split('-')[0] for r in val})} scenes)")


if __name__ == "__main__":
    main()
