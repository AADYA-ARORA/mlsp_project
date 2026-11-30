"""Regenerate the README RESULTS tables from results/*.csv (never type numbers by hand).

Each table replaces the text between its "### <title>" heading and the next "###"/"---".
Usage: python scripts/make_tables.py
"""
import csv
import os
import re

ROOT = os.path.join(os.path.dirname(__file__), "..")
README = os.path.join(ROOT, "README.md")


def read(name):
    p = os.path.join(ROOT, "results", name)
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


def culane_table():
    rows = read("culane_f1.csv")
    if not rows:
        return "_pending_"
    order = {"shadow_full": 0, "normal_full": 1, "shadow_300": 2, "normal_300": 3}
    rows.sort(key=lambda r: (order.get(r["split"], 9), r["split"], r["method"]))
    out = ["| Method | Split | Images | Precision | Recall | F1 (%) |", "|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['method']} | {r['split']} | {r['n_images']} | {float(r['precision']):.3f} | "
                   f"{float(r['recall']):.3f} | {100 * float(r['f1']):.2f} |")
    out.append("")
    out.append("UFLDv2 CULane ResNet-34, no TTA, Python CULane F1 (30-px lanes, IoU 0.5). "
               "`*_full` = the complete official category list (S2 reference).")
    return "\n".join(out)


def yolop_table():
    rows = read("yolop.csv")
    if not rows:
        return "_pending_"
    f = lambda v, s=100, d=2: f"{float(v) * s:.{d}f}" if v not in ("", None) else "–"
    out = ["| Method | Split | Images | Drivable mIoU (%) | Vehicle mAP@0.5 (%) | Recall@0.25 (%) | Missed-in-shadow (%) | Phantoms / 100 img |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['method']} | {r['split']} | {r['n_images']} | {f(r['drivable_miou'])} | {f(r['map50'])} | "
                   f"{f(r['recall_op'])} | {f(r['missed_in_shadow_rate'])} | {f(r['phantom_per100'], 1, 1)} |")
    out.append("")
    out.append("YOLOP End-to-end, vehicles = car/bus/truck/train. mAP at conf 0.001 / NMS 0.6; recall, missed and "
               "phantoms at conf 0.25 / NMS 0.45. `val_clearday_1764` = all clear+daytime BDD100K val images (S2 reference).")
    return "\n".join(out)


TABLES = {"YOLOP: synthetic test": yolop_table, "CULane lane F1": culane_table}


def main():
    s = open(README).read()
    for title, fn in TABLES.items():
        pat = re.compile(r"(### " + re.escape(title) + r"\n)(.*?)(\n(?=###|---))", re.S)
        if not pat.search(s):
            raise SystemExit(f"heading not found: {title}")
        s = pat.sub(lambda m: m.group(1) + fn() + "\n" + m.group(3), s, count=1)
    tmp = README + ".tmp"
    open(tmp, "w").write(s)
    os.replace(tmp, README)
    print("README tables updated")


if __name__ == "__main__":
    main()
