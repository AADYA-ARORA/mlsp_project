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


LEARNED = ("A1", "A2", "A3")
ORDER = ["original", "shadowed", "raw", "B0", "B1", "B2", "B3", "A1", "A2", "A3"]


def _rank(m):
    return ORDER.index(m) if m in ORDER else len(ORDER)


def _agg(rows, key, val_fields):
    """Group rows by key(row) -> {group: {field: (mean, std, n)}}."""
    groups = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    out = {}
    for g, rs in groups.items():
        out[g] = {}
        for f in val_fields:
            v = [float(r[f]) for r in rs if r.get(f) not in ("", None)]
            out[g][f] = (sum(v) / len(v), (sum((x - sum(v) / len(v)) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else None, len(v)) if v else None
    return out


def _fmt(t, scale=1.0, d=2):
    if t is None:
        return "–"
    m, sd, n = t
    return f"{m * scale:.{d}f} ± {sd * scale:.{d}f}" if sd is not None else f"{m * scale:.{d}f}"


def _bold_best(lines, col, higher=True):
    """Bold the best mean in column col (0-based, after the method column) of markdown rows."""
    vals = []
    for i, l in enumerate(lines):
        cells = l.strip("|").split("|")
        try:
            vals.append((float(cells[col].strip().split(" ")[0]), i))
        except ValueError:
            pass
    if not vals:
        return lines
    best = max(vals)[0] if higher else min(vals)[0]
    for v, i in vals:
        if v == best:
            cells = lines[i].strip("|").split("|")
            cells[col] = f" **{cells[col].strip()}** "
            lines[i] = "|" + "|".join(cells) + "|"
    return lines


def method_name(tag):
    """'A3_s1' -> 'A3', 'B1' -> 'B1', 'A3w16_s0' -> 'A3w16'."""
    return tag.rsplit("_s", 1)[0] if "_s" in tag and tag.rsplit("_s", 1)[1].isdigit() else tag


def image_table():
    rows = [r for r in read("image_quality.csv") if r["split"] == "test" and r["mask_mode"] == "exact" and r["types"] == "all"]
    rows = [r for r in rows if r["method"] in ORDER]
    if not rows:
        return "_pending_"
    F = ["psnr_in", "psnr_all", "psnr_out", "ssim_in", "rmse_in"]
    agg = _agg(rows, lambda r: r["method"], F)
    out = ["| Method | Seeds | PSNR in (dB) | PSNR all (dB) | PSNR out (dB) | SSIM in | RMSE in (0-255) |", "|---|---|---|---|---|---|---|"]
    body = []
    for m in sorted(agg, key=_rank):
        a = agg[m]
        body.append(f"| {m} | {a['psnr_in'][2]} | {_fmt(a['psnr_in'])} | {_fmt(a['psnr_all'])} | {_fmt(a['psnr_out'])} | "
                    f"{_fmt(a['ssim_in'], 1, 4)} | {_fmt(a['rmse_in'])} |")
    body = _bold_best(body, 2)
    out += body
    out.append("")
    out.append(f"Synthetic test set ({rows[0]['n_images']} images, 640x360), exact masks. Learned models: mean ± std over seeds. "
               "in/out = pixels with mask >= 0.5 / < 0.5.")
    bs = read("bootstrap.csv")
    if bs:
        out += ["", "Paired bootstrap (1,000 resamples over test images; learned models averaged over seeds per image):", "",
                "| Comparison | Metric | Mean difference | 95% CI | Fraction of resamples <= 0 |", "|---|---|---|---|---|"]
        for r in bs:
            dd = 4 if r["metric"].startswith("ssim") else 3
            out.append(f"| {r['a']} − {r['b']} | {r['metric']} | {float(r['mean_diff']):+.{dd}f} | "
                       f"[{float(r['ci_lo']):+.{dd}f}, {float(r['ci_hi']):+.{dd}f}] | {float(r['p_le_0']):.3f} |")
    return "\n".join(out)


def culane_table():
    rows = read("culane_f1.csv")
    if not rows:
        return "_pending_"
    for r in rows:
        r["m"] = method_name(r["method"])
    agg = _agg(rows, lambda r: (r["split"], r["m"]), ["f1", "precision", "recall"])
    n = {(r["split"], r["m"]): r["n_images"] for r in rows}
    order = {"shadow_300": 0, "normal_300": 1, "shadow_full": 2, "normal_full": 3}
    out = ["| Split | Method | Runs | Images | Precision | Recall | F1 (%) | ΔF1 vs raw |", "|---|---|---|---|---|---|---|---|"]
    for k in sorted(agg, key=lambda k: (order.get(k[0], 9), k[0], _rank(k[1]), k[1])):
        a = agg[k]
        raw = agg.get((k[0], "raw"))
        d = f"{100 * (a['f1'][0] - raw['f1'][0]):+.2f}" if raw and k[1] != "raw" else ""
        out.append(f"| {k[0]} | {k[1]} | {a['f1'][2]} | {n[k]} | {_fmt(a['precision'], 1, 3)} | {_fmt(a['recall'], 1, 3)} | "
                   f"{_fmt(a['f1'], 100)} | {d} |")
    out.append("")
    out.append("UFLDv2 CULane ResNet-34, no TTA, Python CULane F1 (30-px lanes, IoU 0.5). Methods use estimated masks "
               "(eval/shadow_mask.py) at half resolution; the correction is upsampled and added to the full frame. "
               "`*_300` = fixed 300-image subsets (seed 300); `*_full` = complete official category lists (S2 reference).")
    return "\n".join(out)


def yolop_table():
    rows = read("yolop.csv")
    if not rows:
        return "_pending_"
    for r in rows:
        r["m"] = method_name(r["method"])
    F = ["drivable_miou", "map50", "recall_op", "missed_in_shadow_rate", "phantom_per100"]
    agg = _agg(rows, lambda r: (r["split"], r["m"]), F)
    n = {(r["split"], r["m"]): r["n_images"] for r in rows}
    out = ["| Split | Method | Runs | Images | Drivable mIoU (%) | Vehicle mAP@0.5 (%) | Recall@0.25 (%) | Missed-in-shadow (%) | Phantoms / 100 img |",
           "|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(agg, key=lambda k: (k[0] != "synth_test", k[0], _rank(k[1]), k[1])):
        a = agg[k]
        out.append(f"| {k[0]} | {k[1]} | {a['map50'][2]} | {n[k]} | {_fmt(a['drivable_miou'], 100)} | {_fmt(a['map50'], 100)} | "
                   f"{_fmt(a['recall_op'], 100)} | {_fmt(a['missed_in_shadow_rate'], 100)} | {_fmt(a['phantom_per100'], 1, 2)} |")
    out.append("")
    out.append("YOLOP End-to-end, vehicles = car/bus/truck/train. mAP at conf 0.001 / NMS 0.6; recall, missed and "
               "phantoms at conf 0.25 / NMS 0.45. `synth_test` = our synthetic test set (original = clean, shadowed = input); "
               "`val_clearday_1764` = all clear+daytime BDD100K val images (S2 reference).")
    return "\n".join(out)


def ablation_table():
    out = []
    orc = read("oracle_windows.csv")
    if orc:
        out += ["**Step-2 oracle (val, inside-shadow PSNR in dB; the oracle knows the clean image):**", "",
                "| Window | Amplitude-only oracle | Phase-only oracle | Per-window gain oracle | Shadowed input |", "|---|---|---|---|---|"]
        for r in orc:
            out.append(f"| {r['window']} | {float(r['amp_in']):.2f} | {float(r['phase_in']):.2f} | {float(r['gain_in']):.2f} | "
                       f"{float(r['shadowed_in']):.2f} |")
        out.append("")
    tr = read("train_runs.csv")
    sweep = [r for r in tr if re.fullmatch(r"A[123]_lr[0-9e.-]+_s0", r["name"])]
    if sweep:
        out += ["**Learning-rate sweep (val, seed 0, 4,800 iterations; the best lr per variant is used for all seeds):**", "",
                "| Variant | Params | lr | Val PSNR in (dB) | Val SSIM in |", "|---|---|---|---|---|"]
        for r in sorted(sweep, key=lambda r: (r["variant"], float(r["lr"]))):
            out.append(f"| {r['variant']} | {int(r['params']):,} | {float(r['lr']):g} | {float(r['val_psnr_in']):.2f} | {float(r['val_ssim_in']):.4f} |")
        out.append("")
    iq = read("image_quality.csv")
    win = [r for r in iq if r["split"] == "test" and r["mask_mode"] == "exact" and r["types"] == "all"
           and (r["method"].startswith("A3w") or r["method"] in ("A3", "A3ov", "A1long", "A2long", "A3long"))]
    if win:
        agg = _agg(win, lambda r: r["method"], ["psnr_in", "psnr_all", "ssim_in"])
        out += ["**Window size, overlapping windows and longer training (synthetic test):**", "",
                "| Model | Seeds | PSNR in (dB) | PSNR all (dB) | SSIM in |", "|---|---|---|---|---|"]
        for m in sorted(agg):
            a = agg[m]
            out.append(f"| {m} | {a['psnr_in'][2]} | {_fmt(a['psnr_in'])} | {_fmt(a['psnr_all'])} | {_fmt(a['ssim_in'], 1, 4)} |")
        out.append("")
        out.append("A3w16 / A3w64 / A3wglobal = A3 with 16 / 64 / global windows (A3 = 32). A3ov = 50%-overlap sqrt-Hann "
                   "windows. *long = 20,000 iterations (seed 0).")
        out.append("")
    rob = [r for r in iq if r["split"] == "test" and r["types"] == "all" and r["method"] in ORDER]
    modes = sorted({r["mask_mode"] for r in rob} - {"exact"})
    if modes:
        agg = _agg(rob, lambda r: (r["method"], r["mask_mode"]), ["psnr_in"])
        ms = sorted({r["method"] for r in rob if r["mask_mode"] != "exact"}, key=_rank)
        mo = ["exact"] + sorted(modes, key=lambda x: (x.rstrip("0123456789"), int("0" + "".join(c for c in x if c.isdigit()))))
        out += ["**Mask robustness (synthetic test, PSNR inside the true shadow, dB; the method sees the perturbed mask):**", "",
                "| Method | " + " | ".join(mo) + " |", "|---|" + "---|" * len(mo)]
        for m in ms:
            out.append(f"| {m} | " + " | ".join(_fmt(agg.get((m, x), {}).get("psnr_in")) if (m, x) in agg else "–" for x in mo) + " |")
        out.append("")
    ho = [r for r in iq if r["split"] == "test" and r["types"] != "all"]
    if ho:
        out += ["**Held-out shadow type (synthetic test images of that type only, PSNR in, dB):**", "",
                "| Model | Test type | PSNR in (dB) | SSIM in |", "|---|---|---|---|"]
        for r in sorted(ho, key=lambda r: (r["types"], r["method"])):
            out.append(f"| {r['method']} | {r['types']} | {float(r['psnr_in']):.2f} | {float(r['ssim_in']):.4f} |")
        out.append("")
        out.append("`*_no<type>` = trained without that type (held out); A1/A3 = trained on all three types (seed 0).")
    return "\n".join(out) if out else "_pending_"


def runtime_table():
    rows = read("runtime.csv")
    if not rows:
        return "_pending_"
    out = ["| Method | Device | Resolution | ms / frame | FPS |", "|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: _rank(r["method"])):
        out.append(f"| {r['method']} | {r['device']} | {r['resolution']} | {float(r['ms']):.1f} | {float(r['fps']):.1f} |")
    out.append("")
    out.append("Batch 1, median over timed frames after warm-up (scripts/runtime.py). The GPU is shared with other users, "
               "so treat these as approximate.")
    return "\n".join(out)


TABLES = {"Image quality: synthetic test": image_table, "YOLOP: synthetic test": yolop_table,
          "CULane lane F1": culane_table, "Ablations and robustness": ablation_table, "Runtime": runtime_table}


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
