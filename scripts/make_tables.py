"""Regenerate the results tables in docs/DETAILS.md from results/*.csv (never type numbers by hand).

Each table replaces the text between its "### <title>" heading and the next "###"/"---".
Usage: python scripts/make_tables.py
"""
import csv
import os
import re

ROOT = os.path.join(os.path.dirname(__file__), "..")
README = os.path.join(ROOT, "docs", "DETAILS.md")  # detailed results live here; the front-page README is hand-written


def read(name):
    p = os.path.join(ROOT, "results", name)
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


LEARNED = ("A1", "A2", "A3")
ORDER = ["original", "shadowed", "raw", "B0", "B1", "B2", "B3", "A1", "A2", "A3", "A1conv", "A2conv", "A3conv", "robust", "joint"]
ROUND1 = ("B0", "B1", "B2", "B3", "A1", "A2", "A3")
FINAL = [("B0", "B0 no removal"), ("B1", "B1 relighting"), ("B2", "B2 FDA swap"), ("B3", "B3 ShadowFormer"),
         ("A1conv", "A1 spatial only"), ("A3conv", "A3 amplitude + phase"), ("A2conv", "**Ours** = A2 amplitude only"),
         ("robust", "Ours, mask-robust training"), ("joint", "Ours, joint mask (own mask)"),
         ("A1clip50", "A1, v1 data only"), ("A2clip50", "A2, v1 data only"), ("A3clip50", "A3, v1 data only")]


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
    rows = [r for r in rows if r["method"] in ROUND1]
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
    out.append(f"Progress-report setting: 4,800 iterations, no clipping, original training shadows. Synthetic test set "
               f"({rows[0]['n_images']} images, 640x360), exact masks. Learned models: mean ± std over seeds. "
               "in/out = pixels with mask >= 0.5 / < 0.5.")
    return "\n".join(out)


def final_table():
    iq = [r for r in read("image_quality.csv") if r["types"] == "all"]
    agg = _agg(iq, lambda r: (r["method"], r["split"], r["mask_mode"]), ["psnr_in", "ssim_in", "psnr_all"])
    if ("A2conv", "test", "exact") not in agg:
        return "_pending_"
    out = ["| Method | Seeds | PSNR in (dB) | SSIM in | PSNR all (dB) | Hard test: PSNR in (dB) | Estimated mask: PSNR in (dB) |",
           "|---|---|---|---|---|---|---|"]
    body = []
    for m, lab in FINAL:
        a = agg.get((m, "test", "exact"))
        if not a:
            continue
        h, e = agg.get((m, "test_hard", "exact")), agg.get((m, "test", "estimated"))
        body.append(f"| {lab} | {a['psnr_in'][2]} | {_fmt(a['psnr_in'])} | {_fmt(a['ssim_in'], 1, 4)} | {_fmt(a['psnr_all'])} | "
                    f"{_fmt(h['psnr_in']) if h else '–'} | {_fmt(e['psnr_in']) if e else '–'} |")
    out += _bold_best(body, 2)
    out += ["", "Final setting: 50k iterations, clip 1.0 + 1k warm-up, lr 4e-4, original + v2 training shadows (\"v1 data only\" rows: "
            "same recipe without v2 shadows). Ours = A2, chosen on val before any test run (results/final_selection.md). "
            "Synthetic test set (288 images), exact masks unless stated. **Hard test** = the same images with darker shadows "
            "(k 0.15-0.4), an extra setting added after the progress report. **Estimated mask** = the brightness-rule mask "
            "instead of the true one. The joint model ignores the given mask."]
    bs = read("bootstrap.csv")
    if bs:
        out += ["", "Paired bootstrap (1,000 resamples over test images; learned models averaged over seeds per image):", "",
                "| Comparison | Split | Metric | Mean difference | 95% CI | Fraction of resamples <= 0 |", "|---|---|---|---|---|---|"]
        for r in bs:
            dd = 4 if r["metric"].startswith("ssim") else 3
            out.append(f"| {r['a']} − {r['b']} | {r.get('split') or 'test'} | {r['metric']} | {float(r['mean_diff']):+.{dd}f} | "
                       f"[{float(r['ci_lo']):+.{dd}f}, {float(r['ci_hi']):+.{dd}f}] | {float(r['p_le_0']):.3f} |")
    return "\n".join(out)


def selection_table():
    import json
    p = os.path.join(ROOT, "results", "final_selection.json")
    if not os.path.exists(p):
        return "_pending_"
    sel = json.load(open(p))
    tr = {r["name"]: r for r in read("train_runs.csv")}
    out = ["| Run group | Seeds | Val PSNR in (dB) |", "|---|---|---|"]
    for g in ["R2v12c_A1_50k_lr4e-4", "R2v12c_A2_50k_lr4e-4", "R2v12c_A3_50k_lr4e-4", "R2clip_A1_50k_lr4e-4",
              "R2clip_A2_50k_lr4e-4", "R2clip_A3_50k_lr4e-4", "R2augv12c_A2_50k_lr4e-4", "R2jointv12c_A2_50k_lr4e-4"]:
        v = [float(r["val_psnr_in"]) for n, r in tr.items() if n.rsplit("_s", 1)[0] == g]
        if v:
            out.append(f"| {g} | {len(v)} | {_fmt((sum(v) / len(v), (sum((x - sum(v) / len(v)) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else None, len(v)))} |")
    out += ["", f"Ours = {sel['ours_variant']} (highest 3-seed val mean); for real CULane frames: {sel['real_label']} "
            "(best CULane dev F1 under the do-no-harm guard). Full validation tables, every tried modification and the rules: "
            "`results/final_selection.md` and `results/val_table.md`."]
    return "\n".join(out)


def culane_table():
    rows = read("culane_f1.csv")
    if not rows:
        return "_pending_"
    for r in rows:
        r["m"] = method_name(r["method"])
    agg = _agg(rows, lambda r: (r["split"], r["m"]), ["f1", "precision", "recall"])
    n = {(r["split"], r["m"]): r["n_images"] for r in rows}
    order = {"shadow_300": 0, "normal_300": 1, "csynth": 2, "shadow_dev": 3, "normal_dev": 4, "shadow_full": 5, "normal_full": 6}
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
               "`*_300` = fixed 300-image subsets (seed 300); `*_full` = complete official category lists (S2 reference). "
               "`*_silt` / `*_det_*` / `*_self` = SILT masks / joint-detector masks / the joint model's own mask. "
               "`csynth` = our shadows on CULane normal frames with exact masks. `*_dev` = selection frames outside the test lists "
               "(dev_* methods), used only to choose the real-image setting.")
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
    for k in sorted(agg, key=lambda k: (k[0] not in ("synth_test", "synth_test_hard"), k[0], _rank(k[1]), k[1])):
        a = agg[k]
        out.append(f"| {k[0]} | {k[1]} | {a['map50'][2]} | {n[k]} | {_fmt(a['drivable_miou'], 100)} | {_fmt(a['map50'], 100)} | "
                   f"{_fmt(a['recall_op'], 100)} | {_fmt(a['missed_in_shadow_rate'], 100)} | {_fmt(a['phantom_per100'], 1, 2)} |")
    out.append("")
    out.append("YOLOP End-to-end, vehicles = car/bus/truck/train. mAP at conf 0.001 / NMS 0.6; recall, missed and "
               "phantoms at conf 0.25 / NMS 0.45. `synth_test` = our synthetic test set (original = clean, shadowed = input); "
               "`synth_test_hard` = hard-shadow test (extra setting added after the progress report); "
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


BENCH_DS = [("istd_plus", "ISTD+"), ("srd", "SRD"), ("ins", "INS"), ("wsrd_plus", "WSRD+")]


def bench_table():
    rows = read("bench.csv")
    pub = read("bench_published.csv")
    if not rows:
        return "_pending_"
    F = ["psnr_all", "ssim_all", "lab_all", "lab_in", "lab_out"]
    out = ["| Dataset | Method | Mask input | Seeds | PSNR | SSIM | LAB err. all | LAB err. shadow | LAB err. non-shadow | PSNR (full res.) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for ds, dn in BENCH_DS:
        rs = [r for r in rows if r["ds"] == ds]
        if not rs:
            continue
        for meth, lab in (("input", "Input (no removal)"), ("ours", "**Ours** (A2, our recipe)")):
            a = _agg([r for r in rs if r["method"] == meth and r["protocol"] == "256"], lambda r: 0, F).get(0)
            b = _agg([r for r in rs if r["method"] == meth and r["protocol"] == "full"], lambda r: 0, ["psnr_all"]).get(0)
            if not a:
                continue
            mk = {"dataset": "dataset mask", "diff": "mask from image pair"}[rs[0]["mask"]] if meth == "ours" else "–"
            out.append(f"| {dn} | {lab} | {mk} | {a['psnr_all'][2] if meth == 'ours' else '–'} | {_fmt(a['psnr_all'])} | "
                       f"{_fmt(a['ssim_all'], d=3)} | {_fmt(a['lab_all'])} | {_fmt(a['lab_in'])} | {_fmt(a['lab_out'])} | {_fmt(b['psnr_all'])} |")
        for r in pub:
            if r["ds"] == ds:
                out.append(f"| {dn} | {r['method']}, reported | none | – | {float(r['psnr_all']):.2f} | {float(r['ssim_all']):.3f} | – | – | – | – |")
    out.append("")
    out.append("Extra experiment, run after the results freeze. Ours is trained on each benchmark's training set with the final recipe "
               "(A2, 50k iterations, lr 4e-4, no tuning on these datasets) and tested on its test set. PSNR / SSIM / LAB error at 256x256 "
               "(the usual protocol); LAB error = mean absolute error in LAB over the region. Ours needs a shadow mask: ISTD+ provides one; for SRD "
               "it is derived from the shadow / shadow-free pair (osr/bench.py; IoU 0.90 against the real masks on ISTD+), so it is close to an "
               "oracle mask. StableShadowRemoval uses no mask; its numbers are copied from its README (results/bench_published.csv) and their "
               "exact protocol may differ. INS and WSRD+ could not be downloaded.")
    return "\n".join(out)


MIX_SETUPS = [("raw", "Raw camera frames (no removal)", "–", "–"),
              ("robust_silt", "Old Ours-real: mask-robust model", "SILT, whole frame", "–"),
              ("robust_road6", "Old demo: mask-robust model", "road-only, road + 6 px", "–"),
              ("robust_road25", "Mask-robust model", "road-only v2", "–"),
              ("ours_road25", "**Ours** (final, A2 50k)", "road-only v2", "–"),
              ("mix_road25", "Ours-mix (not kept, see above)", "road-only v2", "")]


def mix_table():
    """Ours-mix (fine-tuned on synthetic + ISTD+/SRD) and the road-only map v2 on real roads: results/mix_val.csv,
    results/train_runs.csv, results/culane_mix.csv, results/culane_mask_coverage.csv."""
    cul, val, runs, cov = read("culane_mix.csv"), read("mix_val.csv"), read("train_runs.csv"), read("culane_mask_coverage.csv")
    if not cul:
        return "_pending_"
    out = ["Validation (choose / keep): PSNR inside the shadow (dB), mean ± std over 3 seeds.", "",
           "| Model | BDD synthetic val | ISTD+ val (held-out scenes) |", "|---|---|---|"]
    bdd = lambda pre: _agg([r for r in runs if r["name"].startswith(pre)], lambda r: 0, ["val_psnr_in"]).get(0, {}).get("val_psnr_in")
    ist = lambda m: _agg([r for r in val if r["method"] == m and r["protocol"] == "full"], lambda r: 0, ["psnr_in"]).get(0, {}).get("psnr_in")
    out.append(f"| Input (no removal) | – | {_fmt(ist('input'))} |")
    b0, b1 = bdd("R2v12c_A2_50k_"), bdd("Mix_A2_12k_")
    out.append(f"| **Ours** (A2 50k) | {_fmt(b0)} | {_fmt(ist('ours'))} |")
    out.append(f"| Ours-mix (+12k iterations on synthetic + ISTD+/SRD) | {_fmt(b1)} | {_fmt(ist('ours_mix'))} |")
    if b0 and b1:
        d = b1[0] - b0[0]
        out += ["", f"Ours-mix changes BDD val by {d:+.2f} dB. Rule set before training: keep it only if BDD val drops by less than "
                f"1 dB, so Ours-mix is **{'kept' if d > -1 else 'not kept'}**. It is still evaluated on real roads below."]
    out += ["", "Real roads (CULane, UFLDv2 lane F1 %, higher is better):", "",
            "| Model | Shadow map | Seeds | shadow_300 | Δ vs raw | normal_300 | Δ vs raw |", "|---|---|---|---|---|---|---|"]
    def f1(prefix, split):
        rs = [r for r in cul if (r["method"] == prefix or r["method"].startswith(prefix + "_s")) and r["split"] == split]
        return _agg(rs, lambda r: 0, ["f1"]).get(0, {}).get("f1")
    raw = {sp: f1("raw", sp) for sp in ("shadow_300", "normal_300")}
    for key, name, mask, _ in MIX_SETUPS:
        a, b = f1(key, "shadow_300"), f1(key, "normal_300")
        if not a and not b:
            continue
        dd = lambda x, sp: f"{100 * (x[0] - raw[sp][0]):+.2f}" if x and key != "raw" else ""
        out.append(f"| {name} | {mask} | {a[2] if a else '–'} | {_fmt(a, 100)} | {dd(a, 'shadow_300')} | {_fmt(b, 100)} | {dd(b, 'normal_300')} |")
    if cov:
        c = {r["split"]: r for r in cov}
        sh = c.get("shadow_300")
        if sh:
            out += ["", f"Road-only map v2 (scripts/road_masks.py): SILT x YOLOP drivable area grown 25 px (was 6 px), minus vehicles and the "
                    f"hood, only shadow components > 0.5% of the image. On shadow_300 it keeps {100 * float(sh['coverage_new']):.0f}% of the "
                    f"SILT shadow pixels on the road (old map: {100 * float(sh['coverage_old']):.0f}%, same road area)."]
    dev = [r for r in cul if r["split"] == "shadow_dev"]
    if dev:
        out += ["", "Choosing the demo's real-frame model (CULane shadow_dev, 630 frames outside the test lists, lane F1 %): " +
                ", ".join(f"{r['method'][4:]} {100 * float(r['f1']):.2f}" for r in sorted(dev, key=lambda r: r["method"])) +
                (f"; raw {100 * float(next(r['f1'] for r in read('culane_f1.csv') if r['method'] == 'raw' and r['split'] == 'shadow_dev')):.2f}."
                 if read("culane_f1.csv") else ".")]
    return "\n".join(out)


TABLES = {"Final models (round 2)": final_table, "Model selection (validation)": selection_table,
          "Image quality: synthetic test (round 1, progress-report setting)": image_table, "YOLOP: synthetic test and hard test": yolop_table,
          "CULane lane F1": culane_table, "Ablations and robustness": ablation_table, "Runtime": runtime_table,
          "Public shadow-removal benchmarks (extra)": bench_table, "Real roads: Ours-mix and the road-only map v2 (extra)": mix_table}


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
