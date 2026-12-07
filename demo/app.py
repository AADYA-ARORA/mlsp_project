"""Live demo: Fourier-domain shadow removal for driving scenes (Gradio, runs on one GPU).

    CUDA_VISIBLE_DEVICES=<gpu> python demo/app.py [--port 7860] [--share]

Tabs
  Cast a shadow  pick a test road (or upload one), paint a shadow or place a preset tree / pole / vehicle shadow;
                 it is rendered with Eq. 1, so the map is known. "Remove shadow" runs Ours and shows YOLOP boxes
                 before and after (phantom cars in red), PSNR inside the shadow, the time per frame and the
                 32x32-window amplitude spectrum where you click.
  Real roads     real dash-cam frames (CULane shadow_300, picked by a fixed rule, see demo/core.py): the detector's
                 shadows, the road-only shadow map and how much of the detector's road shadow it covers, the
                 mask-robust model's output, a fixed-scale "what changed" heatmap and a before/after wipe slider.
  Drive          a real CULane shadow sequence through the same pipeline, then UFLDv2 lanes + YOLOP boxes,
                 raw and processed, live FPS, removal on/off.
  Your photo     upload a road photo -> road-only shadow map -> mask-robust Ours.
"""
import argparse
import os
import sys
import time

import gradio as gr
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from demo import core as C  # noqa: E402

E = C.Engine()
DRIVE = C.Drive(E)
STATE = {"removal": True}
FRAMES = C.seq_frames()
THUMBS = [C.road_image(i) for i in range(len(C.ROADS))]
KINDS = ["Brush", "Tree", "Pole", "Vehicle"]
EXAMPLES = C.example_frames()
REAL_THUMBS = [np.asarray(Image.open(os.path.join(C.CUL, r)).convert("RGB").resize((410, 148), Image.BOX)) for r in EXAMPLES]

BLUE = "#2B7BD6"
AMBER = (245, 166, 35)
CSS = """
.gradio-container {max-width: 1840px !important; margin: auto; padding-top: 8px !important;}
#title h1 {font-size: 1.7rem; margin: 0.2rem 0 0.1rem 0; color: #1b1f24;}
#title p {color: #5b6470; margin-top: 0;}
.stat-row {display: flex; gap: 12px; flex-wrap: wrap;}
.stat {flex: 1 1 150px; background: #f4f7fb; border: 1px solid #e3e9f2; border-radius: 10px; padding: 8px 14px;}
.stat .k {font-size: 0.78rem; color: #5b6470; text-transform: uppercase; letter-spacing: .04em;}
.stat .v {font-size: 1.35rem; font-weight: 700; color: #1b1f24;}
.stat .v.good {color: #2B7BD6;} .stat .v.bad {color: #DC322F;} .stat .v.amb {color: #C27C0E;}
.legend {font-size: 0.85rem; color: #5b6470;}
.legend b.ph {color: #DC322F;} .legend b.mi {color: #E0951A;} .legend b.ok {color: #2B7BD6;}
#fps {font-size: 1.1rem;}
footer {display: none !important;}
"""
FORCE_LIGHT = "() => { document.body.classList.remove('dark'); document.documentElement.classList.remove('dark'); }"
NOTE = ("<p class='legend'><b style='color:#C27C0E'>Amber</b>: every shadow the detector (SILT) finds, including trees, cars and "
        "the car's own hood. <b style='color:#2B7BD6'>Blue</b>: the road-only shadow map we pass to our model: the detector's map "
        "on the drivable road grown by 25 px (YOLOP), minus vehicles and the hood, only shadow patches larger than 0.5% of the image. "
        "<i>Covers</i> = the share of the detector's shadow pixels on the road that the map keeps. The heatmap shows how much "
        "brightness the model added, on the same scale for every frame. These 10 frames were picked by a fixed rule (largest "
        "brightness gain in solid road shadows, no drop in lane detection), so they are best cases.</p>")


def theme():
    blue = gr.themes.Color(c50="#eef5fd", c100="#d9e8fa", c200="#b5d2f4", c300="#86b5ec", c400="#5596e1", c500=BLUE,
                           c600="#2367b6", c700="#1d5594", c800="#184677", c900="#143a62", c950="#0d2641")
    return gr.themes.Default(primary_hue=blue, secondary_hue=blue, neutral_hue="slate",
                             font=["Inter", "Helvetica Neue", "Arial", "sans-serif"]).set(
        body_background_fill="#ffffff", block_border_width="1px", block_radius="10px", button_large_radius="8px")


def stat(k, v, cls=""):
    return f'<div class="stat"><div class="k">{k}</div><div class="v {cls}">{v}</div></div>'


def stats_html(s):
    cards = []
    if s.get("ph_in") is not None:
        cards.append(stat("Phantom cars", f"{s['ph_in']}" + (f" → {s['ph_out']}" if s.get("ph_out") is not None else ""),
                          "bad" if (s.get("ph_out") if s.get("ph_out") is not None else s["ph_in"]) else "good"))
        cards.append(stat("Missed cars in shadow", f"{s['mi_in']}" + (f" → {s['mi_out']}" if s.get("mi_out") is not None else "")))
    if s.get("psnr_in") is not None:
        v = f"{s['psnr_in']:.1f}" + (f" → {s['psnr_out']:.1f}" if s.get("psnr_out") is not None else "") + " dB"
        cards.append(stat("PSNR inside the shadow", v, "good" if s.get("psnr_out") is not None else ""))
    if s.get("ms") is not None:
        cards.append(stat("Ours, time per frame", f"{s['ms']:.1f} ms", "good"))
    return '<div class="stat-row">' + "".join(cards) + "</div>" if cards else ""


def real_stats_html(d):
    if not d:
        return ""
    cards = [stat("Detector: shadow in image", f"{d['silt']:.0f}%", "amb"),
             stat("Map covers road shadow", f"{d['cov']:.0f}%", "good"),
             stat("Brightness added in map", f"+{d['gain']:.1f}", "good"),
             stat("Shadow map", f"{d['ms_map']:.0f} ms"),
             stat("Removal (ours)", f"{d['ms_rm']:.1f} ms", "good")]
    return "<div class='stat-row'>" + "".join(cards) + "</div>"


LEGEND = ('<div class="legend">Boxes: <b class="ok">blue</b> = car detected by YOLOP · <b class="ph">red</b> = phantom '
          '(a detection inside the shadow with no car on the clean road) · <b class="mi">amber dashed</b> = car on the clean road '
          'missed inside the shadow. Reference = YOLOP on the clean road.</div>')


# ------------------------------------------------------------------ tab 1: cast a shadow (known map, Ours)
def new_road(img):
    if isinstance(img, dict):  # editor value after an upload
        img = img.get("background")
    img = C.fit_640(np.asarray(img)[..., :3]) if img is not None and np.ndim(img) == 3 else THUMBS[0]
    ed = {"background": img, "layers": [], "composite": img}
    return img, ed, None, None, None, "", None, None


def pick_road(evt: gr.SelectData):
    return new_road(THUMBS[evt.index])


def make_mask(clean, editor, kind, scale, pos):
    h, w = clean.shape[:2]
    if kind == "Brush":
        ed = editor or {}
        layers = [np.asarray(l) for l in (ed.get("layers") or []) if l is not None]
        if layers and layers[0].ndim == 3 and layers[0].shape[2] == 4 and layers[0][..., 3].any():
            return C.brush_mask(layers[0], h, w)
        comp = ed.get("composite")
        if comp is None:
            return None
        comp = np.asarray(Image.fromarray(np.asarray(comp)[..., :3].astype(np.uint8)).resize((w, h), Image.NEAREST))
        painted = np.abs(comp.astype(int) - clean.astype(int)).max(-1) > 12  # brush pixels differ from the road
        return C.brush_mask(painted.astype(np.uint8)[..., None].repeat(3, -1) * 255, h, w)
    cy, cx = pos if pos else (0.74 * h, 0.5 * w)
    return C.preset_mask(kind.lower(), h, w, cy, cx, scale)


def do_cast(clean, editor, kind, scale, k, pos):
    if clean is None:
        clean = THUMBS[0]
    m = make_mask(clean, editor, kind, scale, pos)
    if m is None or (m >= 0.5).sum() == 0:
        return None, None, None, None, stats_html({}) + "<p class='legend'>Paint on the road first (brush), or pick a preset.</p>", None, None
    sh = C.cast(clean, m, k)
    ref, det = E.detect(clean), E.detect(sh)
    vis, ph, mi = C.draw_dets(sh, det, ref, m)
    s = dict(ph_in=ph, mi_in=mi, psnr_in=C.psnr_in(sh, clean, m))
    return sh, m, C.label(vis, "Shadowed"), None, stats_html(s), s, None


def move_preset(clean, editor, kind, scale, k, evt: gr.SelectData):
    if kind == "Brush" or clean is None:
        return (gr.skip(),) * 8
    pos = (float(evt.index[1]), float(evt.index[0]))
    return (pos,) + do_cast(clean, editor, kind, scale, k, pos)


def recast(clean, editor, kind, scale, k, pos, shadowed):
    if shadowed is None or clean is None:
        return (gr.skip(),) * 7
    return do_cast(clean, editor, kind, scale, k, pos)


def do_remove(clean, shadowed, mask, s):
    if shadowed is None:
        return None, None, stats_html({}), None, None
    out, _ = E.remove(shadowed, mask)
    ms = float(np.median([E.remove(shadowed, mask)[1] for _ in range(5)]))
    ref, det = E.detect(clean), E.detect(out)
    vis, ph, mi = C.draw_dets(out, det, ref, mask)
    s = dict(s or {}, ph_out=ph, mi_out=mi, psnr_out=C.psnr_in(out, clean, mask), ms=ms)
    ys, xs = np.nonzero(mask >= 0.5)
    y, x = (np.median(ys), np.median(xs)) if len(ys) else (clean.shape[0] / 2, clean.shape[1] / 2)
    spec, (y0, x0) = C.spectrum_panel([shadowed, out, clean], ["Shadowed", "Ours", "Clean"], y, x)
    return out, C.label(C.mark_window(vis, y0, x0), "Ours"), stats_html(s), s, spec


def click_spectrum(clean, shadowed, out, mask, evt: gr.SelectData):
    if out is None:
        return gr.skip(), gr.skip()
    x, y = evt.index
    spec, (y0, x0) = C.spectrum_panel([shadowed, out, clean], ["Shadowed", "Ours", "Clean"], y, x)
    ref, det = E.detect(clean), E.detect(out)
    vis, _, _ = C.draw_dets(out, det, ref, mask)
    return spec, C.label(C.mark_window(vis, y0, x0), "Ours")


# ------------------------------------------------------------------ tab 2: real roads (estimated map, mask-robust Ours)
def pick(evt: gr.SelectData):
    img, hood = C.culane_half(EXAMPLES[evt.index])
    return img, hood, C.label(img, "Camera"), None, None, None, None, "", None


def wipe(img, out, pos):
    """Before / after wipe: the camera frame left of the line, ours right of it (0 = all ours)."""
    if img is None or out is None:
        return gr.update()
    if pos <= 0:
        return C.label(out, "3  Shadow removed (ours)", bg=(43, 123, 214, 220))
    x = int(round(pos / 100 * img.shape[1]))
    v = np.concatenate([img[:, :x], out[:, x:]], 1).copy()
    v[:, max(x - 2, 0):x + 2] = 255
    if x > 150:
        v = C.label(v, "Camera", pos="tl")
    if x < img.shape[1] - 110:
        v = C.label(v, "Ours", pos="tr", bg=(43, 123, 214, 220))
    return v


def run_real(img, hood):
    """Generator: reveal the steps one at a time (a short pause between them so they can be followed)."""
    if img is None:
        yield gr.update(), gr.update(), gr.update(), gr.update(), "<p class='legend'>Pick a frame first.</p>", gr.update(), gr.update()
        return
    torch.cuda.synchronize()
    t = time.perf_counter()
    st = E.road_shadow_steps(img, hood)
    torch.cuda.synchronize()
    ms_map = 1000 * (time.perf_counter() - t)
    m = st["map"]
    det = C.shade_mask(img, st["silt"], color=AMBER, alpha=0.45)
    yield C.label(det, "1  Shadow detector: all shadows"), None, None, None, "", None, gr.update()
    time.sleep(1.2)
    yield gr.update(), C.label(C.shade_mask(img, m, alpha=0.5), "2  Road-only shadow map"), None, None, "", None, gr.update()
    time.sleep(1.2)
    r = m >= 0.5
    if r.any():
        out, ms_rm = E.remove(img, m, run=C.REAL_RUN)
        shown = C.label(out, "3  Shadow removed (ours)", bg=(43, 123, 214, 220))
    else:
        out, ms_rm = img, 0.0
        shown = C.label(img, "No shadow on the road")
    lum = lambda a: a.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    d = {"silt": 100 * (st["silt"] >= 0.5).mean(), "cov": 100 * np.nan_to_num(st["coverage"]), "ms_map": ms_map, "ms_rm": ms_rm,
         "gain": float((lum(out) - lum(img))[r].mean()) if r.any() else 0.0}
    heat = C.label(C.change_map(img, out), "What changed")
    yield gr.update(), gr.update(), shown, heat, real_stats_html(d), out, gr.update(value=0)


# ------------------------------------------------------------------ tab 3: drive
def set_removal(on):
    STATE["removal"] = bool(on)


def play():
    DRIVE.hood = None
    times = []
    for i, rel in enumerate(FRAMES):
        t0 = time.perf_counter()
        on = STATE["removal"]
        raw, out, m, ms = DRIVE.frame(rel, remove=on)
        raw = C.label(raw, "Raw camera")
        out = C.label(out, "Ours: shadow removal ON" if on else "Removal OFF (raw)",
                      bg=(43, 123, 214, 210) if on else (90, 90, 90, 200))
        gap = np.full((10, raw.shape[1], 3), 255, np.uint8)
        frame = np.concatenate([raw, gap, out], 0)
        times.append(time.perf_counter() - t0)
        fps = len(times[-10:]) / sum(times[-10:])
        yield frame, (f"<div id='fps'><b>{fps:.1f} FPS</b> · full pipeline on one GPU (shadow map, removal, lanes and boxes on both "
                      f"views) · frame {i + 1}/{len(FRAMES)}</div>")


# ------------------------------------------------------------------ tab 4: your photo
def photo(img):
    if img is None:
        return None, None, None, ""
    im = C.fit_640(np.asarray(img)[..., :3])
    st = E.road_shadow_steps(im)
    m = st["map"]
    if (m >= 0.5).sum() == 0:
        return C.label(im, "No road shadow found"), im, None, "<p class='legend'>No shadow found on the road surface.</p>"
    out, ms = E.remove(im, m, run=C.REAL_RUN)
    return (C.label(C.shade_mask(im, m), "Road shadow map"), C.label(out, "Ours"), C.change_map(im, out),
            f"<p class='legend'>Shadow map: SILT detector on the road (YOLOP drivable area grown 25 px, vehicles removed); it covers "
            f"{100 * np.nan_to_num(st['coverage']):.0f}% of the detector's road shadow. Model: {C.REAL_NAME}, {ms:.1f} ms.</p>")


# ------------------------------------------------------------------ layout
def first_frame():
    if not EXAMPLES:
        return None, None, None
    im, hd = C.culane_half(EXAMPLES[0])
    return im, hd, C.label(im, "Camera")


def build():
    from osr.model import n_params
    params = n_params(E._net(C.OURS_RUN)) / 1e6
    img_kw = dict(interactive=False, show_label=False, show_download_button=False, show_fullscreen_button=False, height=300)
    with gr.Blocks(theme=theme(), css=CSS, js=FORCE_LIGHT, title="Shadow removal for driving scenes") as app:
        gr.HTML(f'<div id="title"><h1>Shadow removal for driving scenes</h1>'
                f'<p>A small U-Net with Fourier blocks ({params:.2f}M parameters) removes road shadows before the car\'s detectors see them. '
                f'Running live on one GPU.</p></div>')
        with gr.Tabs():
            with gr.Tab("Cast a shadow", id="cast"):
                clean = gr.State(THUMBS[0])
                mask, shadowed, out, s, pos = gr.State(), gr.State(), gr.State(), gr.State(), gr.State()
                with gr.Row(equal_height=True):
                    with gr.Column(scale=4):
                        roads = gr.Gallery(value=THUMBS, columns=8, rows=1, height=92, allow_preview=False, show_label=False,
                                           object_fit="cover", elem_id="roads")
                    with gr.Column(scale=3, min_width=360):
                        kind = gr.Radio(KINDS, value="Brush", label="Shadow", elem_id="kind")
                        with gr.Row():
                            scale = gr.Slider(0.5, 2.0, value=1.0, step=0.05, label="Preset size", elem_id="scale")
                            k = gr.Slider(0.15, 0.6, value=0.3, step=0.01, label="Darkness k (light left)", elem_id="k")
                    with gr.Column(scale=1, min_width=200):
                        cast_b = gr.Button("Cast shadow", variant="secondary", size="lg", elem_id="cast_btn")
                        rem_b = gr.Button("Remove shadow", variant="primary", size="lg", elem_id="remove_btn")
                with gr.Row(equal_height=True):
                    editor = gr.ImageEditor(value={"background": THUMBS[0], "layers": [], "composite": THUMBS[0]},
                                            type="numpy", image_mode="RGB", sources=("upload",), transforms=(), layers=False,
                                            brush=gr.Brush(default_size=46, colors=["#1A1E268C"], color_mode="fixed"),
                                            eraser=gr.Eraser(default_size=46), canvas_size=(640, 360), height=400,
                                            label="Pick a road (or upload one) and paint a shadow", elem_id="editor")
                    v_sh = gr.Image(label="Shadowed road · YOLOP (presets: click to move)", interactive=False,
                                    show_download_button=False, show_fullscreen_button=False, height=400, elem_id="v_sh")
                    v_out = gr.Image(label="After shadow removal · YOLOP (click to inspect a window)", interactive=False,
                                     show_download_button=False, show_fullscreen_button=False, height=400, elem_id="v_out")
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3):
                        stats = gr.HTML(elem_id="stats")
                        gr.HTML(LEGEND)
                    with gr.Column(scale=2):
                        spec = gr.Image(label="32×32 window: amplitude spectrum", show_label=False, interactive=False,
                                        show_download_button=False, show_fullscreen_button=False, height=280, elem_id="spec")

                roads.select(pick_road, None, [clean, editor, shadowed, mask, v_sh, stats, v_out, spec])
                editor.upload(new_road, editor, [clean, editor, shadowed, mask, v_sh, stats, v_out, spec])
                cast_outs = [shadowed, mask, v_sh, v_out, stats, s, spec]
                cast_b.click(do_cast, [clean, editor, kind, scale, k, pos], cast_outs)
                re_in = [clean, editor, kind, scale, k, pos, shadowed]
                kind.change(recast, re_in, cast_outs)
                scale.release(recast, re_in, cast_outs)
                k.release(recast, re_in, cast_outs)
                v_sh.select(move_preset, [clean, editor, kind, scale, k], [pos] + cast_outs)
                rem_b.click(do_remove, [clean, shadowed, mask, s], [out, v_out, stats, s, spec])
                v_out.select(click_spectrum, [clean, shadowed, out, mask], [spec, v_out], show_progress="hidden")

            with gr.Tab("Real roads", id="real"):
                img, hood, rout = gr.State(), gr.State(), gr.State()
                with gr.Row(equal_height=True):
                    with gr.Column(scale=6):
                        gal = gr.Gallery(value=REAL_THUMBS, columns=max(1, len(REAL_THUMBS)), rows=1, height=80, allow_preview=False,
                                         show_label=False, object_fit="cover", elem_id="frames")
                    with gr.Column(scale=1, min_width=230):
                        go = gr.Button("Find and remove shadows", variant="primary", size="lg", elem_id="run_btn")
                with gr.Row(equal_height=True):
                    cam = gr.Image(elem_id="cam", **img_kw)
                    v_det = gr.Image(elem_id="v_det", **img_kw)
                    v_map = gr.Image(elem_id="v_map", **img_kw)
                with gr.Row(equal_height=True):
                    v_rout = gr.Image(elem_id="v_rout", **img_kw)
                    v_heat = gr.Image(elem_id="v_heat", **img_kw)
                    with gr.Column():
                        rstats = gr.HTML(elem_id="rstats")
                        cmp = gr.Slider(0, 100, value=0, step=1, label="Before / after: drag right to reveal the camera frame",
                                        elem_id="cmp")
                gr.HTML(NOTE)
                gal.select(pick, None, [img, hood, cam, v_det, v_map, v_rout, v_heat, rstats, rout], show_progress="hidden")
                go.click(run_real, [img, hood], [v_det, v_map, v_rout, v_heat, rstats, rout, cmp], show_progress="hidden")
                cmp.change(wipe, [img, rout, cmp], v_rout, show_progress="hidden")

            with gr.Tab("Drive", id="drive"):
                gr.Markdown("A real CULane shadow sequence through the same pipeline: road-only shadow map, then our mask-robust model; "
                            "lanes: UFLDv2 (green); cars: YOLOP (blue).", elem_classes="legend")
                with gr.Row():
                    play_b = gr.Button("▶  Play", variant="primary", elem_id="play_btn", scale=1)
                    stop_b = gr.Button("■  Stop", variant="secondary", elem_id="stop_btn", scale=1)
                    toggle = gr.Checkbox(value=True, label="Shadow removal on", elem_id="toggle", scale=2)
                fps = gr.HTML(elem_id="fps_box")
                view = gr.Image(label="Raw / Ours", show_label=False, interactive=False, show_download_button=False,
                                show_fullscreen_button=False, height=720, elem_id="drive_view")
                toggle.change(set_removal, toggle, None)
                ev = play_b.click(play, None, [view, fps])
                stop_b.click(None, None, None, cancels=[ev])

            with gr.Tab("Your photo", id="photo"):
                gr.Markdown("Upload a road photo. The road-only shadow map is found automatically, then our mask-robust model removes it.",
                            elem_classes="legend")
                with gr.Row():
                    p_in = gr.Image(label="Road photo", type="numpy", sources=("upload",), elem_id="p_in")
                    p_map = gr.Image(label="Road shadow map", interactive=False, show_download_button=False)
                    p_out = gr.Image(label="Ours", interactive=False)
                    p_heat = gr.Image(label="What changed", interactive=False, show_download_button=False)
                p_note = gr.HTML()
                if EXAMPLES:
                    gr.Examples([[os.path.join(C.CUL, r)] for r in EXAMPLES[:4]], inputs=p_in, label="Example roads")
                p_in.change(photo, p_in, [p_map, p_out, p_heat, p_note])
        app.load(first_frame, None, [img, hood, cam])
    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    E.warm()
    for rel in EXAMPLES[:2]:  # warm up at the frame size used here (first calls at a new size are slow)
        im, hd = C.culane_half(rel)
        E.remove(im, E.road_shadow_steps(im, hd)["map"], run=C.REAL_RUN)
    build().queue(default_concurrency_limit=1).launch(server_name="127.0.0.1", server_port=a.port, share=a.share, show_api=False)
