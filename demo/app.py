"""Live demo: Fourier-domain shadow removal on real driving frames (Gradio, runs on one GPU).

    CUDA_VISIBLE_DEVICES=<gpu> python demo/app.py [--port 7860] [--share]

Tabs
  Real roads  pick a real dash-cam frame with shadows (CULane shadow category) or upload a road photo, then
              "Find and remove shadows" shows each step: the camera frame, every shadow the SILT detector finds,
              the road-only shadow map (detector x drivable area, minus vehicles and the hood), and our
              mask-robust model's output, with the time each step takes.
  Drive       a real CULane shadow sequence through the same pipeline, then UFLDv2 lanes + YOLOP boxes,
              raw and processed, live FPS, removal on/off.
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
EXAMPLES = C.example_frames()
THUMBS = [np.asarray(Image.open(os.path.join(C.CUL, r)).convert("RGB").resize((410, 148), Image.BOX)) for r in EXAMPLES]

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
.stat .v.good {color: #2B7BD6;} .stat .v.amb {color: #C27C0E;}
.legend {font-size: 0.85rem; color: #5b6470;}
#fps {font-size: 1.1rem;}
footer {display: none !important;}
"""
FORCE_LIGHT = "() => { document.body.classList.remove('dark'); document.documentElement.classList.remove('dark'); }"
NOTE = ("<p class='legend'><b style='color:#C27C0E'>Amber</b>: every shadow the detector (SILT) finds, including trees, cars and "
        "the car's own hood. <b style='color:#2B7BD6'>Blue</b>: the road-only shadow map we pass to our model: the detector's map "
        "kept only on the drivable road (YOLOP), minus vehicles and the hood. The map is estimated, so some shadow can remain; these frames are ones where the removal is clearly visible.</p>")


def theme():
    blue = gr.themes.Color(c50="#eef5fd", c100="#d9e8fa", c200="#b5d2f4", c300="#86b5ec", c400="#5596e1", c500=BLUE,
                           c600="#2367b6", c700="#1d5594", c800="#184677", c900="#143a62", c950="#0d2641")
    return gr.themes.Default(primary_hue=blue, secondary_hue=blue, neutral_hue="slate",
                             font=["Inter", "Helvetica Neue", "Arial", "sans-serif"]).set(
        body_background_fill="#ffffff", block_border_width="1px", block_radius="10px", button_large_radius="8px")


def stat(k, v, cls=""):
    return f"<div class='stat'><div class='k'>{k}</div><div class='v {cls}'>{v}</div></div>"


def stats_html(d):
    if not d:
        return ""
    cards = [stat("Detector: shadow in image", f"{d['silt']:.0f}%", "amb"),
             stat("Kept on the road", f"{d['road']:.0f}%", "good"),
             stat("Shadow map (detector + road)", f"{d['ms_map']:.0f} ms"),
             stat("Shadow removal (ours)", f"{d['ms_rm']:.1f} ms", "good")]
    return "<div class='stat-row'>" + "".join(cards) + "</div>"


# ------------------------------------------------------------------ tab 1: real roads
def pick(evt: gr.SelectData):
    img, hood = C.culane_half(EXAMPLES[evt.index])
    return img, hood, C.label(img, "Camera"), None, None, None, "", None


def upload(img):
    if img is None:
        return None, None, None, None, None, None, "", None
    im = C.fit_640(np.asarray(img)[..., :3])
    return im, None, C.label(im, "Camera"), None, None, None, "", None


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


def run(img, hood):
    """Generator: reveal the steps one at a time (a short pause between them so they can be followed)."""
    if img is None:
        yield gr.update(), gr.update(), gr.update(), "<p class='legend'>Pick a frame first.</p>", gr.update(), gr.update()
        return
    torch.cuda.synchronize()
    t = time.perf_counter()
    st = E.road_shadow_steps(img, hood)
    torch.cuda.synchronize()
    ms_map = 1000 * (time.perf_counter() - t)
    m = st["map"]
    det = C.shade_mask(img, st["silt"], color=AMBER, alpha=0.45)
    yield C.label(det, "1  Shadow detector: all shadows"), None, None, "", None, gr.update()
    time.sleep(1.3)
    yield gr.update(), C.label(C.shade_mask(img, m, alpha=0.5), "2  Road-only shadow map"), None, "", None, gr.update()
    time.sleep(1.3)
    if (m >= 0.5).any():
        out, ms_rm = E.remove(img, m, robust=True)
        shown = C.label(out, "3  Shadow removed (ours)", bg=(43, 123, 214, 220))
    else:
        out, ms_rm = img, 0.0
        shown = C.label(img, "No shadow on the road")
    d = {"silt": 100 * (st["silt"] >= 0.5).mean(), "road": 100 * (m >= 0.5).mean(), "ms_map": ms_map, "ms_rm": ms_rm}
    yield gr.update(), gr.update(), shown, stats_html(d), out, gr.update(value=0)


# ------------------------------------------------------------------ tab 2: drive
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


# ------------------------------------------------------------------ layout
def first_frame():
    im, hd = C.culane_half(EXAMPLES[0])
    return im, hd, C.label(im, "Camera")


def build():
    from osr.model import n_params
    params = n_params(E._net(C.ROBUST_RUN)) / 1e6
    img_kw = dict(interactive=False, show_label=False, show_download_button=False, show_fullscreen_button=False, height=330)
    with gr.Blocks(theme=theme(), css=CSS, js=FORCE_LIGHT, title="Shadow removal for driving scenes") as app:
        gr.HTML(f'<div id="title"><h1>Shadow removal for driving scenes</h1>'
                f'<p>Real dash-cam frames: find the shadows on the road, then remove them with a small U-Net with Fourier blocks '
                f'({params:.2f}M parameters). Running live on one GPU.</p></div>')
        with gr.Tabs():
            with gr.Tab("Real roads", id="real"):
                img, hood, out = gr.State(), gr.State(), gr.State()
                with gr.Row(equal_height=True):
                    with gr.Column(scale=5):
                        gal = gr.Gallery(value=THUMBS, columns=len(THUMBS), rows=1, height=96, allow_preview=False, show_label=False,
                                         object_fit="cover", elem_id="frames")
                    with gr.Column(scale=1, min_width=230):
                        go = gr.Button("Find and remove shadows", variant="primary", size="lg", elem_id="run_btn")
                with gr.Row(equal_height=True):
                    cam = gr.Image(label="Camera (or upload a road photo)", type="numpy", sources=("upload",), height=330,
                                   show_label=False, show_download_button=False, show_fullscreen_button=False, elem_id="cam")
                    v_det = gr.Image(elem_id="v_det", **img_kw)
                with gr.Row(equal_height=True):
                    v_map = gr.Image(elem_id="v_map", **img_kw)
                    v_out = gr.Image(elem_id="v_out", **img_kw)
                with gr.Row(equal_height=True):
                    with gr.Column(scale=1):
                        stats = gr.HTML(elem_id="stats")
                    with gr.Column(scale=1):
                        cmp = gr.Slider(0, 100, value=0, step=1, label="Before / after: drag right to reveal the camera frame",
                                        elem_id="cmp")
                gr.HTML(NOTE)
                gal.select(pick, None, [img, hood, cam, v_det, v_map, v_out, stats, out], show_progress="hidden")
                cam.upload(upload, cam, [img, hood, cam, v_det, v_map, v_out, stats, out])
                go.click(run, [img, hood], [v_det, v_map, v_out, stats, out, cmp], show_progress="hidden")
                cmp.change(wipe, [img, out, cmp], v_out, show_progress="hidden")

            with gr.Tab("Drive", id="drive"):
                gr.Markdown("A real CULane shadow sequence through the same pipeline: road-only shadow map, then our model; "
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
        E.remove(im, E.road_shadow_steps(im, hd)["map"], robust=True)
    build().queue(default_concurrency_limit=1).launch(server_name="127.0.0.1", server_port=a.port, share=a.share, show_api=False)
