"""Record the live demo (demo/app.py must be running) by driving the UI with Playwright.

    PLAYWRIGHT_BROWSERS_PATH=/mnt/store/aarora24/mlsp_shadow/ms-playwright \
    python scripts/record_live_demo.py [--url http://127.0.0.1:7860] [--shots DIR]

-> results/demo/osr_live_demo.mp4 (1920x1080, H.264) + results/demo/poster_live.png.
Script: Cast a shadow (paint a shadow across a test road -> YOLOP sees a phantom car -> Remove -> the phantom is gone)
-> Real roads: two frames (the top two of the fixed-rule pick, results/demo/real_frames.csv), each "Find and
remove shadows" then a before/after wipe.
The painted patch (road 0, x 200-440, y 205-255, k 0.30) was chosen as one where YOLOP sees a phantom car in the
shadow and none after removal, and that stays so when the patch is shifted by a few pixels or the brush is wider
or narrower (15 of 18 variants). Most phantoms in that search were not removed; see the deck's YOLOP results.
Hand-painted strokes vary slightly between takes, so a take is kept only if the app itself reports exactly one
phantom after Cast and none after Remove; otherwise it is discarded and re-recorded.
Captions are overlaid in the page; a visible cursor is drawn because headless Chromium shows none.
"""
import argparse
import asyncio
import os
import shutil
import subprocess
import tempfile
import time

from playwright.async_api import async_playwright

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "results", "demo")
FF = "/mnt/store/aarora24/mlsp_shadow/venv/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2"
ROAD, K = 0, 0.30
PATCH = dict(x1=200, x2=440, y1=205, y2=255, step=20)  # image pixels (640x360)
WINDOW = (330, 232)  # (x, y) image pixel whose 32x32 window is inspected
PHANTOM = (236, 211)  # centre of the phantom box YOLOP finds for this patch

CURSOR_JS = """
(() => {
  if (document.getElementById('fake-cursor')) return;
  const c = document.createElement('div'); c.id = 'fake-cursor';
  c.style.cssText = 'position:fixed;left:0;top:0;width:22px;height:22px;z-index:99999;pointer-events:none;' +
    'border-radius:50%;background:rgba(43,123,214,0.35);border:2px solid #2B7BD6;transform:translate(-50%,-50%);' +
    'transition:width .12s,height .12s,background .12s';
  document.body.appendChild(c);
  document.addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
  document.addEventListener('mousedown', () => { c.style.width = '16px'; c.style.height = '16px'; c.style.background = 'rgba(43,123,214,0.7)'; }, true);
  document.addEventListener('mouseup', () => { c.style.width = '22px'; c.style.height = '22px'; c.style.background = 'rgba(43,123,214,0.35)'; }, true);
  const cap = document.createElement('div'); cap.id = 'caption';
  cap.style.cssText = 'position:fixed;right:84px;top:22px;z-index:99998;pointer-events:none;' +
    'background:rgba(20,24,30,0.86);color:#fff;font:600 30px Inter,Helvetica,Arial,sans-serif;padding:14px 30px;' +
    'border-radius:12px;opacity:0;transition:opacity .45s';
  document.body.appendChild(cap);
  window.__caption = (t, ms) => { cap.textContent = t; cap.style.opacity = 1; setTimeout(() => cap.style.opacity = 0, ms); };
})();
"""


class Retake(Exception):
    pass


async def caption(pg, text, ms=2600):
    await pg.evaluate(f"window.__caption({text!r}, {ms})")


async def glide(pg, x, y, steps=14):
    await pg.mouse.move(x, y, steps=steps)


async def center(pg, sel, nth=0):
    box = await pg.locator(sel).nth(nth).bounding_box()
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


async def click(pg, sel, nth=0, wait=400):
    x, y = await center(pg, sel, nth)
    await glide(pg, x, y)
    await pg.wait_for_timeout(150)
    await pg.mouse.click(x, y)
    await pg.wait_for_timeout(wait)


async def img_point(pg, sel, x, y, w=640, h=360):
    """Page coordinates of image pixel (x, y) in an <img> / <canvas> shown with object-fit: contain."""
    b = await pg.locator(sel).bounding_box()
    s = min(b["width"] / w, b["height"] / h)
    ox, oy = b["x"] + (b["width"] - w * s) / 2, b["y"] + (b["height"] - h * s) / 2
    return ox + x * s, oy + y * s


async def wait_image(pg, sel, timeout=30000):
    await pg.wait_for_function(f"(() => {{ const i = document.querySelector('{sel}'); return i && i.complete && i.naturalWidth > 0; }})()",
                               timeout=timeout)


async def drag_slider(pg, to_frac, steps=40, from_frac=None):
    """Drag the before/after slider thumb to a fraction of its track."""
    b = await pg.locator("#cmp input[type='range']").bounding_box()
    y = b["y"] + b["height"] / 2
    if from_frac is not None:
        await glide(pg, b["x"] + from_frac * b["width"], y, 12)
        await pg.mouse.down()
    await pg.mouse.move(b["x"] + to_frac * b["width"], y, steps=steps)
    if from_frac is not None:
        await pg.mouse.up()


async def find_and_remove(pg, captions=True):
    await click(pg, "#run_btn", wait=0)
    await wait_image(pg, "#v_det img")
    if captions:
        await caption(pg, "1 · A shadow detector finds every shadow", 1400)
    await wait_image(pg, "#v_map img")
    if captions:
        await caption(pg, "2 · Keep only the shadows on the road", 1400)
    await pg.wait_for_function("document.querySelector('#rstats .stat') !== null", timeout=30000)
    if captions:
        await caption(pg, "3 · Our model removes them; the heatmap shows what changed", 2200)
    await pg.wait_for_timeout(1500)


async def wipe(pg, frac_list=(0.5, 0.85, 0.3), steps=28):
    prev = 0.0
    for f in frac_list:
        await drag_slider(pg, f, steps=steps, from_frac=prev)
        await pg.wait_for_timeout(250)
        prev = f


async def run(url, shots):
    lead, t_poster = 0.0, None
    tmp = tempfile.mkdtemp()
    async with async_playwright() as p:
        b = await p.chromium.launch()
        ctx = await b.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1,
                                  record_video_dir=None if shots else tmp, record_video_size={"width": 1920, "height": 1080})
        t_start = time.monotonic()
        pg = await ctx.new_page()
        await pg.goto(url + "/?__theme=light")
        await pg.wait_for_selector("#editor canvas")
        await pg.wait_for_timeout(3000)
        # one untimed real-frame run before the kept part of the video (the first call after page load is slower)
        await pg.locator("button[role='tab']:has-text('Real roads')").click()
        await pg.wait_for_timeout(800)
        await pg.locator("#run_btn").click()
        await pg.wait_for_function("document.querySelector('#rstats .stat') !== null", timeout=60000)
        await pg.locator("button[role='tab']:has-text('Cast a shadow')").click()
        await pg.wait_for_timeout(1500)
        await pg.evaluate(CURSOR_JS)
        await pg.mouse.move(960, 600)
        await pg.wait_for_timeout(300)
        lead = time.monotonic() - t_start - 0.3  # trim the page load from the video

        try:
            # 1. cast a shadow --------------------------------------------------------------------
            await caption(pg, "Paint a shadow across the road", 2600)
            await click(pg, "#roads button", ROAD, wait=1000)
            await click(pg, "#editor button[aria-label='Draw button']", wait=200)
            await pg.keyboard.press("Escape")  # close the brush-size popover
            await pg.mouse.click(5, 600)  # (it can stay open after Escape)
            knum = pg.locator("#k input[type='number']")
            await knum.fill(f"{K:.2f}")
            await knum.press("Enter")
            await pg.wait_for_timeout(300)
            pts, y, left = [], PATCH["y1"], True
            while y <= PATCH["y2"]:
                pts += [(PATCH["x1"], y), (PATCH["x2"], y)] if left else [(PATCH["x2"], y), (PATCH["x1"], y)]
                left, y = not left, y + PATCH["step"]
            xs = [await img_point(pg, "#editor canvas", x, yy) for x, yy in pts]
            await glide(pg, *xs[0])
            await pg.mouse.down()
            for q in xs[1:]:
                await pg.mouse.move(*q, steps=8)
            await pg.mouse.up()
            await pg.wait_for_timeout(250)
            await click(pg, "#cast_btn", wait=300)
            await wait_image(pg, "#v_sh img")
            await pg.wait_for_timeout(500)
            ph = (await pg.locator("#stats .stat .v").first.inner_text()).strip()
            if ph != "1":  # the scripted patch must give exactly one phantom, or this take is not used
                raise Retake(f"phantom count after cast is {ph!r}")
            x, y = await img_point(pg, "#v_sh img", *PHANTOM)
            await glide(pg, x, y, 18)
            await caption(pg, "YOLOP now sees a car in the shadow (red)", 2000)
            await pg.wait_for_timeout(2000)
            if shots:
                await pg.screenshot(path=os.path.join(shots, "1_cast.png"))
            await caption(pg, "Remove the shadow", 2000)
            await click(pg, "#remove_btn", wait=300)
            await wait_image(pg, "#v_out img")
            await pg.wait_for_timeout(500)
            ph = (await pg.locator("#stats .stat .v").first.inner_text()).strip()
            if not ph.endswith("→ 0"):  # the take must show the phantom gone after removal
                raise Retake(f"phantoms after removal: {ph!r}")
            x, y = await img_point(pg, "#v_out img", *PHANTOM)
            await glide(pg, x, y, 18)
            await caption(pg, "The phantom car is gone", 1800)
            await pg.wait_for_timeout(1900)
            if shots:
                await pg.screenshot(path=os.path.join(shots, "2_remove.png"))

            # 2. real roads -----------------------------------------------------------------------
            await click(pg, "button[role='tab']:has-text('Real roads')", wait=700)
            await caption(pg, "Real dash-cam frames: the shadow map is found automatically", 2600)
            await click(pg, "#frames button", 0, wait=900)
            await find_and_remove(pg)
            if shots:
                await pg.screenshot(path=os.path.join(shots, "3_real.png"))
            await caption(pg, "Before / after", 1600)
            await wipe(pg)
            await pg.wait_for_timeout(500)
            t_poster = time.monotonic() - t_start
            await pg.wait_for_timeout(500)
            if shots:
                await pg.screenshot(path=os.path.join(shots, "4_wipe.png"))
            for n, cap in ((1, "Another road"),):
                await caption(pg, cap, 1500)
                await click(pg, "#frames button", n, wait=1100)
                await find_and_remove(pg, captions=False)
                await wipe(pg, (0.6, 0.25), steps=24)
                await pg.wait_for_timeout(700)
                if shots:
                    await pg.screenshot(path=os.path.join(shots, f"{4 + n}_real.png"))
        except Retake:
            await ctx.close()
            await b.close()
            raise
        except Exception:
            await pg.screenshot(path=os.path.join(shots or OUT, "record_error.png"))
            raise
        vid = pg.video
        if not shots:
            await pg.wait_for_timeout(300)
        await ctx.close()
        await b.close()
    if shots:
        return None
    webm = await vid.path()
    os.makedirs(OUT, exist_ok=True)
    mp4 = os.path.join(OUT, "osr_live_demo.mp4")
    subprocess.run([FF, "-y", "-loglevel", "error", "-ss", f"{lead:.2f}", "-i", webm, "-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-preset", "slow",
                    "-crf", "20", "-movflags", "+faststart", mp4], check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    poster = os.path.join(OUT, "poster_live.png")
    subprocess.run([FF, "-y", "-loglevel", "error", "-ss", f"{t_poster - lead:.2f}", "-i", mp4, "-frames:v", "1", poster], check=True)
    print("wrote", mp4, round(os.path.getsize(mp4) / 1e6, 1), "MB; poster", poster)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:7860")
    ap.add_argument("--shots", default="", help="take screenshots instead of recording (review mode)")
    a = ap.parse_args()
    if a.shots:
        os.makedirs(a.shots, exist_ok=True)
    for attempt in range(5):
        try:
            asyncio.run(run(a.url, a.shots))
            return
        except Retake as e:
            print("retake:", e)
    raise SystemExit("no clean take in 5 attempts")


if __name__ == "__main__":
    main()
