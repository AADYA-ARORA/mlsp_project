"""Record the live demo (demo/app.py must be running) by driving the UI with Playwright.

    PLAYWRIGHT_BROWSERS_PATH=/mnt/store/aarora24/mlsp_shadow/ms-playwright \
    python scripts/record_live_demo.py [--url http://127.0.0.1:7860] [--shots DIR]

-> results/demo/osr_live_demo.mp4 (1920x1080, H.264) + results/demo/poster_live.png.
Script: a real dash-cam frame -> "Find and remove shadows" reveals the detector's shadows, the road-only shadow map
and our output -> drag the before/after line -> a second frame -> Drive tab, removal toggled off and on.
Captions at the start of each segment are overlaid in the page; a visible cursor is drawn because headless
Chromium shows none. The two frames are the first two gallery frames (demo/core.py: EXAMPLES, picked by eye).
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
        await caption(pg, "1 · A shadow detector finds every shadow", 1500)
    await wait_image(pg, "#v_map img")
    if captions:
        await caption(pg, "2 · Keep only the shadows on the road", 1500)
    await pg.wait_for_function("document.querySelector('#stats .stat') !== null", timeout=30000)
    if captions:
        await caption(pg, "3 · Our model removes them", 1800)
    await pg.wait_for_timeout(1900)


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
        await pg.wait_for_selector("#frames button")
        await pg.wait_for_timeout(4000)
        # one untimed run before the kept part of the video (the first call after page load is slower)
        await pg.locator("#run_btn").click()
        await pg.wait_for_function("document.querySelector('#stats .stat') !== null", timeout=60000)
        await pg.locator("#frames button").nth(2).click()
        await pg.wait_for_timeout(2500)
        await pg.evaluate(CURSOR_JS)
        await pg.mouse.move(960, 600)
        await pg.wait_for_timeout(300)
        lead = time.monotonic() - t_start - 0.3  # trim the page load from the video

        try:
            # 1. a real frame, step by step --------------------------------------------------------
            await caption(pg, "A real dash-cam frame with tree shadows", 2400)
            await click(pg, "#frames button", 0, wait=1800)
            await find_and_remove(pg)
            if shots:
                await pg.screenshot(path=os.path.join(shots, "1_steps.png"))

            # 2. before / after ---------------------------------------------------------------------
            await caption(pg, "Before / after", 1800)
            await drag_slider(pg, 0.5, steps=30, from_frac=0.0)
            await pg.wait_for_timeout(400)
            await drag_slider(pg, 0.85, steps=30, from_frac=0.5)
            await pg.wait_for_timeout(300)
            await drag_slider(pg, 0.3, steps=40, from_frac=0.85)
            await pg.wait_for_timeout(900)
            t_poster = time.monotonic() - t_start
            await pg.wait_for_timeout(800)
            if shots:
                await pg.screenshot(path=os.path.join(shots, "2_wipe.png"))

            # 3. another frame ----------------------------------------------------------------------
            await caption(pg, "Another road", 1600)
            await click(pg, "#frames button", 1, wait=1500)
            await find_and_remove(pg, captions=False)
            x, y = await center(pg, "#stats")
            await glide(pg, x - 200, y, 18)
            await pg.wait_for_timeout(1200)
            if shots:
                await pg.screenshot(path=os.path.join(shots, "3_second.png"))

            # 4. drive ------------------------------------------------------------------------------
            await click(pg, "button[role='tab']:has-text('Drive')", wait=800)
            await caption(pg, "Drive: the same pipeline on a video, live on one GPU", 2800)
            await click(pg, "#play_btn", wait=300)
            await pg.wait_for_timeout(4600)
            if shots:
                await pg.screenshot(path=os.path.join(shots, "4_drive_on.png"))
            await caption(pg, "Removal off …", 1800)
            await click(pg, "#toggle input", wait=300)
            await pg.wait_for_timeout(3300)
            if shots:
                await pg.screenshot(path=os.path.join(shots, "5_drive_off.png"))
            await caption(pg, "… and on again", 1800)
            await click(pg, "#toggle input", wait=300)
            await pg.wait_for_timeout(3300)
            await click(pg, "#stop_btn", wait=500)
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
    asyncio.run(run(a.url, a.shots))

if __name__ == "__main__":
    main()
