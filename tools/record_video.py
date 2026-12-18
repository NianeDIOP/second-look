"""
Record the silent screen clips of the demo video, in 1920x1080, timed to
docs/VIDEO_SCRIPT.md. Your own voice is recorded separately and laid on top.

Frames come from the browser's screencast (sharp text, no compression on
capture), then ffmpeg turns each scene into a constant 30 fps H.264 clip.

Usage:
    python tools/record_video.py [--url URL] [--photo your_pet.jpg] [--only 3]

Output: video/scene_<n>.mp4 and video/second_look_silent.mp4 (all scenes joined).
"""

import argparse
import base64
import json
import shutil
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "video"
SLIDES = (ROOT / "tools" / "video_slides.html").as_uri()
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# fictional donors for the ledger scene, marked as simulated in the app
LEDGER_SEED = """
localStorage.setItem("second-look-v1", JSON.stringify({pets: [], tx: [
  {id: "SL-3F2A91C0", petId: "bruno", pet: "Bruno", from: "Aina", at: Date.now() - 864e5 * 2, total: 800, fee: 53, petfinder: 49, shelters: 698},
  {id: "SL-77B0E1D4", petId: "salji", pet: "Salji", from: "Anonymous", at: Date.now() - 864e5, total: 300, fee: 39, petfinder: 52, shelters: 209},
  {id: "SL-0C5D8E62", petId: "abu", pet: "Abu", from: "Daniel", at: Date.now() - 36e5, total: 500, fee: 45, petfinder: 51, shelters: 404}]}));
"""

CURSOR = """
addEventListener("DOMContentLoaded", () => {
  if (location.protocol === "file:") return;  // no cursor on the slides
  const c = document.createElement("div");
  c.id = "vc";
  c.innerHTML = '<svg width="28" height="34" viewBox="0 0 28 34"><path d="M2 2v26l7-6 5 10 5-2-5-10h10z" fill="#17202b" stroke="#fff" stroke-width="2.2" stroke-linejoin="round"/></svg>';
  Object.assign(c.style, {position: "fixed", left: "0", top: "0", zIndex: 2147483647, pointerEvents: "none",
    transform: "translate(960px,620px)", transition: "transform .7s cubic-bezier(.3,.7,.2,1)"});
  document.documentElement.append(c);
});
"""


class Recorder:
    def __init__(self, page, name):
        self.page, self.dir = page, OUT / "frames" / name
        shutil.rmtree(self.dir, ignore_errors=True)
        self.dir.mkdir(parents=True)
        self.frames, self.cdp = [], page.context.new_cdp_session(page)
        self.cdp.on("Page.screencastFrame", self.on_frame)

    def on_frame(self, ev):
        path = self.dir / f"{len(self.frames):05d}.jpg"
        path.write_bytes(base64.b64decode(ev["data"]))
        self.frames.append((time.perf_counter(), path))
        self.cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})

    def __enter__(self):
        self.t0 = time.perf_counter()
        self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 96, "maxWidth": 1920, "maxHeight": 1080})
        return self

    def __exit__(self, *exc):
        self.page.wait_for_timeout(300)
        self.cdp.send("Page.stopScreencast")
        self.t1 = time.perf_counter()

    def encode(self, dst):
        """Frames arrive only when the screen changes: hold each one until the next."""
        if not self.frames:
            raise RuntimeError(f"no frames in {self.dir}")
        lines = []
        for (t, p), nxt in zip(self.frames, self.frames[1:] + [(self.t1, None)]):
            lines += [f"file '{p.as_posix()}'", f"duration {max(nxt[0] - t, 0.001):.4f}"]
        lines.append(f"file '{self.frames[-1][1].as_posix()}'")
        (self.dir / "list.txt").write_text("\n".join(lines), encoding="utf-8")
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(self.dir / "list.txt"),
                        "-vf", "scale=1920:1080:flags=lanczos,fps=30,format=yuv420p", "-c:v", "libx264", "-preset", "slow",
                        "-crf", "16", "-movflags", "+faststart", str(dst)], check=True)
        return self.t1 - self.t0


def point(page, selector, click=True, pause=350):
    """Glide the visible cursor to an element, then click it."""
    box = page.locator(selector).first.bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.evaluate(f"document.getElementById('vc').style.transform='translate({x - 4}px,{y - 3}px)'")
    page.wait_for_timeout(800)
    if click:
        page.locator(selector).first.click()
    page.wait_for_timeout(pause)


def smooth_scroll(page, to, ms):
    page.evaluate("""([to, ms]) => new Promise(done => {
        const from = scrollY, t0 = performance.now();
        const step = t => { const k = Math.min(1, (t - t0) / ms), e = k < .5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2;
          scrollTo(0, from + (to - from) * e); k < 1 ? requestAnimationFrame(step) : done(); };
        requestAnimationFrame(step); })""", [to, ms])


def hold_until(page, start, seconds):
    """Keep the scene on screen until it reaches its planned length."""
    left = seconds - (time.perf_counter() - start)
    if left > 0:
        page.wait_for_timeout(int(left * 1000))


# ------------------------------------------------------------------ scenes

def s1_hook(page, url, _):
    page.goto(url + "#help")
    page.wait_for_selector(".feature h1")
    return 16, lambda t: (page.wait_for_timeout(6000), point(page, ".feature .num", click=False), hold_until(page, t, 16))


def s2_wall(page, url, _):
    page.goto(url + "#help")
    page.wait_for_selector(".wall article")

    def run(t):
        page.wait_for_timeout(1500)
        smooth_scroll(page, 640, 3500)
        page.wait_for_timeout(5500)
        smooth_scroll(page, 1180, 3500)
        page.wait_for_timeout(4000)
        smooth_scroll(page, 0, 2500)
        hold_until(page, t, 22)
    return 22, run


def s3_donor(page, url, _):
    page.goto(url + "#help")
    page.wait_for_selector(".feature .go")

    def run(t):
        page.wait_for_timeout(1500)
        point(page, ".feature .go")
        page.wait_for_selector("#payGo")
        point(page, "#payName")
        page.keyboard.type("Aina", delay=130)
        point(page, "#payExtra", click=False)
        page.select_option("#payExtra", "500")
        page.wait_for_timeout(3500)
        point(page, "#payGo", pause=200)
        page.wait_for_selector("#packSave")
        page.wait_for_timeout(3000)
        for kind in ("poster", "post", "story"):
            point(page, f"[data-kind={kind}]", pause=2600)
        point(page, "#packZoom", click=False)
        page.locator("#packZoom").fill("1.3")
        page.locator("#packZoom").dispatch_event("input")
        page.wait_for_timeout(1500)
        point(page, "#packSave", click=False)
        hold_until(page, t, 32)
    return 32, run


def s4_check(page, url, photo):
    page.goto(url + "#check")
    page.wait_for_selector("#f_name")
    # load the photo model before the clip starts, so nobody watches a progress bar
    page.evaluate("Model.loadVision()")

    def run(t):
        page.wait_for_timeout(1200)
        point(page, "#drop", click=False)
        page.set_input_files("#files", [photo])
        page.wait_for_function("photos.length === 1 && !adding", timeout=60000)
        page.wait_for_timeout(2500)
        point(page, "#f_name")
        page.keyboard.type("Biscuit", delay=140)
        point(page, "#f_Age")
        page.keyboard.press("Control+A")
        page.keyboard.type("30", delay=160)
        page.wait_for_timeout(2500)
        point(page, "#result .num", click=False, pause=4500)
        point(page, "#result ul", click=False, pause=5000)
        point(page, "[data-list]", click=False)
        hold_until(page, t, 32)
    return 32, run


def slide(name, seconds):
    def scene(page, url, _):
        page.goto(f"{SLIDES}#{name}")
        page.wait_for_timeout(300)
        page.evaluate("dispatchEvent(new HashChangeEvent('hashchange'))")  # restart the bar animation
        return seconds, lambda t: hold_until(page, t, seconds)
    return scene


def s7_ledger(page, url, _):
    page.goto(url + "#money")
    page.wait_for_selector("#ledger tbody tr")

    def run(t):
        page.wait_for_timeout(5000)
        smooth_scroll(page, 520, 2500)
        page.wait_for_timeout(4000)
        smooth_scroll(page, 0, 1500)
        hold_until(page, t, 14)
    return 14, run


SCENES = [("1_hook", s1_hook), ("2_wall", s2_wall), ("3_donor", s3_donor), ("4_check", s4_check),
          ("5_evidence", slide("evidence", 25)), ("6_honesty", slide("honesty", 18)),
          ("7_ledger", s7_ledger), ("8_cost", slide("cost", 9)), ("9_end", slide("end", 6))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="https://second-look-8ru.pages.dev/")
    ap.add_argument("--photo", help="a photo of a dog or cat you own or may use")
    ap.add_argument("--only", type=int, help="record only scene number N")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    clips, timings, total = [], [], 0
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge")
        for n, (name, scene) in enumerate(SCENES, 1):
            if args.only and n != args.only:
                continue
            if name == "4_check" and not args.photo:
                print("scene 4 skipped: pass --photo with a picture of your own pet")
                continue
            ctx = browser.new_context(viewport={"width": 1600, "height": 900}, device_scale_factor=1.2,
                                      color_scheme="light", accept_downloads=True)
            ctx.add_init_script(CURSOR)
            if name == "7_ledger":
                ctx.add_init_script(LEDGER_SEED)
            page = ctx.new_page()
            seconds, run = scene(page, args.url, args.photo)
            page.wait_for_timeout(1200)  # fonts and images settle before the clip starts
            rec = Recorder(page, name)
            with rec:
                run(time.perf_counter())
            dst = OUT / f"scene_{name}.mp4"
            length = rec.encode(dst)
            clips.append(dst)
            timings.append({"scene": name, "start": round(total, 2), "length": round(length, 2)})
            total += length
            print(f"{dst.name}: {length:.1f}s (planned {seconds}s), {len(rec.frames)} frames")
            ctx.close()
        browser.close()

    if len(clips) > 1:
        (OUT / "clips.txt").write_text("\n".join(f"file '{c.as_posix()}'" for c in clips), encoding="utf-8")
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(OUT / "clips.txt"),
                        "-c", "copy", str(OUT / "second_look_silent.mp4")], check=True)
        print(f"second_look_silent.mp4: {total:.0f}s in total")
    # read by tools/video_prompter.html (a script file, so it also works from file://)
    (OUT / "timings.js").write_text("window.TIMINGS = " + json.dumps(timings, indent=1) + ";\n", encoding="utf-8")


if __name__ == "__main__":
    main()
