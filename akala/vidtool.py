#!/usr/bin/env python3
"""vidtool - renders "Akala Ko Ako Lang, Pero May Kasama Ka Na Palang Iba" (9:16 2D stickman cartoon).

  python akala/vidtool.py all                # audio + timeline + frames + mux -> akala/out/akala_ko_ako_lang.mp4
  python akala/vidtool.py audio              # timeline.json + audio.wav only
  python akala/vidtool.py still 3 15 28 44   # preview frames at those seconds -> akala/out/still_*.jpg

The picture is a deterministic canvas scene (scene.html) captured frame by frame in headless Chromium and
encoded by ffmpeg. The speech comes from espeak-ng (Filipino voice) unless you drop your own takes in
akala/assets/voice_<scene>_<line>.(wav|mp3|m4a|ogg), e.g. voice_1_1.mp3 is scene 1, line 1.
Needs: python3, numpy, playwright (+chromium), ffmpeg (espeak-ng optional). CHROME_PATH uses an existing browser.
"""
import argparse, base64, json, os, pathlib, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "out"
FPS = 30
CHROME_ARGS = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
               "--ignore-gpu-blocklist", "--no-sandbox", "--hide-scrollbars", "--disable-dev-shm-usage"]


def timeline():
    p = OUT / "timeline.json"
    if p.exists():
        return json.loads(p.read_text())
    import audio
    tl, _ = audio.build_timeline(want_audio=False)
    return tl


def open_page(pw, w, h, tl):
    kw = {"args": CHROME_ARGS, "headless": True}
    if os.environ.get("CHROME_PATH"):
        kw["executable_path"] = os.environ["CHROME_PATH"]
    browser = pw.chromium.launch(**kw)
    page = browser.new_page(viewport={"width": w, "height": h})
    page.on("console", lambda m: print("[page]", m.text, flush=True) if m.type in ("error", "warning") else None)
    page.on("pageerror", lambda e: print("[page error]", e, flush=True))
    page.goto((ROOT / "scene.html").as_uri() + f"?w={w}&h={h}")
    page.wait_for_function("window.READY === true", timeout=60000)
    page.evaluate("t => { window.TIMELINE = t; }", tl)
    return browser, page


def jpeg_bytes(page, frame, quality=0.92):
    page.evaluate("f => window.renderFrame(f)", frame)
    data = page.evaluate("q => window.frameJPEG(q)", quality)
    return base64.b64decode(data.split(",", 1)[1])


def cmd_audio(args):
    import audio
    OUT.mkdir(exist_ok=True)
    tl = audio.build(OUT / "audio.wav")
    (OUT / "timeline.json").write_text(json.dumps(tl))
    print(f"timeline: {tl['total']:.1f}s, voices={'yes' if tl['has_voice'] else 'NO (espeak-ng missing)'}")
    for i, s in enumerate(tl["scenes"], 1):
        print(f"  scene {i}: {s['start']:.1f}s + {s['dur']:.1f}s  {s['name']}")


def cmd_still(args):
    from playwright.sync_api import sync_playwright
    OUT.mkdir(exist_ok=True)
    tl = timeline()
    with sync_playwright() as pw:
        browser, page = open_page(pw, args.w, args.h, tl)
        for t in args.times:
            f = int(round(float(t) * FPS))
            (OUT / f"still_{float(t):06.2f}.jpg").write_bytes(jpeg_bytes(page, f))
            print("still", t, flush=True)
        browser.close()


def cmd_render(args):
    from playwright.sync_api import sync_playwright
    OUT.mkdir(exist_ok=True)
    tl = timeline()
    total = args.frames or int(tl["total"] * FPS)
    tmp, final = OUT / "silent_tmp.mp4", OUT / "silent.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg", "-i", "-",
                           "-c:v", "libx264", "-preset", args.preset, "-crf", str(args.crf), "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)
    t0 = time.time()
    with sync_playwright() as pw:
        browser, page = open_page(pw, args.w, args.h, tl)
        for f in range(total):
            ff.stdin.write(jpeg_bytes(page, f))
            if f % 60 == 0:
                print(f"frame {f}/{total}  {time.time() - t0:.0f}s", flush=True)
        browser.close()
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("ffmpeg failed while encoding the frames")
    tmp.replace(final)
    print("wrote", final)


def cmd_mux(args):
    tl = timeline()
    tmp = OUT / "mux_tmp.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(OUT / "silent.mp4"), "-i", str(OUT / "audio.wav"), "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", f"{tl['total']:.3f}", str(tmp)], check=True)
    tmp.replace(OUT / args.name)
    print("wrote", OUT / args.name)


def cmd_all(args):
    cmd_audio(args)
    cmd_render(args)
    cmd_mux(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--w", type=int, default=1080)
        p.add_argument("--h", type=int, default=1920)
        p.add_argument("--crf", type=int, default=18)
        p.add_argument("--preset", default="veryfast")
        p.add_argument("--frames", type=int, default=0, help="render only the first N frames (testing)")
        p.add_argument("--name", default="akala_ko_ako_lang.mp4")
    for name, fn in (("audio", cmd_audio), ("render", cmd_render), ("mux", cmd_mux), ("all", cmd_all)):
        sp = sub.add_parser(name)
        common(sp)
        sp.set_defaults(fn=fn)
    s = sub.add_parser("still")
    s.add_argument("times", nargs="+")
    s.add_argument("--w", type=int, default=540)
    s.add_argument("--h", type=int, default=960)
    s.set_defaults(fn=cmd_still)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
