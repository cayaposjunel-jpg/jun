#!/usr/bin/env python3
"""vidtool - builds the 15 s, 9:16 "Tommy and the baby dragon" cartoon.

  python vidtool.py all                 # audio + frames + mux -> out/tommy_dragon.mp4
  python vidtool.py audio               # only the sound track  -> out/audio.wav
  python vidtool.py still 0.5 6.9 12.5  # preview frames at those seconds -> out/still_*.jpg

The picture is a deterministic WebGL2 scene (scene/index.html) captured frame by
frame in headless Chromium and encoded by ffmpeg. The sound is synthesised in
numpy (sfx.py). Needs: python3, numpy, playwright (+ chromium), ffmpeg.
Set CHROME_PATH to use an existing Chrome/Chromium instead of Playwright's.
"""
import argparse, base64, json, os, pathlib, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "out"
FPS = 30
CHROME_ARGS = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
               "--ignore-gpu-blocklist", "--no-sandbox", "--hide-scrollbars", "--disable-dev-shm-usage"]


def open_page(pw, w, h, voice):
    kw = {"args": CHROME_ARGS, "headless": True}
    if os.environ.get("CHROME_PATH"):
        kw["executable_path"] = os.environ["CHROME_PATH"]
    browser = pw.chromium.launch(**kw)
    page = browser.new_page(viewport={"width": w, "height": h})
    page.on("console", lambda m: print("[page]", m.text, flush=True) if m.type in ("error", "warning") else None)
    page.on("pageerror", lambda e: print("[page error]", e, flush=True))
    page.goto((ROOT / "scene" / "index.html").as_uri() + f"?w={w}&h={h}")
    page.wait_for_function("window.READY === true", timeout=120000)
    if voice:
        page.evaluate("v => { window.VOICE = v; }", voice)
    return browser, page


def jpeg_bytes(page, frame, sub, quality=0.93):
    page.evaluate("([f, s]) => window.renderFrame(f, s)", [frame, sub])
    data = page.evaluate("q => window.frameJPEG(q)", quality)
    return base64.b64decode(data.split(",", 1)[1])


def load_voice():
    p = OUT / "voice_env.json"
    return json.loads(p.read_text()) if p.exists() else None


def cmd_audio(args):
    import sfx
    OUT.mkdir(exist_ok=True)
    env = sfx.build_audio(OUT / "audio.wav", ROOT / "assets")
    p = OUT / "voice_env.json"
    if env:
        p.write_text(json.dumps(env))
    elif p.exists():
        p.unlink()


def cmd_still(args):
    from playwright.sync_api import sync_playwright
    OUT.mkdir(exist_ok=True)
    with sync_playwright() as pw:
        browser, page = open_page(pw, args.w, args.h, load_voice())
        for t in args.times:
            f = int(round(float(t) * FPS))
            (OUT / f"still_{float(t):06.2f}.jpg").write_bytes(jpeg_bytes(page, f, args.sub))
            print("still", t, flush=True)
        browser.close()


def cmd_render(args):
    from playwright.sync_api import sync_playwright
    OUT.mkdir(exist_ok=True)
    tmp = OUT / "silent_tmp.mp4"
    final = OUT / "silent.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg", "-i", "-",
                           "-c:v", "libx264", "-preset", args.preset, "-crf", str(args.crf), "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)
    t0 = time.time()
    with sync_playwright() as pw:
        browser, page = open_page(pw, args.w, args.h, load_voice())
        total = 450 if not args.frames else args.frames
        for f in range(total):
            ff.stdin.write(jpeg_bytes(page, f, args.sub))
            if f % 25 == 0:
                print(f"frame {f}/{total}  {time.time() - t0:.0f}s", flush=True)
        browser.close()
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("ffmpeg failed while encoding the frames")
    tmp.replace(final)
    print("wrote", final)


def cmd_mux(args):
    silent, audio = OUT / "silent.mp4", OUT / "audio.wav"
    tmp = OUT / "mux_tmp.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(silent), "-i", str(audio), "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", "15", str(tmp)], check=True)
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
        p.add_argument("--sub", type=int, default=3, help="motion-blur sub-samples per frame")
        p.add_argument("--crf", type=int, default=18)
        p.add_argument("--preset", default="veryfast")
        p.add_argument("--frames", type=int, default=0, help="render only the first N frames (testing)")
        p.add_argument("--name", default="tommy_dragon.mp4")
    for name, fn in (("audio", cmd_audio), ("render", cmd_render), ("mux", cmd_mux), ("all", cmd_all)):
        sp = sub.add_parser(name)
        common(sp)
        sp.set_defaults(fn=fn)
    s = sub.add_parser("still")
    s.add_argument("times", nargs="+")
    s.add_argument("--w", type=int, default=540)
    s.add_argument("--h", type=int, default=960)
    s.add_argument("--sub", type=int, default=1)
    s.set_defaults(fn=cmd_still)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
