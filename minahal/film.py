#!/usr/bin/env python3
"""film.py - renders "Minahal kita, pero iniwan mo ako" (index.html) to a 9:16 MP4.

  python film.py all                  # script -> voices -> audio -> frames -> mp4 (out/minahal_kita.mp4)
  python film.py script               # list the spoken lines found in index.html -> build/script.json
  python film.py voices [--engine auto|edge|espeak|synth]
                                      # one WAV per line + build/lines.json (durations, mouth envelopes)
  python film.py audio                # piano, rain, SFX and the voices mixed offline -> build/audio.wav
  python film.py render               # frames -> build/silent.mp4
  python film.py mux                  # silent.mp4 + audio.wav -> out/minahal_kita.mp4
  python film.py still 3 15 40 70     # preview frames at those seconds -> out/still_*.jpg

How it works: index.html is the same page that plays in a browser, but with ?render it
becomes a fixed-step (1/30 s), seeded simulation. The length of every spoken line comes
from the real audio file, and the mouths follow that audio's loudness. Frames are drawn in
headless Chromium (software WebGL), the music and sound effects are mixed in an
OfflineAudioContext in the same page, and ffmpeg joins the picture and the sound.

Voices: edge-tts (Microsoft neural voices, needs internet) with fil-PH-AngeloNeural for
Mark, Josh and Carlo (different pitch and speed each) and fil-PH-BlessicaNeural for Anna.
--engine auto falls back to espeak-ng (robotic) if edge-tts is not reachable.
--engine synth makes stand-in "voices" (buzz with syllable rhythm) only to test the pipeline.

Needs: python3, numpy, playwright (+ chromium), ffmpeg, and edge-tts or espeak-ng for voices.
Set CHROME_PATH to use an existing Chrome/Chromium instead of Playwright's.
"""
import argparse, asyncio, base64, functools, http.server, json, os, pathlib, subprocess, sys, threading, time, wave
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
BUILD = ROOT / "build"
OUT = ROOT / "out"
FPS = 30
CHROME_ARGS = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
               "--ignore-gpu-blocklist", "--no-sandbox", "--hide-scrollbars", "--disable-dev-shm-usage",
               "--autoplay-policy=no-user-gesture-required"]

# character -> (edge-tts voice, base pitch in Hz, base rate in %, espeak pitch 0-99, synth pitch Hz)
VOICES = {
    "mark":  ("fil-PH-AngeloNeural",   -6, -4, 38, 118),
    "carlo": ("fil-PH-AngeloNeural",  -16,  0, 22, 96),
    "josh":  ("fil-PH-AngeloNeural",  +12, +8, 58, 140),
    "anna":  ("fil-PH-BlessicaNeural",  0,  0, 78, 215),
}


# ------------------------------------------------------------------ browser
class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def serve():
    handler = functools.partial(_Quiet, directory=str(ROOT))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


def open_page(pw, base, mode, w, h, init=True):
    kw = {"args": CHROME_ARGS, "headless": True}
    if os.environ.get("CHROME_PATH"):
        kw["executable_path"] = os.environ["CHROME_PATH"]
    browser = pw.chromium.launch(**kw)
    page = browser.new_page(viewport={"width": w, "height": h}, device_scale_factor=1)
    page.on("console", lambda m: print("[page]", m.text, flush=True)
            if m.type == "error" and "ERR_" not in m.text and "Failed to load resource" not in m.text else None)
    page.on("pageerror", lambda e: print("[page error]", e, flush=True))
    page.goto(f"{base}/index.html?render{mode}")
    page.wait_for_function("window.READY === true", timeout=120000)
    if init:
        page.evaluate("__render.init()")
    return browser, page


# ------------------------------------------------------------------ script
def cmd_script(args):
    from playwright.sync_api import sync_playwright
    BUILD.mkdir(exist_ok=True)
    srv, base = serve()
    with sync_playwright() as pw:
        browser, page = open_page(pw, base, "", 360, 640, init=False)
        lines = page.evaluate("__render.lines()")
        browser.close()
    (BUILD / "script.json").write_text(json.dumps(lines, ensure_ascii=False, indent=1))
    print(f"{len(lines)} spoken lines -> build/script.json")
    return lines


# ------------------------------------------------------------------ voices
def _ffmpeg(*a):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *a], check=True)


def _clean_to_wav(src, dst):
    """Trim silence at both ends, level the loudness, 44.1 kHz mono WAV."""
    trim = "silenceremove=start_periods=1:start_threshold=-48dB:start_silence=0.04"
    af = f"{trim},areverse,{trim},areverse,loudnorm=I=-17:TP=-2:LRA=9"
    try:
        _ffmpeg("-i", str(src), "-af", af, "-ar", "44100", "-ac", "1", str(dst))
    except subprocess.CalledProcessError:
        _ffmpeg("-i", str(src), "-af", f"{trim},areverse,{trim},areverse", "-ar", "44100", "-ac", "1", str(dst))


def _edge_line(who, text, r, p, speed, dst):
    import edge_tts
    voice, hz, pct = VOICES[who][:3]
    rate = pct + round((r - 1) * 100) + speed
    pitch = hz + round((p - 1) * 40)
    tmp = dst.with_suffix(".mp3")

    async def go():
        await edge_tts.Communicate(text, voice, rate=f"{rate:+d}%", pitch=f"{pitch:+d}Hz").save(str(tmp))
    last = None
    for attempt in range(3):
        try:
            asyncio.run(go())
            if tmp.exists() and tmp.stat().st_size > 800:
                _clean_to_wav(tmp, dst)
                tmp.unlink()
                return
        except Exception as e:  # network, 403, no audio
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"edge-tts failed for {who}: {last}")


def _espeak_line(who, text, r, p, speed, dst):
    tmp = dst.with_suffix(".tmp.wav")
    wpm = int(150 * r * (1 + speed / 100))
    subprocess.run(["espeak-ng", "-v", "fil", "-p", str(VOICES[who][3]), "-s", str(wpm), "-w", str(tmp), text], check=True)
    _clean_to_wav(tmp, dst)
    tmp.unlink()


def _synth_line(who, text, r, p, speed, dst):
    """Stand-in for speech, to test the pipeline offline: a buzz that opens and closes like syllables."""
    sr = 44100
    syll = max(2, len(text) // 3)
    dur = syll / (5.2 * r * (1 + speed / 100)) + 0.25
    t = np.arange(int(dur * sr)) / sr
    f0 = VOICES[who][4] * p * (1 + 0.04 * np.sin(2 * np.pi * 0.7 * t))
    ph = 2 * np.pi * np.cumsum(f0) / sr
    x = sum(np.sin(k * ph) / k for k in range(1, 9))
    am = np.clip(np.sin(np.pi * t * 5.2 * r) ** 2 * (0.6 + 0.4 * np.sin(2 * np.pi * 1.3 * t)), 0, 1)
    am *= np.clip(t / 0.05, 0, 1) * np.clip((dur - t) / 0.12, 0, 1)
    y = (x * am * 0.2 * 32767).astype(np.int16)
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(y.tobytes())


def _wav_info(path):
    with wave.open(str(path), "rb") as w:
        n, sr, ch = w.getnframes(), w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float64) / 32768
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    dur = n / sr
    hop = sr / FPS
    nf = int(np.ceil(dur * FPS)) + 1
    rms = np.array([np.sqrt(np.mean(x[int(i * hop):int((i + 1) * hop)] ** 2)) if int(i * hop) < n else 0 for i in range(nf)])
    ref = np.percentile(rms[rms > 1e-4], 90) if np.any(rms > 1e-4) else 1.0
    env = np.clip(rms / (ref + 1e-9), 0, 1.0) ** 0.8
    env = np.convolve(env, [0.25, 0.5, 0.25], mode="same")
    return dur, [round(float(v), 3) for v in env]


def cmd_voices(args):
    script = json.loads((BUILD / "script.json").read_text()) if (BUILD / "script.json").exists() and not args.rescript else cmd_script(args)
    vdir = BUILD / "voices"
    vdir.mkdir(parents=True, exist_ok=True)
    engine = args.engine
    if engine == "auto":
        engine = "edge"
        try:
            import edge_tts  # noqa: F401
            _edge_line("mark", "Hello, maririnig mo ba ako?", 1, 1, 0, vdir / "_probe.wav")
            (vdir / "_probe.wav").unlink()
        except Exception as e:
            print("edge-tts not available:", e, "-> using espeak-ng", flush=True)
            engine = "espeak"
    fn = {"edge": _edge_line, "espeak": _espeak_line, "synth": _synth_line}[engine]
    print("voice engine:", engine, flush=True)
    lines = {}
    for it in script:
        dst = vdir / f"{it['key']}.wav"
        fn(it["who"], it["text"], it["r"], it["p"], args.speed, dst)
        dur, env = _wav_info(dst)
        lines[it["key"]] = {"who": it["who"], "text": it["text"], "file": f"voices/{it['key']}.wav", "dur": round(dur, 3), "env": env}
        print(f"  {it['key']:>4} {it['who']:<5} {dur:5.2f}s  {it['text'][:52]}", flush=True)
    (BUILD / "lines.json").write_text(json.dumps(lines, ensure_ascii=False))
    print(f"talking time {sum(v['dur'] for v in lines.values()):.1f}s over {len(lines)} lines")


# ------------------------------------------------------------------ audio
def cmd_audio(args):
    from playwright.sync_api import sync_playwright
    BUILD.mkdir(exist_ok=True)
    srv, base = serve()
    with sync_playwright() as pw:
        browser, page = open_page(pw, base, "", 360, 640)
        page.evaluate("__render.begin()")
        frames = page.evaluate("__render.total()")
        browser.close()
        secs = frames / FPS + 3
        print(f"film length {frames / FPS + 1.5:.1f}s ({frames} sim frames)", flush=True)
        browser, page = open_page(pw, base, "=audio", 360, 640, init=False)
        res = page.evaluate("s => __render.audio(s)", secs)
        browser.close()
    pcm = base64.b64decode(res["b64"])
    with wave.open(str(BUILD / "audio.wav"), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(pcm)
    print(f"wrote build/audio.wav ({res['samples'] / 44100:.1f}s)")


# ------------------------------------------------------------------ frames
def cmd_still(args):
    from playwright.sync_api import sync_playwright
    OUT.mkdir(exist_ok=True)
    srv, base = serve()
    with sync_playwright() as pw:
        browser, page = open_page(pw, base, "", args.w, args.h)
        page.evaluate("__render.begin()")
        cur = 0.0
        for t in sorted(float(x) for x in args.times):
            st = page.evaluate("s => __render.seek(s)", t - cur)
            cur = t
            data = page.evaluate("__render.still(0.93)")
            (OUT / f"still_{t:06.2f}.jpg").write_bytes(base64.b64decode(data.split(",", 1)[1]))
            print("still", t, st, flush=True)
        browser.close()


def cmd_render(args):
    from playwright.sync_api import sync_playwright
    BUILD.mkdir(exist_ok=True)
    tmp = BUILD / "silent_tmp.mp4"
    final = BUILD / "silent.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg", "-i", "-",
                           "-c:v", "libx264", "-preset", args.preset, "-crf", str(args.crf), "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)
    srv, base = serve()
    t0 = time.time()
    with sync_playwright() as pw:
        browser, page = open_page(pw, base, "", args.w, args.h)
        page.evaluate("__render.begin()")
        f, end_at = 0, None
        while True:
            r = page.evaluate("__render.frame(0.92)")
            ff.stdin.write(base64.b64decode(r["d"].split(",", 1)[1]))
            if end_at is None and r["s"] == "end":
                end_at = f
            f += 1
            if f % 60 == 0:
                print(f"frame {f}  {f / FPS:.0f}s of film  {time.time() - t0:.0f}s elapsed", flush=True)
            if (end_at is not None and f >= end_at + 45) or (args.frames and f >= args.frames):
                break
        browser.close()
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("ffmpeg failed while encoding the frames")
    tmp.replace(final)
    print(f"wrote {final} ({f} frames, {f / FPS:.1f}s)")


def cmd_mux(args):
    OUT.mkdir(exist_ok=True)
    silent, audio = BUILD / "silent.mp4", BUILD / "audio.wav"
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(silent)]).decode().strip())
    tmp = OUT / "mux_tmp.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(silent), "-i", str(audio), "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-af", f"afade=t=out:st={max(0, dur - 2.0):.2f}:d=2.0",
                    "-t", f"{dur:.3f}", "-movflags", "+faststart", str(tmp)], check=True)
    tmp.replace(OUT / args.name)
    print("wrote", OUT / args.name, f"({dur:.1f}s)")


def cmd_all(args):
    cmd_voices(args)
    cmd_audio(args)
    cmd_render(args)
    cmd_mux(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, voices=False, frames=False):
        p.add_argument("--w", type=int, default=720)
        p.add_argument("--h", type=int, default=1280)
        p.add_argument("--crf", type=int, default=20)
        p.add_argument("--preset", default="veryfast")
        p.add_argument("--name", default="minahal_kita.mp4")
        p.add_argument("--frames", type=int, default=0, help="render only the first N frames (testing)")
        p.add_argument("--engine", default="auto", choices=["auto", "edge", "espeak", "synth"])
        p.add_argument("--speed", type=int, default=8, help="speech rate offset in percent (script lines are slow)")
        p.add_argument("--rescript", action="store_true", help="re-read the lines from index.html")
    for name, fn in (("script", cmd_script), ("voices", cmd_voices), ("audio", cmd_audio), ("render", cmd_render), ("mux", cmd_mux), ("all", cmd_all)):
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
