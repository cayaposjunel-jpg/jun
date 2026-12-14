#!/usr/bin/env python3
"""film.py - renders "Minahal kita, pero iniwan mo ako" (index.html) to a 9:16 MP4.

  python film.py all                  # voices -> audio -> frames -> mp4 (out/minahal_kita.mp4)
  python film.py preview              # voices + audio only -> out/audio_preview.mp3 (3 minutes, no frames)
  python film.py script               # list the spoken lines found in index.html -> build/script.json
  python film.py voices [--engine auto|edge|espeak|synth]
  python film.py audio                # piano, rain, SFX and the voices mixed offline -> build/audio.wav
  python film.py render [--jobs 3]    # frames -> build/silent.mp4 (several browsers at once)
  python film.py mux                  # silent.mp4 + audio.wav -> out/minahal_kita.mp4
  python film.py still 3 15 40 70     # preview frames at those seconds -> out/still_*.jpg

How it works: index.html is the same page that plays in a browser, but with ?render it
becomes a fixed-step (1/30 s), seeded simulation. The length of every spoken line comes
from the real audio, the mouths follow that audio's loudness, and the faces follow the
emotion written for each line (EMO_MAP in index.html). Frames are drawn in headless
Chromium (software WebGL), the music and sound effects are mixed in an OfflineAudioContext
in the same page, and ffmpeg joins picture and sound.

Voices: edge-tts, fil-PH-AngeloNeural for Mark, Josh and Carlo (pitch and speed differ) and
fil-PH-BlessicaNeural for Anna. Every line is spoken clause by clause (split at , . ? ! ...)
with its own pitch, speed and volume for the emotion of the line, and the pauses between the
clauses are put in by this script, so commas and full stops are heard as real pauses.
--engine auto falls back to espeak-ng (robotic) if edge-tts is not reachable.
--engine synth makes stand-in "voices" only to test the pipeline offline.
"""
import argparse, asyncio, base64, functools, http.server, json, os, pathlib, re, subprocess, sys, threading, time, wave
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
BUILD = ROOT / "build"
OUT = ROOT / "out"
FPS = 30
SR = 44100
TAIL = 45  # black frames after the film ends
CHROME_ARGS = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
               "--ignore-gpu-blocklist", "--no-sandbox", "--hide-scrollbars", "--disable-dev-shm-usage",
               "--autoplay-policy=no-user-gesture-required"]

# character -> (edge-tts voice, base pitch Hz, base rate %, espeak pitch 0-99, synth pitch Hz)
VOICES = {
    "mark":  ("fil-PH-AngeloNeural",   -6, -4, 38, 118),
    "carlo": ("fil-PH-AngeloNeural",  -16,  0, 22, 96),
    "josh":  ("fil-PH-AngeloNeural",  +12, +8, 58, 140),
    "anna":  ("fil-PH-BlessicaNeural",  0,  0, 78, 215),
}

# how a line is felt -> how it is spoken. rate %, pitch Hz, volume %, loudness dB, pause multiplier, sniffles in the pauses
EMOTION = {
    "hurt":        dict(rate=-9,  pitch=-4, vol=-5,  gain=-1.0, pause=1.3),
    "plead":       dict(rate=-5,  pitch=+3, vol=+2,  gain=+1.0, pause=1.2, sniff=1),
    "shock":       dict(rate=-2,  pitch=+7, vol=+4,  gain=+1.5, pause=1.0),
    "accuse":      dict(rate=+3,  pitch=+4, vol=+10, gain=+2.5, pause=0.8),
    "grief":       dict(rate=-15, pitch=-7, vol=-10, gain=-3.0, pause=1.7, sniff=1),
    "bittersweet": dict(rate=-13, pitch=-3, vol=-7,  gain=-2.5, pause=1.5),
    "hope":        dict(rate=-4,  pitch=+1, vol=-2,  gain=-0.5, pause=1.2),
    "cold":        dict(rate=0,   pitch=-4, vol=-5,  gain=-1.5, pause=1.1),
    "snap":        dict(rate=+11, pitch=+8, vol=+14, gain=+3.5, pause=0.6),
    "tired":       dict(rate=-12, pitch=-6, vol=-10, gain=-3.0, pause=1.6),
    "sorry":       dict(rate=-3,  pitch=+2, vol=-5,  gain=-1.5, pause=1.2),
    "calm":        dict(rate=-3,  pitch=-2, vol=-1,  gain=0.0,  pause=1.1),
    "gentle":      dict(rate=-8,  pitch=-3, vol=-3,  gain=-1.0, pause=1.3),
    "firm":        dict(rate=-9,  pitch=-5, vol=+3,  gain=+1.0, pause=1.5),
    "warm":        dict(rate=-4,  pitch=0,  vol=-1,  gain=0.0,  pause=1.1),
    "cheer":       dict(rate=+8,  pitch=+7, vol=+9,  gain=+2.5, pause=0.7),
    "":            dict(rate=0,   pitch=0,  vol=0,   gain=0.0,  pause=1.0),
}
PAUSE = {",": 0.30, ";": 0.40, ".": 0.55, "?": 0.50, "!": 0.45, "…": 0.65, "": 0.0}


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


def _read_wav(path):
    with wave.open(str(path), "rb") as w:
        n, ch = w.getnframes(), w.getnchannels()
        x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float64) / 32768
    return x.reshape(-1, ch).mean(axis=1) if ch > 1 else x


def _write_wav(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def _to_wav(src, dst):
    _ffmpeg("-i", str(src), "-ar", str(SR), "-ac", "1", str(dst))


def _trim(x, keep=0.02):
    """Cut the silence at both ends of a clause (keep a few ms so nothing is clipped)."""
    if len(x) == 0:
        return x
    hop = int(SR * 0.01)
    n = len(x) // hop
    if n < 2:
        return x
    rms = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(axis=1))
    live = np.where(rms > max(0.012, rms.max() * 0.04))[0]
    if len(live) == 0:
        return x
    a = max(0, live[0] * hop - int(SR * keep))
    b = min(len(x), (live[-1] + 1) * hop + int(SR * keep))
    return x[a:b]


def clauses(text):
    """Split a line at , . ? ! ; ... -> [(clause text, final punctuation)]"""
    parts = re.findall(r"[^,.;!?…]+[,.;!?…]*", text)
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        m = re.search(r"([,.;!?…]+)$", p)
        punct = m.group(1)[-1] if m else ""
        if "..." in p or "…" in p:
            punct = "…"
        out.append((p, punct))
    return out


def clause_params(who, it, i, n, kind, speed):
    """edge-tts rate %, pitch Hz, volume % for one clause."""
    E = EMOTION.get(it.get("emo", ""), EMOTION[""])
    voice, hz, pct = VOICES[who][:3]
    rate = pct + round((it["r"] - 1) * 100) + speed + E["rate"]
    pitch = hz + round((it["p"] - 1) * 40) + E["pitch"]
    vol = E["vol"]
    if i == 0 and n > 1:
        pitch += 2                      # a line starts a little higher...
    if i == n - 1:
        if kind == "?":
            pitch += 9                  # ...a question lifts at the end
            rate -= 3
        elif kind == "!":
            pitch += 6
            vol += 8
        else:
            pitch -= 3                  # ...and a statement settles down
            if E["pause"] >= 1.5:
                rate -= 4               # sad lines slow down as they end
    elif kind == ",":
        pitch += 1
    rate = int(np.clip(rate, -45, 45))
    pitch = int(np.clip(pitch, -40, 40))
    vol = int(np.clip(vol, -40, 40))
    return voice, rate, pitch, vol


def _edge_clause(text, voice, rate, pitch, vol, dst):
    import edge_tts
    tmp = dst.with_suffix(".mp3")

    async def go():
        await edge_tts.Communicate(text, voice, rate=f"{rate:+d}%", pitch=f"{pitch:+d}Hz", volume=f"{vol:+d}%").save(str(tmp))
    last = None
    for attempt in range(3):
        try:
            asyncio.run(go())
            if tmp.exists() and tmp.stat().st_size > 600:
                _to_wav(tmp, dst)
                tmp.unlink()
                return
        except Exception as e:  # network, 403, no audio
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"edge-tts failed for {text!r}: {last}")


def _espeak_clause(text, who, rate, pitch, vol, dst):
    tmp = dst.with_suffix(".tmp.wav")
    wpm = int(150 * (1 + rate / 100))
    amp = int(np.clip(100 + vol * 2, 40, 200))
    subprocess.run(["espeak-ng", "-v", "fil", "-p", str(int(np.clip(VOICES[who][3] + pitch, 5, 95))), "-s", str(wpm), "-a", str(amp), "-w", str(tmp), text], check=True)
    _to_wav(tmp, dst)
    tmp.unlink()


def _synth_clause(text, who, rate, pitch, vol, dst):
    """Stand-in for speech, to test the pipeline offline: a buzz that opens and closes like syllables."""
    syll = max(2, len(text) // 3)
    dur = syll / (5.2 * (1 + rate / 100)) + 0.15
    t = np.arange(int(dur * SR)) / SR
    f0 = (VOICES[who][4] + pitch * 1.5) * (1 + 0.04 * np.sin(2 * np.pi * 0.7 * t))
    ph = 2 * np.pi * np.cumsum(f0) / SR
    x = sum(np.sin(k * ph) / k for k in range(1, 9))
    am = np.clip(np.sin(np.pi * t * 5.2) ** 2 * (0.6 + 0.4 * np.sin(2 * np.pi * 1.3 * t)), 0, 1)
    am *= np.clip(t / 0.05, 0, 1) * np.clip((dur - t) / 0.1, 0, 1)
    _write_wav(dst, x * am * 0.25 * (1 + vol / 100))


def _env(x, dur):
    hop = SR / FPS
    nf = int(np.ceil(dur * FPS)) + 1
    rms = np.array([np.sqrt(np.mean(x[int(i * hop):int((i + 1) * hop)] ** 2)) if int(i * hop) < len(x) else 0 for i in range(nf)])
    live = rms[rms > 1e-4]
    ref = np.percentile(live, 90) if len(live) else 1.0
    env = np.clip(rms / (ref + 1e-9), 0, 1.0) ** 0.8
    env = np.convolve(env, [0.25, 0.5, 0.25], mode="same")
    return [round(float(v), 3) for v in env]


def build_line(it, engine, speed, vdir):
    """One spoken line = its clauses with real pauses between them, levelled for its emotion."""
    who, key = it["who"], it["key"]
    E = EMOTION.get(it.get("emo", ""), EMOTION[""])
    cl = clauses(it["text"])
    pieces, segs, sn = [np.zeros(int(SR * 0.05))], [], []
    t = 0.05
    for i, (txt, kind) in enumerate(cl):
        voice, rate, pitch, vol = clause_params(who, it, i, len(cl), kind, speed)
        wav = vdir / f"{key}_{i}.wav"
        if engine == "edge":
            _edge_clause(txt, voice, rate, pitch, vol, wav)
        elif engine == "espeak":
            _espeak_clause(txt, who, rate, pitch, vol, wav)
        else:
            _synth_clause(txt, who, rate, pitch, vol, wav)
        x = _trim(_read_wav(wav))
        wav.unlink()
        pieces.append(x)
        segs.append({"t0": round(t, 3), "t1": round(t + len(x) / SR, 3), "k": kind, "txt": txt})
        t += len(x) / SR
        if i < len(cl) - 1:
            gap = PAUSE.get(kind, 0.3) * E["pause"]
            pieces.append(np.zeros(int(SR * gap)))
            if E.get("sniff") and gap >= 0.42:
                sn.append(round(t + gap * 0.45, 3))
            t += gap
    x = np.concatenate(pieces + [np.zeros(int(SR * 0.05))])
    live = np.abs(x) > 0.02 * max(1e-6, np.abs(x).max())
    rms = np.sqrt(np.mean(x[live] ** 2)) if live.any() else 1.0
    x = x * (0.115 * 10 ** (E["gain"] / 20) / rms)
    if np.abs(x).max() > 0.9:
        x = np.tanh(x * 1.1) / 1.1
    f = int(SR * 0.008)
    x[:f] *= np.linspace(0, 1, f)
    x[-f:] *= np.linspace(1, 0, f)
    dst = vdir / f"{key}.wav"
    _write_wav(dst, x)
    dur = len(x) / SR
    return {"who": who, "text": it["text"], "emo": it.get("emo", ""), "file": f"voices/{key}.wav", "dur": round(dur, 3),
            "env": _env(x, dur), "segs": segs, "sn": sn}


def cmd_voices(args):
    script = json.loads((BUILD / "script.json").read_text()) if (BUILD / "script.json").exists() and not args.rescript else cmd_script(args)
    vdir = BUILD / "voices"
    vdir.mkdir(parents=True, exist_ok=True)
    engine = args.engine
    if engine == "auto":
        engine = "edge"
        try:
            import edge_tts  # noqa: F401
            _edge_clause("Hello, maririnig mo ba ako?", VOICES["mark"][0], 0, 0, 0, vdir / "_probe.wav")
            (vdir / "_probe.wav").unlink()
        except Exception as e:
            print("edge-tts not available:", e, "-> using espeak-ng", flush=True)
            engine = "espeak"
    print("voice engine:", engine, flush=True)
    lines = {}
    for it in script:
        L = build_line(it, engine, args.speed, vdir)
        lines[it["key"]] = L
        pa = " | ".join(f"{s['txt']}[{s['t1'] - s['t0']:.2f}s]" for s in L["segs"])
        print(f"  {it['key']:>4} {it['who']:<5} {L['emo']:<11} {L['dur']:5.2f}s  {pa}", flush=True)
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
        print(f"film length {frames / FPS + TAIL / FPS:.1f}s ({frames} sim frames)", flush=True)
        (BUILD / "meta.json").write_text(json.dumps({"frames": frames, "fps": FPS}))
        browser, page = open_page(pw, base, "=audio", 360, 640, init=False)
        res = page.evaluate("s => __render.audio(s)", secs)
        browser.close()
    pcm = base64.b64decode(res["b64"])
    with wave.open(str(BUILD / "audio.wav"), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm)
    print(f"wrote build/audio.wav ({res['samples'] / SR:.1f}s)")


def cmd_preview(args):
    cmd_voices(args)
    cmd_audio(args)
    OUT.mkdir(exist_ok=True)
    _ffmpeg("-i", str(BUILD / "audio.wav"), "-af", "afade=t=out:st=%.2f:d=2" % (float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(BUILD / "audio.wav")]).decode()) - 2),
        "-c:a", "libmp3lame", "-q:a", "3", str(OUT / "audio_preview.mp3"))
    print("wrote", OUT / "audio_preview.mp3")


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


def render_chunk(args, a, b, dst):
    """Frames a..b-1 (the sim is run up to frame a first, without drawing) -> one mp4."""
    from playwright.sync_api import sync_playwright
    tmp = pathlib.Path(str(dst) + ".part.mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg", "-i", "-",
                           "-c:v", "libx264", "-preset", args.preset, "-crf", str(args.crf), "-pix_fmt", "yuv420p",
                           "-g", "60", "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)
    srv, base = serve()
    t0 = time.time()
    with sync_playwright() as pw:
        browser, page = open_page(pw, base, "", args.w, args.h)
        page.evaluate("__render.begin()")
        page.evaluate("n => __render.skip(n)", a)
        for f in range(a, b):
            r = page.evaluate("__render.frame(0.92)")
            ff.stdin.write(base64.b64decode(r["d"].split(",", 1)[1]))
            if (f - a) % 120 == 119:
                print(f"[{a}-{b}] {f + 1 - a}/{b - a} frames, {time.time() - t0:.0f}s", flush=True)
        browser.close()
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("ffmpeg failed while encoding the frames")
    tmp.replace(dst)


def cmd_chunk(args):
    render_chunk(args, args.a, args.b, pathlib.Path(args.out))


def total_frames():
    if (BUILD / "meta.json").exists():
        return json.loads((BUILD / "meta.json").read_text())["frames"]
    from playwright.sync_api import sync_playwright
    srv, base = serve()
    with sync_playwright() as pw:
        browser, page = open_page(pw, base, "", 360, 640)
        page.evaluate("__render.begin()")
        n = page.evaluate("__render.total()")
        browser.close()
    return n


def cmd_render(args):
    BUILD.mkdir(exist_ok=True)
    n = total_frames() + TAIL
    if args.frames:
        n = min(n, args.frames)
    jobs = max(1, min(args.jobs, n // 200 or 1))
    cuts = [round(n * i / jobs) for i in range(jobs + 1)]
    t0 = time.time()
    procs, parts = [], []
    for i in range(jobs):
        part = BUILD / f"chunk_{i}.mp4"
        parts.append(part)
        cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), "chunk", "--a", str(cuts[i]), "--b", str(cuts[i + 1]), "--out", str(part),
               "--w", str(args.w), "--h", str(args.h), "--crf", str(args.crf), "--preset", args.preset]
        procs.append(subprocess.Popen(cmd))
    codes = [p.wait() for p in procs]
    if any(codes):
        sys.exit(f"a render worker failed: {codes}")
    lst = BUILD / "chunks.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in parts))
    tmp = BUILD / "silent_tmp.mp4"
    _ffmpeg("-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(tmp))
    tmp.replace(BUILD / "silent.mp4")
    for p in parts:
        p.unlink()
    print(f"wrote build/silent.mp4 ({n} frames, {n / FPS:.1f}s) in {time.time() - t0:.0f}s with {jobs} browsers")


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

    def common(p):
        p.add_argument("--w", type=int, default=720)
        p.add_argument("--h", type=int, default=1280)
        p.add_argument("--crf", type=int, default=20)
        p.add_argument("--preset", default="veryfast")
        p.add_argument("--name", default="minahal_kita.mp4")
        p.add_argument("--frames", type=int, default=0, help="render only the first N frames (testing)")
        p.add_argument("--jobs", type=int, default=2, help="browsers rendering different parts of the film at once")
        p.add_argument("--engine", default="auto", choices=["auto", "edge", "espeak", "synth"])
        p.add_argument("--speed", type=int, default=6, help="speech rate offset in percent")
        p.add_argument("--rescript", action="store_true", help="re-read the lines from index.html")
    for name, fn in (("script", cmd_script), ("voices", cmd_voices), ("audio", cmd_audio), ("preview", cmd_preview),
                     ("render", cmd_render), ("mux", cmd_mux), ("all", cmd_all)):
        sp = sub.add_parser(name)
        common(sp)
        sp.set_defaults(fn=fn)
    c = sub.add_parser("chunk")
    common(c)
    c.add_argument("--a", type=int, required=True)
    c.add_argument("--b", type=int, required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(fn=cmd_chunk)
    s = sub.add_parser("still")
    s.add_argument("times", nargs="+")
    s.add_argument("--w", type=int, default=540)
    s.add_argument("--h", type=int, default=960)
    s.set_defaults(fn=cmd_still)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
