"""Timeline + sound track for "Akala Ko Ako Lang" (numpy only, espeak-ng for voices).

build(out_wav, assets_dir) -> timeline dict, also writes <out>/timeline.json
build_timeline(measure)   -> timeline only (no audio); measure(line)->(samples|None, seconds)

The timeline is the single source of truth for the picture: scene start/length,
every spoken line (who, start, length, mouth envelope per frame) and the sound events.
If espeak-ng is missing, line lengths are estimated from the text and the track has no voices
(the picture still renders with captions). Drop assets/voice_<scene>_<line>.wav|mp3 to override a line.
"""
import json, math, pathlib, re, shutil, subprocess, wave
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
SR = 44100
FPS = 30
GAP = 0.22
PITCH = {"M": 30, "A": 72, "J": 46}
BASE_SPEED = 172
rng = np.random.default_rng(11)


# ------------------------------------------------------------------ voices
def espeak_line(line):
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if not exe:
        return None
    for voice in ("fil", "tl", "en"):
        cmd = [exe, "-v", voice, "-p", str(line.get("p", PITCH[line["who"]])), "-s", str(line.get("s", BASE_SPEED)),
               "-g", "2", "--stdout", line["text"]]
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=60)
        except Exception:
            continue
        if r.returncode == 0 and len(r.stdout) > 1000:
            tmp = HERE / "_tmp_voice.wav"
            tmp.write_bytes(r.stdout)
            try:
                with wave.open(str(tmp), "rb") as w:
                    sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
                    x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float64) / 32768
                if ch > 1:
                    x = x.reshape(-1, ch).mean(1)
            finally:
                tmp.unlink(missing_ok=True)
            if sr != SR:
                x = np.interp(np.arange(int(len(x) * SR / sr)) / (SR / sr), np.arange(len(x)), x)
            return x
    return None


def estimate(line):
    return len(line["text"]) * 0.058 + 0.3


def tidy(x):
    """trim silence, soften edges"""
    a = np.abs(x)
    idx = np.where(a > 0.01 * max(a.max(), 1e-9))[0]
    if len(idx):
        x = x[max(0, idx[0] - 200): idx[-1] + 400]
    f = int(0.012 * SR)
    x = x.copy()
    x[:f] *= np.linspace(0, 1, f)
    x[-f:] *= np.linspace(1, 0, f)
    return x


def line_audio(si, li, line, assets):
    for ext in ("wav", "mp3", "m4a", "ogg"):
        p = assets / f"voice_{si + 1}_{li + 1}.{ext}"
        if p.exists():
            out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                                 capture_output=True)
            if out.returncode == 0 and len(out.stdout) > 1000:
                return tidy(np.frombuffer(out.stdout, dtype=np.float32).astype(np.float64))
    x = espeak_line(line)
    return tidy(x) if x is not None else None


# ---------------------------------------------------------------- timeline
def anchor(spec, lines, dur):
    """number | 'start' | 'end' | 'L2' | 'L2e' with optional +/- offset  ->  seconds from scene start"""
    if isinstance(spec, (int, float)):
        return float(spec)
    m = re.match(r"^(start|end|L(\d+)(e?))([+-]\d+(?:\.\d+)?)?$", spec)
    if not m:
        raise ValueError(spec)
    if m.group(1) == "start":
        t = 0.0
    elif m.group(1) == "end":
        t = dur
    else:
        ln = lines[int(m.group(2))]
        t = ln["t1"] if m.group(3) else ln["t0"]
    return t + (float(m.group(4)) if m.group(4) else 0.0)


def env_of(x, t0_frame, n_frames):
    hop = SR // FPS
    e = []
    for f in range(n_frames):
        seg = x[f * hop:(f + 1) * hop]
        e.append(float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0)
    e = np.array(e)
    m = e.max() if e.max() > 1e-9 else 1
    e = np.clip(e / (0.6 * m), 0, 1)
    return [round(float(v), 2) for v in e]


def build_timeline(assets=HERE / "assets", want_audio=True):
    script = json.loads((HERE / "script.json").read_text())
    t = 0.0
    scenes, voices = [], []
    for si, sc in enumerate(script["scenes"]):
        cur = sc["lead"]
        lines = []
        for li, ln in enumerate(sc["lines"]):
            x = line_audio(si, li, ln, assets) if want_audio else None
            d = len(x) / SR if x is not None else estimate(ln)
            lines.append({"who": ln["who"], "text": ln["text"], "t0": round(cur, 3), "t1": round(cur + d, 3)})
            voices.append((si, li, x))
            cur += d + GAP
        dur = max(sc["min"], cur - GAP + sc["tail"])
        evs = [{"type": e["type"], "t": round(anchor(e["at"], lines, dur), 3)} for e in sc.get("events", [])]
        steps = [[round(anchor(a, lines, dur), 3), round(anchor(b, lines, dur), 3)] for a, b in sc.get("steps", [])]
        scenes.append({"name": sc["name"], "start": round(t, 3), "dur": round(dur, 3), "amb": sc["amb"],
                       "music": sc["music"], "lines": lines, "events": evs, "steps": steps})
        t += dur
    flat = 0
    for sc in scenes:
        for ln in sc["lines"]:
            x = voices[flat][2]
            flat += 1
            n = int(math.ceil((ln["t1"] - ln["t0"]) * FPS)) + 1
            ln["env"] = env_of(x, 0, n) if x is not None else None
    tl = {"fps": FPS, "total": round(t, 3), "scenes": scenes, "end_text": script["end_text"],
          "title": script["title"], "has_voice": any(v[2] is not None for v in voices)}
    return tl, voices


# ------------------------------------------------------------------ synth
def tarr(d):
    return np.arange(int(d * SR)) / SR


def lowpass(x, hi):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return np.fft.irfft(X / (1 + (f / hi) ** 4), len(x))


def highpass(x, lo):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return np.fft.irfft(X * (1 / (1 + (lo / np.maximum(f, 1e-3)) ** 4)), len(x))


def bandp(x, lo, hi):
    return highpass(lowpass(x, hi), lo)


class Mix:
    def __init__(self, total):
        self.n = int(total * SR) + SR
        self.L = np.zeros(self.n)
        self.R = np.zeros(self.n)

    def add(self, x, t0, g=1.0, pan=0.0):
        i = int(round(t0 * SR))
        if i >= self.n or i + len(x) <= 0:
            return
        a = max(0, -i)
        x = x[a:]
        i = max(i, 0)
        x = x[: self.n - i]
        self.L[i:i + len(x)] += x * g * (1 - max(pan, 0))
        self.R[i:i + len(x)] += x * g * (1 + min(pan, 0))


def env_ad(n, a=0.005, d=0.2):
    t = np.arange(n) / SR
    return np.minimum(t / a, 1) * np.exp(-t / d)


def s_step(r):
    n = int(0.16 * SR)
    b = lowpass(r.standard_normal(n), 900) * env_ad(n, 0.003, 0.04)
    t = np.arange(n) / SR
    return (b * 1.0 + 0.5 * np.sin(2 * np.pi * 70 * t) * np.exp(-t / 0.05)) * 0.55


def s_knock():
    n = int(0.22 * SR)
    t = np.arange(n) / SR
    return (np.sin(2 * np.pi * 190 * t) + 0.5 * np.sin(2 * np.pi * 420 * t)) * np.exp(-t / 0.035) * 0.9 + \
        lowpass(rng.standard_normal(n), 2500) * np.exp(-t / 0.01) * 0.4


def s_ding():
    n = int(1.1 * SR)
    t = np.arange(n) / SR
    x = np.sin(2 * np.pi * 1318.5 * t) * np.exp(-t / 0.35) + 0.6 * np.sin(2 * np.pi * 1975.5 * t) * np.exp(-t / 0.5) * (t > 0.12)
    return x * 0.4


def s_click():
    n = int(0.3 * SR)
    t = np.arange(n) / SR
    return (bandp(rng.standard_normal(n), 1500, 7000) * np.exp(-t / 0.012) * 0.8 +
            bandp(rng.standard_normal(n), 800, 3500) * np.exp(-(t - 0.09).clip(0) / 0.02) * (t > 0.09) * 0.5)


def s_thud():
    n = int(0.6 * SR)
    t = np.arange(n) / SR
    return (np.sin(2 * np.pi * 60 * t) * np.exp(-t / 0.12) * 1.1 + lowpass(rng.standard_normal(n), 600) * np.exp(-t / 0.08) * 0.7) * 0.9


def s_thunder():
    n = int(4.5 * SR)
    t = np.arange(n) / SR
    x = lowpass(rng.standard_normal(n), 220) * (np.exp(-t / 1.6) * (1 - np.exp(-t / 0.15)))
    x += lowpass(rng.standard_normal(n), 900) * np.exp(-t / 0.25) * 0.5
    r = np.abs(np.sin(t * 7.1) * np.sin(t * 2.3 + 1))
    return x * (0.7 + 0.5 * r) * 2.2


def s_doorclose():
    n = int(0.8 * SR)
    t = np.arange(n) / SR
    return (lowpass(rng.standard_normal(n), 500) * np.exp(-t / 0.09) * 1.2 + np.sin(2 * np.pi * 95 * t) * np.exp(-t / 0.15)) * 0.8


EVENTS = {"knock": None, "ding": s_ding, "click": s_click, "thud": s_thud, "thunder": s_thunder, "doorclose": s_doorclose}


def ambience(kind, dur):
    n = int(dur * SR)
    t = np.arange(n) / SR
    w = rng.standard_normal(n)
    if kind == "rain":
        x = bandp(w, 1200, 9000) * 0.5 + lowpass(rng.standard_normal(n), 400) * 0.25
        x *= 0.8 + 0.2 * np.sin(2 * np.pi * 0.2 * t)
        return x * 0.38
    if kind == "mall":
        x = bandp(w, 200, 1400)
        x *= 0.7 + 0.3 * np.sin(2 * np.pi * 0.37 * t + 1.1)
        return x * 0.16
    if kind == "city":
        x = bandp(w, 80, 900) * (0.7 + 0.3 * np.sin(2 * np.pi * 0.13 * t))
        return x * 0.16
    if kind == "park":
        x = bandp(w, 300, 3000) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.09 * t + 2)) ** 2
        return x * 0.12
    if kind == "room":
        return lowpass(w, 300) * 0.05
    # birds + gentle wind
    x = bandp(w, 200, 1500) * 0.07
    for k in range(int(dur * 0.9)):
        c = rng.uniform(0, max(dur - 0.5, 0.1))
        f0 = rng.uniform(3000, 4600)
        m = int(0.18 * SR)
        tt = np.arange(m) / SR
        chirp = np.sin(2 * np.pi * (f0 * tt + 900 * tt ** 2 * 6)) * np.exp(-tt / 0.06) * 0.05
        i = int(c * SR)
        x[i:i + m] += chirp[: max(0, min(m, n - i))]
    return x


NOTE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def hz(name):
    n = NOTE[name[0]] + (1 if "#" in name else 0)
    octv = int(name[-1])
    return 440.0 * 2 ** ((n + (octv - 4) * 12 - 9) / 12)


def piano(f, dur, vel=1.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = (np.sin(2 * np.pi * f * t) + 0.45 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t / 0.5) +
         0.2 * np.sin(2 * np.pi * 3 * f * t) * np.exp(-t / 0.3) + 0.08 * np.sin(2 * np.pi * 4.01 * f * t) * np.exp(-t / 0.15))
    x *= np.exp(-t / (0.9 + 1.8 / (1 + f / 200)))
    x *= np.minimum(t / 0.006, 1) * np.minimum((dur - t) / 0.12, 1).clip(0, 1)
    return x * vel * 0.22


MUSIC = {
    "happy":    dict(bpm=104, gain=0.7, prog=[["C3", "G3", "C4", "E4"], ["G2", "D3", "G3", "B3"], ["A2", "E3", "A3", "C4"], ["F2", "C3", "F3", "A3"]],
                     mel=["E5", "G5", "E5", "D5", "C5", "D5", "E5", "G5"]),
    "uneasy":   dict(bpm=72, gain=0.55, prog=[["A2", "E3", "A3", "C4"], ["F2", "C3", "F3", "A3"], ["D3", "A3", "D4", "F4"], ["E3", "B3", "E4", "G#4"]],
                     mel=["E5", "C5", "D5", "A4"]),
    "tense":    dict(bpm=66, gain=0.5, prog=[["A2", "E3", "A3"], ["A2", "E3", "A3"], ["F2", "C3", "F3"], ["E2", "B2", "E3"]], mel=[]),
    "dramatic": dict(bpm=76, gain=0.95, prog=[["A2", "E3", "A3", "C4", "E4"], ["F2", "C3", "F3", "A3", "C4"], ["C3", "G3", "C4", "E4", "G4"], ["G2", "D3", "G3", "B3", "D4"]],
                     mel=["A5", "G5", "E5", "C5", "D5", "E5", "C5", "A4"]),
    "sad":      dict(bpm=58, gain=0.75, prog=[["A2", "E3", "A3", "C4"], ["F2", "C3", "F3", "A3"], ["D3", "A3", "D4", "F4"], ["E3", "B3", "E4", "G#4"]],
                     mel=["E5", "D5", "C5", "B4", "A4", "C5", "B4", "A4"]),
    "hope":     dict(bpm=66, gain=0.85, prog=[["F2", "C3", "F3", "A3"], ["C3", "G3", "C4", "E4"], ["G2", "D3", "G3", "B3"], ["A2", "E3", "A3", "C4"]],
                     mel=["A5", "G5", "F5", "E5", "G5", "C5", "D5", "E5"]),
}


def score(mix, kind, t0, dur):
    m = MUSIC[kind]
    beat = 60.0 / m["bpm"]
    step = beat / 2
    k = 0
    t = 0.0
    while t < dur - 0.05:
        bar = (k // 8) % len(m["prog"])
        chord = m["prog"][bar]
        i = k % 8
        note = chord[[0, 1, 2, 3 % len(chord), 2, 1, 3 % len(chord), 2][i] % len(chord)]
        mix.add(piano(hz(note), beat * 2.2, 0.8 if i else 1.0), t0 + t, m["gain"], 0.0)
        if m["mel"] and i % 2 == 0:
            mn = m["mel"][(k // 2 + bar * 3) % len(m["mel"])]
            mix.add(piano(hz(mn), beat * 2.5, 0.9), t0 + t + 0.01, m["gain"] * 0.8, 0.15)
        if i == 0:
            mix.add(piano(hz(chord[0]) / 2, beat * 4, 0.8), t0 + t, m["gain"] * 0.9, -0.1)
        t += step
        k += 1
    # keep tail from pre-ending: nothing else


def build(out_wav, assets=HERE / "assets"):
    tl, voices = build_timeline(assets)
    mix = Mix(tl["total"])
    r = np.random.default_rng(3)
    flat = 0
    for si, sc in enumerate(tl["scenes"]):
        t0, dur = sc["start"], sc["dur"]
        amb = ambience(sc["amb"], dur + 0.5)
        fade = np.minimum(np.arange(len(amb)) / (0.5 * SR), 1) * np.minimum((len(amb) - np.arange(len(amb))) / (0.5 * SR), 1)
        mix.add(amb * fade, t0, 1.0, 0.0)
        score(mix, sc["music"], t0, dur)
        for a, b in sc["steps"]:
            tt = a
            while tt < b:
                mix.add(s_step(r), t0 + tt, 0.6, r.uniform(-0.2, 0.2))
                tt += 0.46
        for e in sc["events"]:
            if e["type"] == "knock":
                for k in range(3):
                    mix.add(s_knock(), t0 + e["t"] + k * 0.3, 0.9, 0.0)
            else:
                mix.add(EVENTS[e["type"]]() if e["type"] != "thunder" else s_thunder(), t0 + e["t"], 0.8, 0.0)
        for ln in sc["lines"]:
            x = voices[flat][2]
            flat += 1
            if x is not None:
                pan = {"M": -0.25, "A": 0.25, "J": 0.4}[ln["who"]]
                mix.add(x / max(np.abs(x).max(), 1e-9) * 0.9, t0 + ln["t0"], 1.0, pan)
    # final fade out + normalise
    n = int(tl["total"] * SR)
    L, R = mix.L[:n].copy(), mix.R[:n].copy()
    fo = int(2.5 * SR)
    L[-fo:] *= np.linspace(1, 0, fo)
    R[-fo:] *= np.linspace(1, 0, fo)
    pk = max(np.abs(L).max(), np.abs(R).max(), 1e-9)
    L, R = np.tanh(L / pk * 1.4) * 0.88, np.tanh(R / pk * 1.4) * 0.88
    st = np.stack([L, R], 1)
    pcm = (st * 32767).astype("<i2")
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return tl
