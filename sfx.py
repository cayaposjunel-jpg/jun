"""Synthesised sound track for the Tommy + baby dragon cartoon (numpy only).

build_audio(out_wav, assets_dir) writes a 15 s stereo WAV and returns a dict
{"start": seconds, "env": [0..1 per video frame]} describing Tommy's voice line
(or None when no voice could be made), so the renderer can lip-sync to it.

Voice line, in order of preference:
  1. assets/tommy_line.(mp3|wav|m4a|ogg)   - e.g. the ElevenLabs take
  2. espeak-ng (pitched up to sound like a kid)  - installed by the workflow
"""
import json, pathlib, shutil, subprocess, wave
import numpy as np

SR = 44100
DUR = 15.0
N = int(SR * DUR)
FPS = 30
VOICE_T0 = 9.25
VOICE_TEXT = "MOM! I THINK WE'RE RICH!"
rng = np.random.default_rng(7)


# ----------------------------------------------------------------- helpers
def tarr(d):
    return np.arange(int(d * SR)) / SR


def noise(d):
    return rng.standard_normal(int(d * SR))


def band(x, lo=None, hi=None):
    """Smooth FFT band-pass / low-pass / high-pass."""
    n = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / SR)
    m = np.ones_like(f)
    if lo:
        m *= 1 / (1 + (lo / np.maximum(f, 1e-3)) ** 4)
    if hi:
        m *= 1 / (1 + (f / hi) ** 4)
    return np.fft.irfft(X * m, n)


def norm(x, peak=1.0):
    m = np.max(np.abs(x))
    return x * (peak / m) if m > 1e-9 else x


class Mix:
    def __init__(self):
        self.L = np.zeros(N)
        self.R = np.zeros(N)

    def add(self, x, t0, g=1.0, pan=0.0):
        i = int(round(t0 * SR))
        if i >= N or i + len(x) <= 0:
            return
        a = max(0, -i)
        x = x[a:]
        i = max(0, i)
        e = min(N, i + len(x))
        x = x[: e - i]
        ang = (pan + 1) * np.pi / 4
        self.L[i:e] += x * g * np.cos(ang)
        self.R[i:e] += x * g * np.sin(ang)


# ----------------------------------------------------------------- sounds
def thump(f=80, d=0.2, drop=10):
    t = tarr(d)
    ft = f * np.exp(-t * drop) + 35
    ph = 2 * np.pi * np.cumsum(ft) / SR
    return np.sin(ph) * np.exp(-t * 22)


def whoosh(d, f0, f1, bands=7):
    n = noise(d)
    t = tarr(d)
    out = np.zeros_like(t)
    for k in range(bands):
        u = k / (bands - 1)
        fc = f0 * (f1 / f0) ** u
        b = band(n, fc / 1.4, fc * 1.4)
        out += b * np.exp(-(((t - u * d) / (d / bands * 1.3)) ** 2))
    out *= np.sin(np.pi * t / d) ** 1.4
    return norm(out)


def wingbeat():
    d = 0.16
    t = tarr(d)
    b = band(noise(d), None, 520) * np.sin(np.pi * t / d) ** 2
    b = norm(b) + 0.7 * np.pad(thump(95, 0.14), (0, len(t) - int(0.14 * SR)))
    return norm(b)


def bell(f, d=0.5, decay=6.0):
    t = tarr(d)
    x = (np.sin(2 * np.pi * f * t) * np.exp(-t * decay)
         + 0.5 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t * decay * 1.5)
         + 0.3 * np.sin(2 * np.pi * f * 5.4 * t) * np.exp(-t * decay * 2.3))
    x[:40] *= np.linspace(0, 1, 40)
    return x


def coin(f=None):
    f = f or rng.uniform(2300, 5200)
    t = tarr(0.22)
    x = (np.sin(2 * np.pi * f * t) * np.exp(-t * 28)
         + 0.6 * np.sin(2 * np.pi * f * 1.504 * t) * np.exp(-t * 34)
         + 0.4 * np.sin(2 * np.pi * f * 2.76 * t + 1) * np.exp(-t * 45))
    x[:20] *= np.linspace(0, 1, 20)
    return x


def burp(d, f0, flut=26):
    t = tarr(d)
    f = f0 * (1 + 0.12 * np.sin(2 * np.pi * 3.1 * t)) * (1 - 0.3 * (t / d))
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = sum(np.sin(h * ph) / h ** 0.9 for h in range(1, 18))
    x = x + 0.35 * noise(d) * (0.5 + 0.5 * np.sin(2 * np.pi * flut * t))
    am = 0.55 + 0.45 * np.sin(2 * np.pi * flut * t + 0.5)
    e = np.minimum(t / 0.04, 1) * np.minimum((d - t) / (0.18 * d + 0.05), 1)
    x = x * am * e
    y = band(x, 60, 3000) + 1.4 * band(x, 350, 650) + 1.0 * band(x, 1200, 1900)
    return norm(y)


def hiccup():
    d = 0.1
    t = tarr(d)
    f = 320 + 450 * (t / d)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / d) ** 0.7
    x += 0.4 * band(noise(d), 800, 4000) * np.exp(-t * 40)
    return norm(x)


def chirp(f0, f1, d=0.12, vib=0.0):
    t = tarr(d)
    f = np.linspace(f0, f1, len(t)) * (1 + vib * np.sin(2 * np.pi * 30 * t))
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / d) ** 0.8


def creak(d):
    t = tarr(d)
    f = 150 + 80 * (t / d) + 14 * np.sin(2 * np.pi * 9 * t)
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = np.sign(np.sin(ph)) * 0.5 + np.sin(ph)
    x *= 0.6 + 0.4 * (rng.random(len(t)) > 0.5)
    x = band(x, 300, 2500) + 0.4 * band(x, 900, 1300) * 3
    return norm(x * np.sin(np.pi * t / d) ** 0.6)


def gulp():
    t = tarr(0.2)
    f = 300 * np.exp(-t * 9) + 70
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 12)
    x[:30] += np.linspace(1, 0, 30) * 0.6
    return norm(x)


# ----------------------------------------------------------------- voice
def _decode(cmd, data=None):
    r = subprocess.run(cmd, input=data, capture_output=True)
    if r.returncode != 0 or not r.stdout:
        return None
    return np.frombuffer(r.stdout, dtype="<f4").astype(np.float64)


def load_voice(assets_dir):
    assets = pathlib.Path(assets_dir)
    for ext in ("mp3", "wav", "m4a", "ogg", "flac"):
        p = assets / f"tommy_line.{ext}"
        if p.exists():
            v = _decode(["ffmpeg", "-v", "error", "-i", str(p), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"])
            if v is not None:
                print(f"[audio] voice from {p}")
                return v
    esp = shutil.which("espeak-ng") or shutil.which("espeak")
    if esp:
        r = subprocess.run([esp, "-v", "en-us", "-s", "170", "-p", "85", "-a", "180", "--stdout", VOICE_TEXT], capture_output=True)
        if r.returncode == 0 and r.stdout:
            v = _decode(["ffmpeg", "-v", "error", "-f", "wav", "-i", "-", "-af",
                         "aresample=44100,asetrate=44100*1.38,aresample=44100,atempo=0.7246",
                         "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], r.stdout)
            if v is not None:
                print("[audio] voice from espeak-ng (placeholder voice)")
                return v
    print("[audio] no voice line available - the clip will have no speech")
    return None


def voice_envelope(v, t0=VOICE_T0):
    win = SR // FPS
    n = int(np.ceil(len(v) / win)) + 2
    env = np.zeros(n)
    for i in range(n):
        seg = v[i * win:(i + 1) * win]
        env[i] = np.sqrt(np.mean(seg ** 2)) if len(seg) else 0
    ref = np.percentile(env[env > 0], 90) if np.any(env > 0) else 1
    env = np.clip(env / max(ref, 1e-9), 0, 1)
    env = np.convolve(env, [.25, .5, .25], mode="same")
    return {"start": t0, "env": [round(float(x), 3) for x in env]}


# ----------------------------------------------------------------- score
def build_audio(out_wav, assets_dir="assets"):
    m = Mix()
    r = np.random.default_rng(11)

    # 0-3.2 s: wings flapping hard, wind, bush rustle, tumble thumps, wriggly dragon chirps
    for i, tt in enumerate(np.arange(0.15, 3.2, 1 / 5.4)):
        m.add(wingbeat(), tt, 0.35 + 0.35 * min(1, tt / 3), pan=0.2 * np.sin(i))
    for tt in np.arange(3.2, 6.9, 1 / 4.6):
        m.add(wingbeat(), tt, 0.75)
    for tt in np.arange(7.6, 12.3, 1 / 3.2):
        m.add(wingbeat(), tt, 0.4)
    for tt in np.arange(13.3, 15.0, 1 / 4.5):
        m.add(wingbeat(), tt, 0.4)
    m.add(norm(band(noise(3.0), 300, 2200)) * np.sin(np.linspace(0, np.pi, int(3.0 * SR))) ** 1.2, 0.0, 0.25)
    m.add(norm(band(noise(3.8), 250, 1800)) * np.sin(np.linspace(0, np.pi, int(3.8 * SR))) ** 1.0, 3.2, 0.5)
    for tt in np.arange(0.0, 0.9, 0.07):  # bush rustle
        m.add(band(noise(0.05), 2500, 9000) * np.hanning(int(0.05 * SR)), tt, 0.35 * r.uniform(.4, 1), pan=r.uniform(-.8, .8))
    for tt in (0.55, 0.95, 1.2):
        m.add(thump(70, .2), tt, .45)
    m.add(thump(55, .3), 1.35, .9)
    m.add(band(noise(.3), None, 900) * np.exp(-tarr(.3) * 12), 1.35, .5)
    for tt in (0.35, 0.8, 1.6, 2.0, 2.6, 3.0):
        m.add(chirp(900, 1500, .12, .03), tt, .22, pan=r.uniform(-.5, .5))
    # whip-pans
    for t0, d in ((3.85, .35), (7.85, .35), (11.7, .45), (13.95, .6)):
        m.add(whoosh(d, 400, 4500), t0, .55)
    # hiccups and the first burp
    m.add(hiccup(), 6.07, .5)
    m.add(hiccup(), 6.52, .7)
    m.add(norm(band(noise(.4), 400, 3000)) * np.linspace(0, 1, int(.4 * SR)) ** 2, 6.55, .25)
    m.add(burp(.75, 120), 6.95, .95)
    for k in range(34):  # golden sparkle spray
        m.add(bell(float(r.choice([1568, 2093, 2637, 3136, 3951, 4699])), .5, 6.0), 6.97 + k * .03, .09 + .1 * r.random(), pan=r.uniform(-.9, .9))
    # coins raining down onto the pile
    for k in range(170):
        m.add(coin(), 7.95 + 1.35 * r.random() ** 1.1, .08 + .1 * r.random(), pan=r.uniform(-.7, .7))
    # Tommy falls and lands in the gold
    m.add(whoosh(.9, 300, 1800), 7.08, .35)
    m.add(thump(60, .35), 8.0, 1.0)
    m.add(band(noise(.3), None, 1200) * np.exp(-tarr(.3) * 10), 8.0, .6)
    for k in range(26):
        m.add(coin(), 8.0 + .02 * k + .5 * r.random(), .14, pan=r.uniform(-.8, .8))
    m.add(norm(band(noise(.3), 900, 3500)) * np.sin(np.linspace(0, np.pi, int(.3 * SR))), 8.3, .35)  # gasp
    for tt in (8.6, 8.85, 9.05):  # coin trickle on him
        m.add(coin(), tt, .12)
    # jump + sprint
    m.add(thump(75, .2), 9.3, .6)
    for i in range(18):
        m.add(thump(95, .1, 14), 9.55 + i / 7.2, .5 - .12 * i / 18, pan=-.1 * (-1) ** i)
        m.add(coin(float(r.uniform(3000, 4600))), 9.55 + i / 7.2 + .03, .04)
    m.add(norm(band(noise(.35), 700, 5000)) * np.exp(-tarr(.35) * 6), 12.0, .5)  # skid
    # door
    m.add(creak(.4), 11.85, .45)
    m.add(thump(60, .25), 12.2, .3)
    # the dragon inhales the pile
    m.add(norm(band(noise(1.0), 300, 3000)) * np.linspace(0, 1, int(1.0 * SR)) ** 1.5, 12.15, .5)
    for k in range(170):
        m.add(coin(), 12.35 + .75 * r.random() ** .9, .05 + .06 * r.random(), pan=r.uniform(-.7, .7))
    m.add(gulp(), 13.15, .9)
    m.add(thump(48, .3), 13.18, .6)
    # the giant burp
    m.add(burp(1.05, 82, flut=22), 13.4, 1.0)
    m.add(norm(band(noise(.9), 200, 3000)) * np.exp(-tarr(.9) * 3), 13.4, .45)
    for k in range(50):
        m.add(bell(float(r.choice([1319, 1760, 2349, 3136, 3951])), .5, 6.0), 13.4 + k * .025, .08 + .1 * r.random(), pan=r.uniform(-.9, .9))
    m.add(whoosh(.6, 200, 2500), 13.5, .4)
    # coin clink on Tommy's head, cap pop, dragon giggle
    m.add(chirp(700, 450, .05) * 1.0, T := 13.95, .6)
    m.add(coin(3300), 13.95, .9)
    m.add(coin(2800), 14.12, .35)
    m.add(coin(3900), 14.2, .25)
    m.add(chirp(700, 180, .07), 14.4, .6)
    for k in range(8):
        m.add(bell(float(r.choice([2093, 2637, 3136, 3951])), .4, 8), 14.4 + k * .03, .1, pan=r.uniform(-.8, .8))
    m.add(chirp(900, 1500, .14, .04), 14.55, .5)
    m.add(chirp(1000, 1700, .14, .04), 14.72, .5)

    # duck the effects under Tommy's shout, then add the voice
    duck = np.ones(N)
    d0, d1 = int(9.15 * SR), int(11.5 * SR)
    duck[d0:d1] = 0.5
    duck = np.convolve(duck, np.ones(2000) / 2000, mode="same")
    m.L *= duck
    m.R *= duck

    env = None
    v = load_voice(assets_dir)
    if v is not None:
        v = v / (np.max(np.abs(v)) + 1e-9) * 0.9
        m.add(v, VOICE_T0, 1.0)
        env = voice_envelope(v)

    # master: soft clip, normalise, hard stop at 15 s with a short fade
    out = np.stack([m.L, m.R])
    out = np.tanh(out * 0.9)
    out = out / (np.max(np.abs(out)) + 1e-9) * 0.92
    fade = int(0.02 * SR)
    out[:, -fade:] *= np.linspace(1, 0, fade)
    pcm = (out.T * 32767).astype("<i2")
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    print(f"[audio] wrote {out_wav} ({DUR:.1f}s)")
    return env
