"""Sound track: free narrator voice (Kokoro), original music and sound effects.

Music and effects are synthesised here with numpy/scipy, so nothing is licensed
from anyone. The narrator is Kokoro-82M (Apache-2.0), run locally on the CPU; its
model files are downloaded once from the kokoro-onnx GitHub release.
"""
import hashlib
import os
import pathlib
import shutil
import urllib.request
import wave

import numpy as np
from scipy import signal

from film import NARRATION
from scenes import DURATION

SR = 48000
N = int(SR * DURATION)
VOICE = os.environ.get("NARRATOR_VOICE", "af_heart")  # try am_michael or bm_george
rng = np.random.default_rng(7)

RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
MODELS = {
    "kokoro-v1.0.onnx": "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
    "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
}


# ------------------------------------------------------------------ narrator
def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_dir():
    return pathlib.Path(os.environ.get("VOLCANO_MODELS",
                                       pathlib.Path(__file__).resolve().parent / "models"))


def fetch_models():
    """Download the voice model once and verify it against the pinned hashes."""
    folder = model_dir()
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in MODELS.items():
        path = folder / name
        if path.exists() and _sha256(path) == digest:
            continue
        print("downloading", name, flush=True)
        part = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(RELEASE + name, timeout=60) as resp, open(part, "wb") as out:
            shutil.copyfileobj(resp, out)
        if _sha256(part) != digest:
            part.unlink()
            raise RuntimeError(f"checksum mismatch for {name}")
        part.replace(path)
    return folder


def _trim(a, thr=0.006):
    idx = np.flatnonzero(np.abs(a) > thr)
    return a[max(0, idx[0] - 600):idx[-1] + 1500] if len(idx) else a


def narration():
    """Returns (mono bus, spoken length of each line in seconds)."""
    from kokoro_onnx import Kokoro

    folder = fetch_models()
    tts = Kokoro(str(folder / "kokoro-v1.0.onnx"), str(folder / "voices-v1.0.bin"))
    bus, lengths = np.zeros(N), []
    for i, (start, words, _) in enumerate(NARRATION):
        end = NARRATION[i + 1][0] if i + 1 < len(NARRATION) else DURATION - 0.2
        window = end - start - 0.15
        speed = 1.0
        while True:
            audio, sr = tts.create(words, voice=VOICE, speed=speed, lang="en-us")
            audio = _trim(np.asarray(audio, np.float64))
            if len(audio) / sr <= window or speed >= 1.3:
                break
            speed = min(1.3, speed * len(audio) / sr / window * 1.02)
        if len(audio) / sr > window:
            raise RuntimeError(f"narration line {i + 1} does not fit its scene")
        audio = signal.resample_poly(audio, SR, sr)
        audio = _filt(audio, "highpass", 70)
        audio *= 0.13 / (np.sqrt(np.mean(audio ** 2)) + 1e-9)
        audio = np.tanh(audio * 1.5) / 1.5  # gentle compression
        s = int(start * SR)
        bus[s:s + len(audio)] += audio[:N - s]
        lengths.append(len(audio) / SR)
        print(f"narrator line {i + 1}: {lengths[-1]:.2f}s at {start:.1f}s (speed {speed:.2f})")
    return bus, lengths


# ------------------------------------------------------------------ helpers
def tt(d):
    return np.arange(int(d * SR)) / SR


def noise(d):
    return rng.standard_normal(int(d * SR))


def _filt(x, kind, f, order=2):
    return signal.sosfilt(signal.butter(order, f, kind, fs=SR, output="sos"), x)


def lp(x, f):
    return _filt(x, "lowpass", f)


def hp(x, f):
    return _filt(x, "highpass", f)


def bp(x, lo, hi):
    return _filt(x, "bandpass", [lo, hi])


def env(d, attack=0.01, release=0.1):
    t = tt(d)
    return np.clip(t / max(attack, 1e-4), 0, 1) * np.clip((d - t) / max(release, 1e-4), 0, 1)


def norm(x):
    return x / (np.max(np.abs(x)) + 1e-9)


def add(bus, sig, at, gain=1.0, pan=0.0):
    """Mix a mono (or stereo) signal into the stereo bus at `at` seconds."""
    s = int(at * SR)
    if sig.ndim == 1:
        sig = np.stack([sig * np.sqrt((1 - pan) / 2), sig * np.sqrt((1 + pan) / 2)], 1) * 1.414
    if s < 0:
        sig, s = sig[-s:], 0
    n = min(len(sig), N - s)
    if n > 0:
        bus[s:s + n] += sig[:n] * gain


def reverb(x, decay=1.6, mix=0.25):
    n = int(decay * SR)
    out = x.copy()
    for ch in range(2):
        ir = lp(noise(decay), 4200) * np.exp(-np.arange(n) / SR * 4.5 / decay)
        ir /= np.sqrt(np.sum(ir ** 2))
        out[:, ch] += signal.fftconvolve(x[:, ch], ir)[:len(x)] * mix
    return out


# ------------------------------------------------------------------ instruments
def hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def saw(f, d, detune=0.0, vib=0.0, harmonics=18):
    t = tt(d)
    phase = 2 * np.pi * f * (1 + detune) * t + vib * np.sin(2 * np.pi * 5.2 * t)
    top = max(1, min(harmonics, int(9000 / f)))
    return sum(np.sin(k * phase) / k for k in range(1, top + 1)) * 0.6


def strings(midi, d, attack=0.6, release=0.8, bright=2200):
    f = hz(midi)
    st = np.stack([saw(f, d, -0.004, 0.5) + saw(f, d, 0.001),
                   saw(f, d, 0.004, 0.7) + saw(f, d, -0.001)], 1)
    for ch in range(2):
        st[:, ch] = lp(st[:, ch], bright) * env(d, attack, release)
    return st * 0.5


def brass(midi, d):
    f = hz(midi)
    x = saw(f, d, 0.002) + saw(f, d, -0.003)
    t = tt(d)
    x = lp(x, 700) + lp(x, 3200) * np.exp(-t * 2.2) * 0.8
    return x * env(d, 0.05, 0.35) * 0.55


def piano(midi, d=2.2):
    f, t = hz(midi), tt(d)
    x = sum(np.sin(2 * np.pi * f * k * t) * np.exp(-t * (1.4 + k * 0.9)) / k ** 1.4
            for k in range(1, 7))
    return x * env(d, 0.004, 0.3)


def pluck(midi, d=1.0):
    f, t = hz(midi), tt(d)
    x = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * f * 3.9 * t) * np.exp(-t * 16)
    return x * np.exp(-t * 4.5) * env(d, 0.003, 0.1)


def taiko(d=0.9, pitch=1.0):
    t = tt(d)
    f = 48 * pitch + 75 * pitch * np.exp(-t * 22)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 5.5)
    skin = lp(noise(d), 1800) * np.exp(-t * 30) * 0.5
    return (body + skin) * env(d, 0.002, 0.05)


def cymbal(d=3.0):
    return hp(noise(d), 5200) * np.exp(-tt(d) * 1.6) * 0.5


def bass_note(midi, d):
    f, t = hz(midi), tt(d)
    x = np.sin(2 * np.pi * f * t) + 0.4 * np.sin(4 * np.pi * f * t) + 0.2 * lp(saw(f, d), 600)
    return x * env(d, 0.008, 0.08) * np.exp(-t * 1.6)


# ------------------------------------------------------------------ music
def chord(bus, notes, at, d, gain, **kw):
    for i, n in enumerate(notes):
        add(bus, strings(n, d, **kw), at, gain / (len(notes) ** 0.5), (i % 3 - 1) * 0.35)


def music():
    m = np.zeros((N, 2))
    beat = 0.75  # 80 BPM
    # 1: calm island, D minor, soft plucks
    chord(m, [50, 57, 62, 65, 69], 0.0, 4.0, 0.34, attack=0.9)
    chord(m, [46, 53, 58, 62, 65], 3.6, 3.8, 0.38, attack=0.7)
    for i, n in enumerate([74, 69, 65, 69, 72, 69, 65, 62, 70, 65, 62, 65, 69, 65, 62, 58]):
        add(m, pluck(n), 0.2 + i * beat / 2 * 1.15, 0.17, 0.5 if i % 2 else -0.5)
    # 2: underground suspense
    chord(m, [38, 45, 50], 6.8, 7.4, 0.5, attack=1.2, bright=900)
    chord(m, [62, 65], 8.5, 3.0, 0.16, attack=1.4)
    chord(m, [63, 67], 11.0, 3.2, 0.22, attack=1.4)
    for i in range(9):
        t0 = 7.4 + i * beat
        add(m, taiko(0.6, 0.8), t0, 0.16 + i * 0.022)
        add(m, taiko(0.5, 0.75), t0 + 0.2, 0.09 + i * 0.015)
    # 3: pressure, driving ostinato
    step = beat / 4
    pattern = [38, 38, 50, 38, 41, 38, 50, 39]
    for i in range(int(7.0 / step)):
        k = i * step / 7.0
        add(m, strings(pattern[i % 8] + (12 if k > 0.6 else 0), step * 1.3, 0.01, 0.06,
                       900 + 2600 * k), 14.0 + i * step, 0.2 + 0.24 * k, 0.3 if i % 2 else -0.3)
        if i % 4 == 0 or (k > 0.55 and i % 2 == 0):
            add(m, taiko(0.6), 14.0 + i * step, 0.24 + 0.3 * k)
    sweep = noise(3.0)
    rise = (bp(sweep, 300, 1400) * (1 - tt(3.0) / 3) + hp(sweep, 2800) * tt(3.0) / 3) * (tt(3.0) / 3) ** 3
    add(m, norm(rise), 18.0, 0.3)
    # 4: eruption, full orchestra
    add(m, cymbal(4.0), 21.0, 0.55)
    for i, ch in enumerate(([38, 50, 57, 62, 65], [34, 46, 58, 62, 65],
                            [36, 48, 60, 64, 67], [33, 45, 57, 61, 64])):
        t0 = 21.0 + i * 2.25
        chord(m, ch, t0, 2.5, 0.48, attack=0.08, release=0.4, bright=3600)
        for n in ch[1:]:
            add(m, brass(n, 2.1), t0, 0.14)
        for n in (ch[-1] + 12,):
            add(m, brass(n, 1.0), t0 + beat * 2, 0.11)
    for i in range(int(9.0 / (beat / 2))):
        t0 = 21.0 + i * beat / 2
        accent = i % 4 == 0
        add(m, taiko(0.9 if accent else 0.4, 1.0 if accent else 1.35), t0, 0.38 if accent else 0.15,
            0.0 if accent else (0.4 if i % 2 else -0.4))
    # 5: lava flow, heavy bass
    for i, root in enumerate([38, 38, 34, 34, 43, 43, 45, 45]):
        t0 = 30.0 + i * beat * 1.5
        chord(m, [root + 12, root + 19, root + 24, root + 27 if root in (38, 43) else root + 28],
              t0, beat * 1.7, 0.32, attack=0.1, release=0.3)
        for j in range(3):
            add(m, bass_note(root - (0 if root < 40 else 12), 0.6), t0 + j * beat / 2, 0.42)
        add(m, taiko(0.8), t0, 0.36)
        add(m, taiko(0.5, 1.2), t0 + beat, 0.2)
    for i, n in enumerate([74, 72, 70, 69, 70, 69, 67, 69]):
        add(m, strings(n, 1.25, 0.15, 0.3, 3000), 30.2 + i * beat * 1.5, 0.13)
    # 6: ash, dark and thin
    chord(m, [43, 50, 55, 58], 39.0, 4.8, 0.4, attack=1.3, bright=1000)
    chord(m, [39, 46, 55, 58], 43.4, 5.0, 0.4, attack=1.3, bright=1000)
    for i, n in enumerate([74, 70, 67, 75, 70, 67]):
        add(m, piano(n, 2.6), 39.8 + i * 1.4, 0.11, 0.4 if i % 2 else -0.4)
    # 7: aftermath, emotional piano
    for i, ch in enumerate(([46, 53, 58, 62], [41, 53, 57, 60], [43, 50, 55, 58], [45, 52, 57, 61])):
        t0 = 48.0 + i * 1.75
        chord(m, ch, t0, 2.1, 0.3, attack=0.5)
        for j, n in enumerate([ch[1], ch[2], ch[3]]):
            add(m, piano(n + 12), t0 + j * 0.29, 0.13)
    for t0, n in ((48.0, 77), (49.2, 74), (49.8, 72), (50.4, 72), (51.5, 70), (52.1, 69),
                  (53.3, 69), (54.0, 73), (54.6, 76)):
        add(m, piano(n), t0, 0.22)
    # 8: finale, D major
    for t0, d, ch in ((55.0, 1.4, [38, 50, 57, 62, 66]), (56.2, 1.3, [43, 55, 59, 62, 67]),
                      (57.3, 1.2, [45, 57, 61, 64, 69]), (58.3, 1.7, [38, 50, 62, 66, 74])):
        chord(m, ch, t0, d + 0.3, 0.6, attack=0.18, release=0.5, bright=3400)
    for t0, n in ((55.0, 74), (55.6, 78), (56.2, 79), (56.8, 81), (57.3, 85), (57.8, 83), (58.3, 86)):
        add(m, piano(n), t0, 0.2)
        add(m, brass(n - 12, 0.8), t0, 0.08)
    add(m, taiko(1.6, 0.7), 58.3, 0.7)
    add(m, cymbal(1.7), 58.3, 0.3)
    return reverb(m, 1.8, 0.28)


# ------------------------------------------------------------------ sound effects
def chirp(f0, f1, d=0.09):
    t = tt(d)
    f = f0 + (f1 - f0) * t / d + 250 * np.sin(2 * np.pi * 38 * t)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / d) ** 2


def birds(bus, start, end, count, gain):
    for _ in range(count):
        t0 = rng.uniform(start, end)
        base, pan = rng.uniform(2300, 4200), rng.uniform(-0.8, 0.8)
        for k in range(rng.integers(2, 5)):
            add(bus, chirp(base, base * rng.uniform(1.1, 1.5)), t0 + k * 0.11, gain, pan)


def rumble(d, attack=1.0, release=1.0, cutoff=95):
    x = norm(lp(noise(d), cutoff))
    wob = 0.75 + 0.25 * norm(lp(noise(d), 4))
    # the 60-240 Hz layer keeps the rumble audible on phone speakers
    mid = norm(bp(noise(d), 60, 240)) * 0.35
    return (x + mid) * wob * env(d, attack, release)


def crack(size=1.0):
    d = 0.35
    t = tt(d)
    x = bp(noise(d), 700, 5200) * np.exp(-t * 34)
    for _ in range(5):
        k = int(rng.uniform(0.02, 0.22) * SR)
        x[k:k + 90] += rng.standard_normal(90) * rng.uniform(0.4, 1.0) * np.linspace(1, 0, 90)
    return norm(x) * size


def bubble_pop(f, d=0.14):
    t = tt(d)
    freq = f * (1 + 1.6 * t / d)
    return np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.sin(np.pi * t / d) ** 2


def bubbling(bus, start, end, rate0, rate1, gain):
    t = start
    while t < end:
        k = (t - start) / (end - start)
        add(bus, bubble_pop(rng.uniform(90, 330)), t, gain * rng.uniform(0.5, 1.0),
            rng.uniform(-0.7, 0.7))
        t += rng.exponential(1.0 / (rate0 + (rate1 - rate0) * k))


def whoosh(d, lo=250, hi=2400):
    x = noise(d)
    k = np.sin(np.pi * tt(d) / d)
    return norm(bp(x, lo, lo * 3) * (1 - k) + bp(x, hi / 2, hi) * k) * k ** 2


def clicks(d, rate, lo, hi, decay=260):
    x = np.zeros(int(d * SR))
    for _ in range(int(d * rate)):
        k = rng.integers(0, max(1, len(x) - 800))
        x[k:k + 800] += rng.standard_normal(800) * np.exp(-np.arange(800) / SR * decay * 8) * rng.random() ** 2
    return norm(bp(x, lo, hi))


def explosion():
    d = 6.0
    t = tt(d)
    x = noise(d)
    body = lp(x, 260) * np.exp(-t * 0.75) + lp(x, 3500) * np.exp(-t * 3.5) * 0.7
    f = 30 + 70 * np.exp(-t * 2.5)
    sub = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 0.9)
    return np.tanh((norm(body) * 1.6 + sub) * 1.3) * env(d, 0.005, 1.5)


def wind(d, gain_lfo=0.23, lo=180, hi=900):
    t = tt(d)
    a, b = norm(bp(noise(d), lo, lo * 2.2)), norm(bp(noise(d), hi / 2, hi))
    k = 0.5 + 0.5 * np.sin(2 * np.pi * gain_lfo * t)
    return (a * (1 - k * 0.6) + b * k * 0.6) * env(d, 0.8, 0.8)


def rain(d):
    x = norm(hp(noise(d), 1800)) * 0.45 + clicks(d, 90, 900, 6000) * 0.8
    return x * env(d, 0.4, 0.8)


def effects():
    s = np.zeros((N, 2))
    # cover: a soft hit, then a whoosh into the calm island
    add(s, taiko(1.4, 0.65), 0.0, 0.4)
    add(s, whoosh(0.7), 0.15, 0.2)
    # 1: birds, the ground starts to shake, rocks crack
    birds(s, 0.1, 3.4, 9, 0.11)
    birds(s, 3.4, 4.6, 8, 0.07)
    add(s, wind(3.6, 0.4), 0.0, 0.05)
    add(s, rumble(4.8, 2.0, 0.6), 2.4, 0.42)
    for t0 in (3.1, 3.7, 4.4, 4.9, 5.5, 5.9, 6.4):
        add(s, crack(), t0, 0.3, rng.uniform(-0.6, 0.6))
    add(s, clicks(3.2, 26, 150, 1400, 60), 3.4, 0.25)
    add(s, taiko(2.0, 0.55), 3.0, 0.55)
    add(s, whoosh(1.2), 6.3, 0.35)
    # 2: magma chamber
    add(s, rumble(7.4, 0.5, 0.6), 7.0, 0.34)
    bubbling(s, 7.6, 13.9, 4, 9, 0.2)
    for t0 in (9.2, 11.4, 12.1, 13.1, 13.5):
        add(s, crack(), t0, 0.2, rng.uniform(-0.6, 0.6))
    # 3: rising magma
    add(s, rumble(7.2, 0.5, 0.3, 120), 14.0, 0.36)
    bubbling(s, 14.0, 20.9, 9, 34, 0.17)
    for t0 in (14.3, 16.1, 17.8, 19.1, 20.0):
        add(s, whoosh(1.1), t0, 0.16 + (t0 - 14) * 0.035, rng.uniform(-0.5, 0.5))
    for t0 in (16.5, 17.6, 18.5, 19.4, 19.9, 20.4):
        add(s, crack(), t0, 0.24, rng.uniform(-0.7, 0.7))
    # 4: eruption
    add(s, explosion(), 21.0, 0.95)
    add(s, explosion()[: int(2.5 * SR)] * env(2.5, 0.01, 1.0), 24.6, 0.16, 0.4)
    roar = norm(bp(noise(9.0), 140, 1500)) * (0.7 + 0.3 * norm(lp(noise(9.0), 9))) * env(9.0, 0.4, 1.2)
    add(s, roar, 21.2, 0.13)
    add(s, rumble(9.0, 0.1, 1.0, 110), 21.0, 0.22)
    add(s, clicks(8.0, 14, 100, 900, 45), 22.0, 0.3)
    for t0 in (23.6, 25.9, 28.1):  # volcanic lightning
        add(s, crack(), t0, 0.34, rng.uniform(-0.5, 0.5))
        add(s, rumble(1.2, 0.02, 0.9, 300), t0 + 0.05, 0.22)
    # 5: lava flow
    add(s, norm(hp(noise(9.0), 3800)) * env(9.0, 0.6, 0.6), 30.0, 0.035)
    add(s, clicks(9.0, 45, 2000, 9000), 30.0, 0.2)
    fire = norm(lp(noise(8.6), 650)) * (0.65 + 0.35 * norm(lp(noise(8.6), 13))) * env(8.6, 1.0, 1.0)
    add(s, fire, 30.4, 0.12, -0.2)
    for t0 in (31.2, 32.9, 34.1, 36.2, 37.8):
        add(s, crack(), t0, 0.19, rng.uniform(-0.7, 0.7))
    add(s, norm(bp(noise(3.6), 2500, 11000)) * env(3.6, 0.5, 1.2), 35.6, 0.13, 0.25)  # steam
    # 6: ash fall
    add(s, wind(9.4, 0.31), 38.8, 0.2)
    add(s, clicks(8.4, 80, 2500, 8000), 40.0, 0.12)
    add(s, rumble(9.0, 1.0, 1.5), 39.0, 0.2)
    # 7: aftermath
    add(s, wind(7.2, 0.18, 150, 600), 48.0, 0.11)
    add(s, clicks(6.6, 12, 1500, 7000), 48.6, 0.22)
    add(s, norm(bp(noise(5.0), 3000, 10000)) * env(5.0, 1.5, 2.0), 49.5, 0.03)
    add(s, rumble(4.0, 0.5, 3.0), 48.0, 0.14)
    # 8: rain, birds return, final impact
    add(s, rain(3.0), 54.8, 0.17)
    birds(s, 56.8, 59.4, 10, 0.1)
    add(s, whoosh(1.0, 300, 3000), 56.7, 0.16)
    add(s, explosion()[: int(1.7 * SR)] * env(1.7, 0.01, 0.9), 58.3, 0.28)
    return reverb(s, 1.2, 0.12)


# ------------------------------------------------------------------ mix
def mix(out_wav):
    voice, lengths = narration()
    follow = np.abs(voice)
    follow = signal.fftconvolve(follow, np.ones(int(0.25 * SR)) / int(0.25 * SR), mode="same")
    duck = np.clip(follow / 0.035, 0, 1)
    duck = signal.fftconvolve(duck, np.ones(int(0.18 * SR)) / int(0.18 * SR), mode="same")
    duck = np.clip(duck, 0, 1)[:, None]
    total = (voice[:, None] * 1.35
             + music() * 0.6 * (1 - 0.72 * duck)
             + effects() * 0.85 * (1 - 0.64 * duck))
    total = np.stack([hp(total[:, 0], 28), hp(total[:, 1], 28)], 1)
    total = np.tanh(total * 1.1)  # soft limiter
    total *= 0.8 / np.max(np.abs(total))
    total[-int(0.3 * SR):] *= np.linspace(1, 0, int(0.3 * SR))[:, None]
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((total * 32767).astype("<i2").tobytes())
    return lengths
