"""Sound track: the narrator files plus original music and effects made with numpy.

Nothing is sampled or downloaded, so there is no music licence to worry about.
"""
import pathlib
import subprocess
import wave

import numpy as np
from scipy import signal

import scenes as S

HERE = pathlib.Path(__file__).resolve().parent
SR = 48000
N = int(SR * S.DURATION)
rng = np.random.default_rng(11)


# ------------------------------------------------------------------ basics
def tt(d):
    return np.arange(int(d * SR)) / SR


def noise(d):
    return rng.standard_normal(int(d * SR))


def _filt(x, kind, f, order=2):
    return signal.sosfilt(signal.butter(order, f, kind, fs=SR, output="sos"), x)


def lp(x, f, order=2):
    return _filt(x, "lowpass", f, order)


def hp(x, f, order=2):
    return _filt(x, "highpass", f, order)


def bp(x, lo, hi, order=2):
    return _filt(x, "bandpass", [lo, hi], order)


def norm(x):
    return x / (np.max(np.abs(x)) + 1e-9)


def env(d, attack=0.01, release=0.1):
    t = tt(d)
    return np.clip(t / max(attack, 1e-4), 0, 1) * np.clip((d - t) / max(release, 1e-4), 0, 1)


def hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def add(bus, sig, at, gain=1.0, pan=0.0):
    """Mix a mono or stereo signal into the stereo bus at `at` seconds."""
    s = int(at * SR)
    if sig.ndim == 1:
        sig = np.stack([sig * np.sqrt((1 - pan) / 2), sig * np.sqrt((1 + pan) / 2)], 1) * 1.414
    if s < 0:
        sig, s = sig[-s:], 0
    n = min(len(sig), N - s)
    if n > 0:
        bus[s:s + n] += sig[:n] * gain


def reverb(x, decay=2.0, mix=0.25):
    n = int(decay * SR)
    out = x.copy()
    for ch in range(2):
        ir = lp(noise(decay), 4500) * np.exp(-np.arange(n) / SR * 5 / decay)
        ir /= np.sqrt(np.sum(ir ** 2))
        out[:, ch] += signal.fftconvolve(x[:, ch], ir)[:len(x)] * mix
    return out


# ------------------------------------------------------------------ instruments
def saw(f, d, detune=0.0, vib=0.0, harmonics=22):
    t = tt(d)
    phase = 2 * np.pi * f * (1 + detune) * t + vib * np.sin(2 * np.pi * 5.1 * t)
    top = max(1, min(harmonics, int(9000 / f)))
    return sum(np.sin(k * phase) / k for k in range(1, top + 1)) * 0.6


def strings(midi, d, attack=0.7, release=0.8, bright=2200):
    f = hz(midi)
    st = np.stack([saw(f, d, -0.004, 0.5) + saw(f, d, 0.001),
                   saw(f, d, 0.004, 0.7) + saw(f, d, -0.0015)], 1)
    for ch in range(2):
        st[:, ch] = lp(st[:, ch], bright) * env(d, attack, release)
    return st * 0.5


def choir(midi, d, attack=0.8, release=1.0):
    """Sung "ah": detuned saws through three vowel formants."""
    f = hz(midi)
    out = []
    for ch, spread in enumerate((-1, 1)):
        x = sum(saw(f, d, spread * k * 0.0035, 1.1 + 0.3 * k) for k in range(1, 4))
        y = bp(x, 650, 950) * 1.0 + bp(x, 1000, 1350) * 0.7 + bp(x, 2500, 3200) * 0.25 + lp(x, 450) * 0.35
        out.append(y * env(d, attack, release) * 0.4)
    return np.stack(out, 1)


def brass(midi, d):
    f, t = hz(midi), tt(d)
    x = saw(f, d, 0.002) + saw(f, d, -0.003)
    x = lp(x, 700) + lp(x, 3000) * np.exp(-t * 1.7) * 0.8
    return x * env(d, 0.06, 0.4) * 0.55


def piano(midi, d=2.4):
    f, t = hz(midi), tt(d)
    x = sum(np.sin(2 * np.pi * f * k * t * (1 + 0.0004 * k * k)) * np.exp(-t * (1.2 + k * 0.85)) / k ** 1.3
            for k in range(1, 8))
    hammer = lp(noise(d), 2500) * np.exp(-t * 90) * 0.12
    return (x + hammer) * env(d, 0.004, 0.35)


def sine_pad(midi, d, attack=1.0, release=1.0):
    f, t = hz(midi), tt(d)
    x = np.sin(2 * np.pi * f * t + 1.6 * np.sin(2 * np.pi * 0.33 * t)) + 0.3 * np.sin(4 * np.pi * f * t)
    return x * env(d, attack, release)


def pulse(midi, d=0.16, bright=2400):
    """Short electronic blip for the tension ostinato."""
    f, t = hz(midi), tt(d)
    x = np.sign(np.sin(2 * np.pi * f * t)) * 0.6 + np.sin(2 * np.pi * f * 2 * t) * 0.2
    return lp(x, bright) * np.exp(-t * 16) * env(d, 0.003, 0.03)


def taiko(d=1.0, pitch=1.0):
    t = tt(d)
    f = 46 * pitch + 80 * pitch * np.exp(-t * 22)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 4.8)
    skin = lp(noise(d), 1800) * np.exp(-t * 28) * 0.5
    return (body + skin) * env(d, 0.002, 0.05)


def cymbal(d=3.0):
    return hp(noise(d), 5200) * np.exp(-tt(d) * 1.5) * 0.5


def reverse_cymbal(d=1.2):
    t = tt(d)
    return hp(noise(d), 3500) * (t / d) ** 3 * env(d, 0.01, 0.012)


def boom(d=2.6, low=28):
    """Deep cinematic hit: falling sub bass plus a burst of filtered noise."""
    t = tt(d)
    f = low + 85 * np.exp(-t * 6)
    sub = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 1.6)
    crack = norm(lp(noise(d), 900)) * np.exp(-t * 7) * 0.8
    tail = norm(lp(noise(d), 160)) * np.exp(-t * 1.9) * 0.5
    return np.tanh((sub * 1.4 + crack + tail) * 1.4) * env(d, 0.003, 0.4)


def rumble(d, attack=1.0, release=1.0, cutoff=110):
    x = norm(lp(noise(d), cutoff))
    mid = norm(bp(noise(d), 60, 240)) * 0.4  # keeps it audible on phone speakers
    return (x + mid) * (0.75 + 0.25 * norm(lp(noise(d), 4))) * env(d, attack, release)


def whoosh(d, lo=250, hi=2600):
    x = noise(d)
    k = np.sin(np.pi * tt(d) / d)
    return norm(bp(x, lo, lo * 3) * (1 - k) + bp(x, hi / 2, hi) * k) * k ** 2


def wind(d, rate=0.23, lo=180, hi=900):
    t = tt(d)
    a, b = norm(bp(noise(d), lo, lo * 2.2)), norm(bp(noise(d), hi / 2, hi))
    k = 0.5 + 0.5 * np.sin(2 * np.pi * rate * t)
    return (a * (1 - k * 0.6) + b * k * 0.6) * env(d, 0.6, 0.6)


def waves(d, period=3.2, phase=0.0):
    """Surf: noise that swells and drains."""
    t = tt(d)
    swell = (0.5 + 0.5 * np.sin(2 * np.pi * (t / period + phase))) ** 2
    body = norm(bp(noise(d), 180, 1400)) * (0.25 + swell)
    hiss = norm(bp(noise(d), 2000, 7000)) * np.roll(swell, int(0.35 * SR)) ** 2 * 0.45
    return (body + hiss) * env(d, 0.6, 0.6)


def chirp(f0, f1, d):
    t = tt(d)
    f = f0 + (f1 - f0) * t / d
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / d) ** 2


def bubbles(bus, start, end, rate, gain):
    t = start
    while t < end:
        f = rng.uniform(280, 900)
        add(bus, chirp(f, f * 2.1, rng.uniform(0.05, 0.13)), t, gain * rng.uniform(0.4, 1), rng.uniform(-0.7, 0.7))
        t += rng.exponential(1.0 / rate)


def crickets(bus, start, end, gain):
    for pan, f, gap, off in ((-0.6, 4300, 0.62, 0.0), (0.5, 4750, 0.81, 0.3), (0.1, 3900, 1.07, 0.55)):
        t = start + off
        while t < end - 0.2:
            for k in range(3):
                add(bus, chirp(f, f * 1.01, 0.032), t + k * 0.052, gain, pan)
            t += gap


def horn(d=0.22):
    x = saw(392, d, 0.0) + saw(494, d, 0.0)
    return lp(x, 1800) * env(d, 0.01, 0.04)


def owl_hoot():
    out = np.zeros(int(1.3 * SR))
    for at, d, f in ((0.0, 0.28, 410), (0.42, 0.75, 385)):
        t = tt(d)
        x = np.sin(2 * np.pi * f * t + 0.9 * np.sin(2 * np.pi * 7 * t)) + 0.18 * np.sin(4 * np.pi * f * t)
        s = int(at * SR)
        out[s:s + len(x)] += (x + lp(noise(d), 700) * 0.12) * env(d, 0.06, 0.16)
    return out


def tuko():
    """The "tu-ko" call of a gecko, a familiar Filipino night sound."""
    out = np.zeros(int(0.6 * SR))
    for at, d, f0, f1 in ((0.0, 0.13, 720, 560), (0.2, 0.32, 610, 370)):
        t = tt(d)
        phase = 2 * np.pi * np.cumsum(f0 + (f1 - f0) * t / d) / SR
        x = bp(np.sign(np.sin(phase)) * (0.7 + 0.3 * np.sin(2 * np.pi * 55 * t)), 350, 2200)
        s = int(at * SR)
        out[s:s + len(x)] += x * env(d, 0.01, 0.07)
    return out


def blip(f, d=0.12):
    t = tt(d)
    return (np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * f * 2.01 * t)) * np.exp(-t * 26) * env(d, 0.002, 0.02)


def shimmer(d=1.0, base=1200):
    t = tt(d)
    x = sum(np.sin(2 * np.pi * base * m * t + rng.uniform(0, 6)) * (0.5 + 0.5 * np.sin(2 * np.pi * (6 + m * 2.3) * t))
            for m in (1, 1.5, 2, 2.67, 3.56))
    return x * env(d, 0.05, d * 0.8) * 0.2


def thump():
    t = tt(0.28)
    f = 42 + 40 * np.exp(-t * 30)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 16) * env(0.28, 0.004, 0.05)


# ------------------------------------------------------------------ music
def chord(bus, notes, at, d, gain, voice=strings, **kw):
    for i, n in enumerate(notes):
        add(bus, voice(n, d, **kw), at, gain / len(notes) ** 0.5, (i % 3 - 1) * 0.35)


def music():
    m = np.zeros((N, 2))
    # 1: instant bass hit and a rising wall of strings, then the drop-out
    add(m, taiko(1.2, 0.55), 0.0, 0.9)
    add(m, brass(38, 1.1), 0.0, 0.5)
    for i, n in enumerate((50, 57, 62, 63, 68, 74)):
        add(m, strings(n, 1.0, 0.85, 0.06, 3800), 0.14 + i * 0.03, 0.2, (i % 3 - 1) * 0.5)
    add(m, reverse_cymbal(1.05), 0.1, 0.5)
    chord(m, [38, 45], 1.5, 1.5, 0.45, attack=0.5, bright=700)
    # 2: dark ambient, suspenseful piano
    chord(m, [38, 45, 50, 53], 2.5, 4.4, 0.42, attack=1.2, bright=1100)
    chord(m, [34, 41, 50, 53], 6.6, 4.1, 0.42, attack=1.0, bright=1000)
    for at, n in ((2.9, 74), (3.6, 69), (4.3, 73), (5.9, 62), (6.9, 70), (7.6, 65), (8.3, 69), (9.3, 61), (9.9, 74)):
        add(m, piano(n), at, 0.2, 0.3 if n % 2 else -0.3)
    # 3: mysterious strings, deep underwater tones
    for at, notes in ((10.4, [43, 50, 55, 58]), (13.4, [39, 46, 55, 58]), (16.4, [41, 48, 53, 57]),
                      (19.0, [38, 45, 53, 58])):
        chord(m, notes, at, 3.3, 0.4, attack=1.0, bright=1500)
    for at, n in ((10.6, 31), (14.2, 27), (18.6, 26)):
        add(m, sine_pad(n, 3.8), at, 0.3)
    for i, n in enumerate((74, 70, 67, 69, 74, 75, 70, 67, 72, 69)):
        add(m, sine_pad(n, 1.3, 0.4, 0.8), 11.0 + i * 1.02, 0.05, 0.6 if i % 2 else -0.6)
    # 4: emotional piano and soft strings
    prog = ([41, 53, 57, 60, 64], [45, 52, 57, 60, 64], [46, 53, 57, 62, 65], [48, 55, 60, 64, 67])
    for i, ch in enumerate(prog):
        at = 21.4 + i * 2.65
        chord(m, ch[:4], at, 3.0, 0.3, attack=0.8, bright=1700)
        for j, n in enumerate((ch[1], ch[2], ch[3], ch[4], ch[3], ch[2])):
            add(m, piano(n + 12, 1.8), at + j * 0.44, 0.12, -0.25 + j * 0.1)
    for at, n in ((21.6, 81), (23.0, 79), (24.3, 76), (26.9, 77), (28.4, 74), (29.6, 79), (30.9, 76)):
        add(m, piano(n), at, 0.16)
    # 5: building tension with electronic pulses
    for i, (root, at) in enumerate(((38, 32.0), (38, 35.0), (34, 38.0), (36, 41.0))):
        chord(m, [root, root + 7, root + 12, root + 15 + (i > 1)], at, 3.4, 0.34 + i * 0.07, attack=0.8,
              bright=1100 + i * 600)
    step = 60 / 112 / 4
    pattern = (50, 62, 57, 62, 53, 62, 57, 65)
    for i in range(int(12.0 / step)):
        k = i * step / 12.0
        add(m, pulse(pattern[i % 8], bright=900 + 4200 * k), 32.1 + i * step, 0.05 + 0.13 * k,
            0.5 if i % 2 else -0.5)
        if i % 8 == 0 or (k > 0.6 and i % 4 == 0):
            add(m, taiko(0.8, 0.85), 32.1 + i * step, 0.2 + 0.4 * k)
    add(m, reverse_cymbal(2.0), 42.2, 0.4)
    # 6: "pero teka" stop, then the revelation
    add(m, taiko(1.4, 0.6), 44.3, 0.8)
    chord(m, [50, 51, 56], 44.3, 1.6, 0.3, attack=0.02, bright=1600)
    for i, (at, ch) in enumerate(((46.0, [46, 53, 58, 62, 65]), (48.6, [48, 55, 60, 64, 67]),
                                  (51.2, [50, 57, 62, 66, 69]), (53.4, [43, 55, 59, 62, 67]))):
        chord(m, ch, at, 2.9, 0.42 + i * 0.04, attack=0.35, bright=3000)
        for n in ch[2:]:
            add(m, brass(n, 1.8), at, 0.09)
        add(m, taiko(1.2, 0.75), at, 0.42)
    add(m, cymbal(2.6), 51.2, 0.25)
    # 7: epic climax with choir
    bar = 2.2
    prog = ([38, 50, 57, 62, 65], [34, 46, 58, 62, 65], [41, 53, 57, 60, 65], [36, 48, 60, 64, 67],
            [38, 50, 57, 65, 69], [34, 46, 58, 65, 70])
    for i, ch in enumerate(prog):
        at = 55.0 + i * bar
        k = i / (len(prog) - 1)
        chord(m, ch[:4], at, bar + 0.5, 0.3 + 0.2 * k, attack=0.5, bright=2000 + 1800 * k)
        chord(m, ch[2:], at, bar + 0.4, 0.12 + 0.34 * k, voice=choir, attack=0.6)
        add(m, taiko(1.3, 0.65), at, 0.28 + 0.35 * k)
        if i >= 3:
            for j in range(1, 4):
                add(m, taiko(0.5, 1.25), at + j * bar / 4, 0.18 + 0.2 * k, 0.4 if j % 2 else -0.4)
    for at, n in ((55.6, 74), (57.2, 77), (59.4, 81), (61.6, 79), (63.8, 77), (64.9, 81), (66.1, 82)):
        add(m, piano(n), at, 0.14)
    add(m, reverse_cymbal(1.6), S.QUESTION_AT - 1.6, 0.6)
    # the question: full orchestra and choir
    q = S.QUESTION_AT
    chord(m, [38, 50, 57, 62, 65, 69], q, S.BLACK_AT - q, 0.8, attack=0.08, release=0.05, bright=4200)
    chord(m, [62, 65, 69, 74], q, S.BLACK_AT - q, 0.75, voice=choir, attack=0.1, release=0.05)
    for i in range(10):
        add(m, taiko(0.8, 0.7 if i % 2 == 0 else 1.1), q + i * 0.34, 0.45 + i * 0.035)
    add(m, cymbal(3.2), q, 0.5)
    # final words: one last massive chord that stops dead
    f = S.FINAL_AT
    stop = 2.45
    chord(m, [26, 38, 50, 57, 62, 66], f, stop, 0.95, attack=0.02, release=0.06, bright=4800)
    chord(m, [62, 66, 69, 74, 78], f, stop, 0.9, voice=choir, attack=0.05, release=0.06)
    for n in (50, 57, 62, 66):
        add(m, brass(n, stop), f, 0.22)
    add(m, taiko(2.2, 0.5), f, 1.0)
    add(m, cymbal(stop), f, 0.55)
    return reverb(m, 2.4, 0.3)


# ------------------------------------------------------------------ sound effects
def effects():
    s = np.zeros((N, 2))
    # 1: cinematic boom, space rumble, then sudden silence
    add(s, boom(1.2), 0.0, 0.75)
    add(s, rumble(1.1, 0.4, 0.05), 0.1, 0.45)
    add(s, whoosh(0.7, 200, 3200), 0.25, 0.4)
    for at in (0.5, 0.68, 0.83, 0.95):
        add(s, hp(noise(0.09), 1500) * np.exp(-tt(0.09) * 40), at, 0.2, rng.uniform(-0.7, 0.7))
    add(s, boom(1.5, 24), 1.18, 1.0)
    add(s, shimmer(0.6, 2100), 1.42, 0.2)
    add(s, rumble(1.3, 0.2, 0.6), 1.5, 0.25)
    add(s, whoosh(0.6), 2.25, 0.35)
    # 2: night wind, distant city, crickets, the Moon powering down
    add(s, wind(8.0, 0.2), 2.5, 0.2)
    add(s, norm(lp(noise(7.9), 420)) * env(7.9, 0.8, 0.8), 2.5, 0.11)
    crickets(s, 2.7, 10.2, 0.045)
    for at, pan in ((3.4, -0.7), (3.68, -0.7), (7.9, 0.75)):
        add(s, lp(horn(), 1100), at, 0.045, pan)
    vanish = S.said(2, "mawawala") - 0.1
    down = tt(1.4)
    add(s, np.sin(2 * np.pi * np.cumsum(620 * np.exp(-down * 1.9) + 38) / SR) * env(1.4, 0.02, 0.5), vanish, 0.32)
    add(s, shimmer(1.3, 1500), vanish, 0.35)
    add(s, boom(1.8, 30), vanish + 0.1, 0.35)
    add(s, whoosh(1.5), 8.3, 0.4)
    # 3: space hum, the pull snapping, dive, surf, underwater
    dive = S.STARTS[2] + S.TIDE_DIVE
    add(s, rumble(S.TIDE_DIVE, 0.5, 0.3, 90), S.STARTS[2], 0.28)
    add(s, shimmer(2.2, 520), 10.8, 0.22)
    snap = S.said(3, "Mawawala", 1)
    add(s, np.sin(2 * np.pi * np.cumsum(900 * np.exp(-tt(0.8) * 4) + 60) / SR) * env(0.8, 0.005, 0.3), snap, 0.3)
    add(s, whoosh(1.0, 300, 4000), dive - 0.9, 0.55)
    splash = norm(bp(noise(0.9), 500, 6000)) * np.exp(-tt(0.9) * 5)
    add(s, splash, dive - 0.1, 0.45)
    add(s, waves(19.3 - dive, 2.3), dive, 0.3)
    add(s, chirp(1900, 1300, 0.25), dive + 0.9, 0.06, -0.6)  # sea bird
    add(s, chirp(2100, 1500, 0.22), dive + 1.25, 0.05, -0.6)
    add(s, whoosh(1.4, 120, 900), 18.6, 0.65)
    add(s, splash, 19.15, 0.3)
    add(s, rumble(2.6, 0.5, 0.6, 180), 19.0, 0.4)
    add(s, norm(lp(noise(2.6), 500)) * env(2.6, 0.5, 0.5), 19.0, 0.2)
    bubbles(s, 19.1, 21.3, 9, 0.11)
    # 4: gentle surf, night animals, soft wind
    add(s, waves(10.8, 3.4, 0.2), 21.3, 0.24, -0.15)
    add(s, wind(10.6, 0.15, 150, 700), 21.4, 0.09)
    crickets(s, 21.6, 31.8, 0.06)
    for at in (22.0, 23.1, 24.3, 25.2):  # flippers on sand
        add(s, norm(bp(noise(0.4), 500, 2600)) * env(0.4, 0.15, 0.2), at, 0.11, 0.2)
    add(s, tuko(), 24.0, 0.12, 0.65)
    add(s, tuko(), 24.75, 0.09, 0.65)
    add(s, whoosh(1.3), 25.9, 0.2)
    add(s, owl_hoot(), 27.3, 0.3, -0.55)
    add(s, owl_hoot(), 29.9, 0.2, -0.55)
    for at in (27.9, 29.0, 30.6):
        add(s, splash, at, 0.1, 0.4)
    for at in (28.3, 28.42, 28.6, 30.1, 30.2):
        add(s, hp(noise(0.03), 2500) * np.exp(-tt(0.03) * 160), at, 0.2, -0.3)
    for i, word in enumerate(("paghahanap", "paglalakbay", "pagpaparami")):
        add(s, blip(880 * 1.26 ** i), S.said(4, word) - 0.15, 0.16)
    # 5: deep space, orbital whooshes, low rumble
    add(s, rumble(12.2, 1.5, 0.6, 85), 32.0, 0.32)
    add(s, shimmer(3.0, 420), 32.0, 0.18)
    for at, pan in ((32.1, -0.5), (35.4, 0.5), (38.4, -0.4), (40.3, 0.5), (42.0, 0.0)):
        add(s, whoosh(1.5, 150, 1500), at, 0.26, pan)
    wob = S.said(5, "Posibleng")
    t = tt(4.0)
    add(s, np.sin(2 * np.pi * np.cumsum(120 + 34 * np.sin(2 * np.pi * 0.25 * t * 6)) / SR) * env(4.0, 0.5, 1.0),
        wob, 0.17)
    # 6: digital reveal, deep impacts, holograms
    add(s, boom(2.0, 30), 44.25, 0.7)
    for k in range(6):
        add(s, blip(600 * 1.19 ** k, 0.07), 44.45 + k * 0.055, 0.14)
    for at in (S.said(6, "titigil") + 0.3, S.said(6, "gravity"), S.said(6, "orbit")):
        add(s, boom(1.3, 34), at, 0.4)
        add(s, blip(1320), at + 0.02, 0.28)
        add(s, blip(1760), at + 0.13, 0.28)
        add(s, shimmer(0.9, 1700), at + 0.05, 0.22)
    add(s, whoosh(1.8, 200, 2200), 47.6, 0.3)
    add(s, rumble(10.6, 1.0, 1.0, 80), 44.4, 0.14)
    # 7: atmosphere, the explosion of light, the last heartbeat
    add(s, rumble(13.0, 2.0, 1.0), 55.0, 0.18)
    add(s, shimmer(1.6, 900), S.said(7, "maliit") - 0.2, 0.2)
    lost = S.said(7, "mawala")
    for k in range(7):
        add(s, blip(500 - k * 40, 0.06), lost + k * 0.09, 0.16, 0.5)
    q = S.QUESTION_AT
    add(s, whoosh(1.4, 200, 5000), q - 1.1, 0.7)
    add(s, boom(3.4, 22), q, 1.0)
    add(s, rumble(S.BLACK_AT - q, 0.2, 0.05, 150), q, 0.5)
    add(s, boom(2.4, 24), S.FINAL_AT, 0.9)
    for at, g in ((S.FINAL_AT + 1.75, 0.8), (S.FINAL_AT + 2.03, 0.55)):
        add(s, thump(), at, g)
    return reverb(s, 1.3, 0.13)


# ------------------------------------------------------------------ narrator and mix
def load_mp3(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32).astype(np.float64)


def narration():
    bus = np.zeros(N)
    for line, at in S.VOICE_AT.items():
        x = load_mp3(HERE / "voice" / f"line{line}.mp3")
        x = hp(x, 65)
        x = x + bp(x, 90, 240) * 0.45 + bp(x, 2500, 5500) * 0.25  # warmth and clarity
        speech = x[np.abs(x) > 0.02]
        x *= 0.16 / (np.sqrt(np.mean(speech ** 2)) + 1e-9)
        x = np.tanh(x * 1.6) / 1.6  # gentle compression
        s = int(at * SR)
        bus[s:s + len(x)] += x[:N - s]
    return bus


def _smooth(x, seconds):
    k = int(seconds * SR)
    return signal.fftconvolve(x, np.ones(k) / k, mode="same")


def mix(out_wav):
    voice = narration()
    speaking = np.clip(_smooth(np.abs(voice), 0.2) / 0.02, 0, 1)
    speaking = np.clip(_smooth(speaking, 0.25), 0, 1)
    talk = speaking > 0.9
    level = np.sqrt(np.mean(voice[talk] ** 2))

    mus, fx = music(), effects()
    # under the narrator: music about 25 % of the voice level, effects about 32 %
    mus *= 0.25 * level / np.sqrt(np.mean(mus[talk] ** 2))
    fx *= 0.32 * level / np.sqrt(np.mean(fx[talk] ** 2))
    lift_mus = (1 + 1.5 * (1 - speaking))[:, None]  # both rise when nobody speaks
    lift_fx = (1 + 0.9 * (1 - speaking))[:, None]
    # loud hits must never cover the narrator
    loud = np.sqrt(np.maximum(_smooth(fx.mean(1) ** 2, 0.15), 0)) + 1e-9
    fx *= (1 - speaking * (1 - np.minimum(1, 0.5 * level / loud)))[:, None]
    total = voice[:, None] + mus * lift_mus + fx * lift_fx
    total = np.stack([hp(total[:, 0], 28), hp(total[:, 1], 28)], 1)
    total *= 1.35
    total = np.tanh(total * 1.05) / 1.05  # soft limiter

    def silence(a, b, fade=0.012):
        i, j, f = int(a * SR), int(b * SR), int(fade * SR)
        total[i - f:i] *= np.linspace(1, 0, f)[:, None]
        total[i:j] = 0
        total[j:j + f] *= np.linspace(0, 1, len(total[j:j + f]))[:, None]

    silence(S.BLACK_AT, S.FINAL_AT - 0.02)  # cut to black
    silence(S.FINAL_AT + 2.55, S.DURATION - 0.02)  # sudden silence after the last heartbeat
    total *= 0.89 / np.max(np.abs(total))  # about -1 dBFS
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((total * 32767).astype("<i2").tobytes())
