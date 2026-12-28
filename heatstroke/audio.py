"""The whole sound track, synthesised with numpy (no samples, no voices, no licences).

Two stems are built, music and effects, so each can be checked scene by scene.
Effects tied to something on screen take their times from timeline.py.
"""
import wave

import numpy as np
from scipy import signal

from timeline import (BIG_CUTS, CELL_BURSTS, CUTS, DURATION, FINAL_HIT, FINAL_TEXT, FOOTSTEPS, HIGHLIGHTS, HOPEFUL,
                      MUSCLE_TEARS, NEURON_FIRES, POUR_SECONDS, POURS, S1_BODY, S1_XRAY, S2_BRAIN, S2_NEURONS, S2_SEIZE,
                      S2_STUMBLE, S3_CHAMBERS, S3_SKIN, S3_VESSEL, S4_CASCADE, S4_CELLS, S4_KIDNEY, S5_ER, SCENES, SILENCE,
                      STUMBLES, TEMP_STEPS, beats, bpm)

SR = 44100
N = int(DURATION * SR)
RNG = np.random.default_rng(42)


# ------------------------------------------------------------ building blocks
def _t(seconds):
    return np.arange(int(seconds * SR)) / SR


def _noise(seconds):
    return RNG.uniform(-1, 1, int(seconds * SR))


def _filter(x, kind, freq, order=2):
    return signal.sosfilt(signal.butter(order, freq, kind, fs=SR, output="sos"), x)


def _norm(x):
    return x / (np.abs(x).max() + 1e-9)


def _fade(x, attack=0.01, release=0.05):
    n = len(x)
    a, r = min(n, int(attack * SR)), min(n, int(release * SR))
    env = np.ones(n)
    if a:
        env[:a] = np.linspace(0, 1, a)
    if r:
        env[n - r:] *= np.linspace(1, 0, r)
    return x * env


def _osc(freq):
    """Sine whose frequency is given sample by sample."""
    return np.sin(2 * np.pi * np.cumsum(freq) / SR)


def _saw(f, seconds, partials=14):
    t = _t(seconds)
    top = max(1, min(partials, int(8000 / f)))
    return sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, top + 1)) * 0.6


def _hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


class Mix:
    def __init__(self):
        self.buf = np.zeros((N, 2))

    def add(self, at, sig, gain=1.0, pan=0.0):
        """pan: -1 left .. +1 right."""
        i = int(at * SR)
        if i >= N or i < 0:
            return
        sig = sig[:N - i] * gain
        angle = (pan + 1) * np.pi / 4
        self.buf[i:i + len(sig), 0] += sig * np.cos(angle)
        self.buf[i:i + len(sig), 1] += sig * np.sin(angle)


# ------------------------------------------------------------ instruments
def strings(notes, seconds, attack=1.0, release=1.0, bright=2200, tremolo=0.0, rate=9.0):
    """A small detuned string section holding a chord."""
    t = _t(seconds)
    x = sum(_saw(_hz(m) * d, seconds, 10) for m in notes for d in (0.994, 1.0, 1.007)) / (3 * len(notes))
    x = _filter(x, "lowpass", bright)
    if tremolo:
        x *= 1 - tremolo * (0.5 + 0.5 * np.sin(2 * np.pi * rate * t))
    return _fade(x, attack, release)


def bass(midi, seconds, decay=1.4):
    t = _t(seconds)
    f = _hz(midi)
    x = np.sin(2 * np.pi * f * t) + 0.45 * np.sin(4 * np.pi * f * t) + 0.2 * np.sin(6 * np.pi * f * t)
    return _fade(x * np.exp(-t * decay), 0.02, 0.15)


def bell(midi, seconds=2.4, decay=2.2):
    t = _t(seconds)
    f = _hz(midi)
    x = sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-t * decay * r ** 0.5)
            for r, a in ((1, 1.0), (2.76, 0.4), (5.4, 0.2)))
    return _fade(x, 0.004, 0.2)


def taiko(f=70, seconds=0.7):
    t = _t(seconds)
    body = _osc(f * (1 + 1.3 * np.exp(-t * 30))) * np.exp(-t * 6.5)
    skin = _filter(_noise(seconds), "bandpass", (90, 1600)) * np.exp(-t * 28)
    return _fade(body + 0.7 * skin, 0.002, 0.08)


def tick(seconds=0.09):
    t = _t(seconds)
    return _fade(_filter(_noise(seconds), "highpass", 5000) * np.exp(-t * 60), 0.001, 0.01)


def boom(seconds=2.6):
    t = _t(seconds)
    low = _osc(34 + 70 * np.exp(-t * 7)) * np.exp(-t * 1.5)
    hit = _filter(_noise(seconds), "lowpass", 700) * np.exp(-t * 6)
    return _fade(low + 1.3 * hit, 0.002, 0.4)


def whoosh(seconds=0.7, lo=300, hi=3500):
    t = _t(seconds)
    return _norm(_filter(_noise(seconds), "bandpass", (lo, hi))) * np.sin(np.pi * t / seconds) ** 2.5


def riser(seconds, f0=180, f1=900):
    t = _t(seconds)
    f = f0 * (f1 / f0) ** (t / seconds)
    x = _osc(f) + 0.6 * _osc(f * 1.013) + 0.4 * _osc(f * 1.5)
    air = _filter(_noise(seconds), "highpass", 1500) * 0.6
    return _fade((x / 2 + air) * (t / seconds) ** 2.2, 0.05, 0.03)


def thump(f=58, seconds=0.4):
    t = _t(seconds)
    sweep = f * (0.6 + 0.9 * np.exp(-t * 24))
    body = _osc(sweep) * np.exp(-t * 9) + 0.5 * _osc(sweep * 3.1) * np.exp(-t * 18)
    knock = _norm(_filter(_noise(seconds), "bandpass", (180, 700))) * np.exp(-t * 34)
    return _fade(body + 0.45 * knock, 0.002, 0.05)


def beep(f=1180, seconds=0.1):
    t = _t(seconds)
    return _fade(np.sin(2 * np.pi * f * t) + 0.2 * np.sin(4 * np.pi * f * t), 0.004, 0.02)


def step():
    """A boot on dry, cracked earth."""
    seconds = 0.24
    t = _t(seconds)
    grit = _filter(_noise(seconds), "bandpass", (700, 4200)) * np.exp(-t * 22) * (RNG.random(len(t)) > 0.55)
    return _fade(_norm(grit) + 0.7 * thump(80, seconds), 0.002, 0.03)


def breath(seconds, inhale):
    """Air moving in or out; pure filtered noise, no voice."""
    t = _t(seconds)
    band = (900, 3200) if inhale else (350, 1700)
    x = _norm(_filter(_noise(seconds), "bandpass", band))
    return x * np.sin(np.pi * t / seconds) ** (1.6 if inhale else 1.0)


def zap(seconds=0.22):
    t = _t(seconds)
    crack = _filter(_noise(seconds), "highpass", 1800) * (RNG.random(len(t)) > 0.86)
    buzz = np.sign(np.sin(2 * np.pi * 110 * t)) * 0.25 * _filter(_noise(seconds), "lowpass", 3000)
    return _fade(_norm(crack + buzz) * np.exp(-t * 11), 0.001, 0.03)


def bubble():
    seconds = 0.05 + RNG.random() * 0.09
    t = _t(seconds)
    f0 = 160 + RNG.random() * 520
    return _osc(f0 * (1 + 1.6 * t / seconds)) * np.sin(np.pi * t / seconds) ** 2


def squelch(seconds=0.5):
    t = _t(seconds)
    x = _filter(_noise(seconds), "bandpass", (150, 1100)) * (0.55 + 0.45 * np.sin(2 * np.pi * 23 * t * (1 - t)))
    return _fade(_norm(x) * np.exp(-t * 6), 0.01, 0.1)


def clink():
    seconds = 0.35
    t = _t(seconds)
    f = 2300 + RNG.random() * 3200
    return _fade(np.sin(2 * np.pi * f * t) * np.exp(-t * 18) + 0.5 * np.sin(2 * np.pi * f * 2.31 * t) * np.exp(-t * 26),
                 0.001, 0.05)


def water_pour(seconds):
    t = _t(seconds)
    rush = _filter(_noise(seconds), "bandpass", (400, 6000))
    gurgle = sum(_osc(300 + 180 * np.sin(2 * np.pi * (3 + k) * t + k)) for k in range(3)) / 3
    return _fade(_norm(rush) * (0.75 + 0.25 * np.sin(2 * np.pi * 13 * t)) + 0.25 * gurgle, 0.12, 0.25)


def bed(seconds, lo, hi, lfo=0.2, depth=0.5, fade=0.5):
    """A looping ambience: band-limited noise that swells and sinks."""
    t = _t(seconds)
    x = _norm(_filter(_noise(seconds), "bandpass", (lo, hi)))
    return _fade(x * (1 - depth + depth * np.sin(2 * np.pi * lfo * t + 1.0) ** 2), fade, fade)


def rumble(seconds, cutoff=90, fade=0.8):
    x = _norm(_filter(_noise(seconds), "lowpass", cutoff, 4))
    t = _t(seconds)
    return _fade(x * (0.75 + 0.25 * np.sin(2 * np.pi * 0.31 * t)), fade, fade)


# ------------------------------------------------------------ music
def score(m):
    # scene 1: mysterious suspense, D minor over a slow deep pulse
    m.add(0.0, strings([38, 45, 50], 10.6, 2.5, 1.2, 1100), 0.55)
    m.add(3.8, strings([62, 63], 6.6, 2.5, 1.0, 2600, 0.35, 6), 0.17)
    for at in np.arange(0.4, 9.6, 1.6):
        m.add(at, bass(26, 1.5, 1.8), 0.34)
    for i, note in enumerate((74, 77, 76, 69, 74, 81, 80)):
        m.add(0.9 + i * 1.3, bell(note), 0.085, pan=(-1) ** i * 0.5)
    # scene 2: dark ambient, a cluster that keeps tightening
    m.add(10.0, strings([37, 44, 49], 12.4, 1.2, 1.0, 900), 0.55)
    m.add(12.0, strings([56, 57], 10.2, 4.0, 1.0, 2000, 0.4, 5), 0.2, pan=-0.4)
    m.add(15.6, strings([68, 69, 75], 6.6, 2.5, 0.8, 3200, 0.5, 11), 0.17, pan=0.4)
    for i, at in enumerate(np.arange(10.4, 21.6, 1.2)):
        m.add(at, bass(25 if i % 4 < 2 else 24, 1.3, 2.0), 0.3 + 0.012 * i)
    for i, note in enumerate((73, 72, 68, 67, 73, 79)):
        m.add(11.0 + i * 1.8, bell(note, 2.6, 1.8), 0.075, pan=(-1) ** i * 0.6)
    m.add(19.6, riser(2.4, 120, 620), 0.2)
    # scene 3: deep bass and percussion that keeps speeding up
    m.add(22.0, strings([38, 45, 53], 7.3, 0.8, 0.8, 1300), 0.42)
    m.add(29.0, strings([39, 46, 55], 6.4, 0.6, 0.6, 1700), 0.46)
    at, gap, i = 22.2, 0.66, 0
    while at < 34.8:
        m.add(at, taiko(62 if i % 4 == 0 else 88), 0.5 if i % 4 == 0 else 0.27, pan=0.25 * (-1) ** i)
        m.add(at, bass((26, 26, 29, 27)[(i // 4) % 4], gap, 3.0), 0.26)
        if at > 27:
            m.add(at + gap / 2, tick(), 0.09, pan=0.5 * (-1) ** i)
        at += gap
        gap = max(0.29, gap * 0.972)
        i += 1
    m.add(33.2, riser(1.8, 200, 800), 0.18)
    # scene 4: orchestral horror, rising strings over heavy pulses
    m.add(35.0, strings([36, 43, 48], 15.4, 0.4, 0.8, 1000), 0.5)
    for k, start in enumerate((35.0, 39.0, 42.2, 45.4, 48.0)):
        top = (60, 61, 63, 64, 66)[k]
        length = (4.2, 3.4, 3.4, 2.8, 2.2)[k]
        m.add(start, strings([top, top + 1, top + 6], length, length * 0.6, 0.3, 3400, 0.55, 12 + k), 0.19, pan=0.35 * (-1) ** k)
        m.add(start, strings([24, 31], 1.6, 0.04, 1.0, 700), 0.55)
    for i, at in enumerate(np.arange(35.5, 49.6, 0.8)):
        m.add(at, bass(24 if i % 2 else 25, 0.8, 3.2), 0.34)
        m.add(at, taiko(55), 0.2)
    for at in (37.4, 41.0, 44.2, 47.0):
        m.add(at, _fade(_osc(np.linspace(900, 620, int(1.4 * SR))) * np.sin(2 * np.pi * 37 * _t(1.4)), 0.3, 0.5), 0.07)
    # scene 5: a driving emergency ostinato, turning serious but hopeful
    pattern = (50, 57, 62, 57, 53, 57, 62, 65)
    for i, at in enumerate(np.arange(50.0, HOPEFUL, 0.2)):
        m.add(at, _fade(strings([pattern[i % 8]], 0.19, 0.01, 0.08, 2600), 0.01, 0.05), 0.4, pan=0.3 * (-1) ** i)
        if i % 4 == 0:
            m.add(at, taiko(66), 0.33)
        if i % 8 == 0:
            m.add(at, bass(26 if (i // 8) % 2 == 0 else 22, 1.6, 1.4), 0.34)
        if at >= S5_ER and i % 2:
            m.add(at, tick(), 0.07, pan=0.4)
    m.add(50.0, strings([50, 57, 65], 4.6, 0.3, 0.6, 1800), 0.26)
    m.add(S5_ER, strings([46, 53, 62], 5.9, 0.5, 0.9, 2000), 0.26)
    for start, chord, low in ((60.0, [50, 57, 62, 66], 26), (62.0, [47, 54, 59, 62], 23), (63.6, [43, 50, 59, 62], 31)):
        m.add(start - 0.2, strings(chord, 2.4, 0.7, 0.8, 2400), 0.44)
        m.add(start, bass(low, 2.0, 0.8), 0.3)
    for i, note in enumerate((74, 78, 81, 78, 83, 81)):
        m.add(60.2 + i * 0.75, bell(note, 2.2, 1.6), 0.1, pan=0.3 * (-1) ** i)
    # ending: a last dark swell, one final impact, then nothing
    m.add(65.0, strings([38, 45, 50, 53], 7.6, 1.0, 0.4, 1400), 0.5)
    m.add(68.0, strings([62, 65, 69], 4.5, 2.5, 0.3, 2400, 0.3, 7), 0.2)
    for i, note in enumerate((74, 72, 69, 65, 62)):
        m.add(65.6 + i * 1.25, bell(note, 2.4, 1.5), 0.09, pan=0.4 * (-1) ** i)
    m.add(FINAL_TEXT, taiko(48, 1.2), 0.55)
    m.add(70.8, riser(FINAL_HIT - 70.8, 90, 520), 0.22)
    m.add(FINAL_HIT, boom(1.5), 0.95)
    m.add(FINAL_HIT, strings([26, 38, 39], 1.4, 0.01, 1.0, 900), 0.7)


# ------------------------------------------------------------ effects
def heartbeats(m):
    for at in beats():
        rate = bpm(at)
        gain = np.interp(at, [0, 3.8, 6.7, 10, 22, 35, 50, 54.4, 65, 70, FINAL_HIT],
                         [0.16, 0.3, 0.5, 0.55, 0.85, 0.7, 0.55, 0.3, 0.55, 0.75, 0.75])
        lub, dub = thump(56, 0.3), thump(72, 0.22)
        if S2_BRAIN - 1.6 <= at < 22.0:     # distorted while the brain is struggling
            lub, dub = np.tanh(lub * 3.5) * 0.7, np.tanh(dub * 3.5) * 0.7
        m.add(at, lub, gain)
        m.add(at + min(0.2, 24.0 / rate), dub, gain * 0.62)


def effects(m):
    heartbeats(m)
    for at in CUTS:
        m.add(max(0.0, at - 0.3), whoosh(0.55), 0.17, pan=RNG.uniform(-0.4, 0.4))
    for at in BIG_CUTS:
        m.add(at, boom(2.0), 0.45)

    # scene 1: wind, insects, heavy breathing, footsteps, crackling
    m.add(0.0, bed(7.2, 120, 900, 0.31, 0.55), 0.3, pan=-0.3)
    m.add(0.0, bed(7.2, 500, 2400, 0.23, 0.7), 0.12, pan=0.4)
    t = _t(6.6)
    for f, rate, pan in ((4300, 31, -0.7), (5200, 43, 0.65)):
        chirr = np.sin(2 * np.pi * f * t) * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * rate * t)))
        m.add(0.1, _fade(chirr * (np.sin(2 * np.pi * 0.37 * t + pan) > -0.2), 0.4, 0.6), 0.028, pan)
    for i, at in enumerate(FOOTSTEPS):
        m.add(at, step(), 0.4, pan=-0.15 + 0.3 * (i % 2))
    at = 0.5
    while at < 9.4:
        m.add(at, breath(0.42, True), 0.14 if at < 3.8 else 0.22)
        m.add(at + 0.48, breath(0.5, False), 0.17 if at < 3.8 else 0.27)
        at += 1.15 if at < 3.8 else 0.95
    for k in range(9):     # beads of sweat
        m.add(3.9 + k * 0.13 + RNG.random() * 0.06, bubble(), 0.09, pan=RNG.uniform(-0.6, 0.6))
    m.add(S1_BODY - 0.2, riser(S1_XRAY - S1_BODY + 0.3, 200, 1200), 0.14)
    for at, _ in TEMP_STEPS:
        m.add(at - 0.25, zap(0.45), 0.3, pan=RNG.uniform(-0.5, 0.5))
        m.add(at, beep(880 + (at - 8) * 260, 0.14), 0.2)
    for k in range(26):
        m.add(S1_XRAY + RNG.random() * 2.5, zap(0.09), 0.1, pan=RNG.uniform(-0.8, 0.8))

    # scene 2: ringing, deep pulses, eerie vibration, misfiring nerves
    t = _t(12.0)
    ring = np.sin(2 * np.pi * 6100 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.4 * t))
    m.add(10.0, _fade(ring * np.linspace(0.3, 1.0, len(t)), 2.0, 0.4), 0.022)
    wobble = _osc(180 + 26 * np.sin(2 * np.pi * 4.3 * t)) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.7 * t))
    m.add(10.0, _fade(wobble, 1.5, 0.5), 0.07, pan=0.3)
    m.add(10.0, rumble(12.0, 75), 0.3)
    for at in np.arange(S2_BRAIN, 21.6, 0.9):
        m.add(at, thump(36, 0.8), 0.32)
    for at in NEURON_FIRES:
        m.add(at, zap(), 0.34, pan=RNG.uniform(-0.8, 0.8))
        m.add(at, beep(1500 + RNG.random() * 900, 0.05), 0.07)
    for k in range(40):
        m.add(S2_NEURONS + RNG.random() * 3.0, zap(0.06), 0.09, pan=RNG.uniform(-0.9, 0.9))
    m.add(S2_STUMBLE, bed(S2_SEIZE - S2_STUMBLE, 150, 1400, 1.4, 0.8, 0.15), 0.26)
    for at in STUMBLES:
        m.add(at, step(), 0.5)
        m.add(at - 0.15, whoosh(0.4, 120, 900), 0.2, pan=RNG.uniform(-0.7, 0.7))
    m.add(S2_SEIZE - 0.1, thump(48, 0.6), 0.75)     # the fall
    m.add(S2_SEIZE - 0.1, step(), 0.6)
    for at in np.arange(S2_SEIZE, 21.5, 0.085):
        m.add(at, zap(0.08), 0.24, pan=RNG.uniform(-0.9, 0.9))

    # scene 3: blood rushing in time with the heart, vessel whooshes
    for at in [b for b in beats() if 22.0 <= b < 35.0]:
        length = 60.0 / bpm(at)
        surge = _norm(_filter(_noise(length), "bandpass", (180, 1300))) * np.sin(np.pi * _t(length) / length) ** 2
        deep = S3_VESSEL <= at < S3_SKIN
        m.add(at, surge, 0.34 if deep else 0.17, pan=0.2 * np.sin(at))
    m.add(S3_CHAMBERS, rumble(4.2, 140, 0.4), 0.14)
    for at in np.arange(S3_VESSEL, S3_SKIN - 0.3, 0.55):
        m.add(at, whoosh(0.6, 200, 2200), 0.2, pan=RNG.uniform(-0.8, 0.8))
    for k in range(34):     # sweat on the skin
        m.add(S3_SKIN + 0.2 + RNG.random() * 2.6, bubble(), 0.1, pan=RNG.uniform(-0.7, 0.7))
    m.add(S3_SKIN, bed(3.0, 2500, 7000, 0.9, 0.5, 0.3), 0.07)

    # scene 4: organic rumble, bubbling, tearing, impacts
    m.add(35.0, rumble(15.0, 110), 0.34)
    for k in range(210):
        at = 35.1 + RNG.random() * 14.7
        m.add(at, bubble(), 0.07 + 0.07 * (S4_CELLS <= at < S4_KIDNEY), pan=RNG.uniform(-0.8, 0.8))
    for at in (35.6, 36.35, 37.1, 37.85):     # each organ as it is named
        m.add(at, squelch(), 0.24)
        m.add(at, thump(46, 0.6), 0.4)
    for at in CELL_BURSTS:
        m.add(at, squelch(0.7), 0.45)
        m.add(at, zap(0.2), 0.2)
        m.add(at, thump(40, 0.8), 0.6)
    m.add(S4_KIDNEY, bed(S4_CASCADE - 2.6 - S4_KIDNEY, 250, 1600, 1.1, 0.6, 0.25), 0.17)
    for at in MUSCLE_TEARS:
        tear = _norm(_filter(_noise(0.4), "bandpass", (500, 4500))) * (RNG.random(int(0.4 * SR)) > 0.7)
        m.add(at, _fade(tear * np.exp(-_t(0.4) * 7), 0.002, 0.05), 0.42)
        m.add(at, thump(44, 0.6), 0.55)
    for i in range(7):
        m.add(S4_CASCADE + i * 0.17, thump(50 - i * 2, 0.5), 0.45, pan=0.5 * (-1) ** i)
        m.add(S4_CASCADE + i * 0.17, zap(0.12), 0.14)

    # scene 5: monitor, water, ice, equipment, cart and fan
    for i, (_, at) in enumerate(HIGHLIGHTS):
        m.add(at, thump(52, 0.5), 0.5)
        m.add(at, beep(620 + i * 90, 0.12), 0.15, pan=0.5 * (-1) ** i)
    for at in [b for b in beats() if S5_ER <= b < 65.0]:
        m.add(at, beep(), 0.2, pan=-0.45)
    m.add(S5_ER, bed(65.0 - S5_ER, 700, 2600, 8.5, 0.35, 0.3), 0.05, pan=0.7)     # fan
    wheels = _norm(_filter(_noise(1.4), "bandpass", (180, 900))) * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 15 * _t(1.4))))
    m.add(S5_ER, _fade(wheels, 0.05, 0.4), 0.2, pan=0.6)
    m.add(S5_ER, bed(65.0 - S5_ER, 300, 3000, 0.9, 0.7, 0.3), 0.075)     # water lapping
    for at in POURS:
        m.add(at + 0.08, water_pour(POUR_SECONDS - 0.1), 0.36, pan=0.1)
        for k in range(14):
            m.add(at + 0.2 + RNG.random() * (POUR_SECONDS - 0.2), bubble(), 0.11, pan=RNG.uniform(-0.3, 0.3))
    for at in (54.9, 55.7, 56.9, 58.1, 58.9, 60.6, 61.3, 63.4, 64.3):
        for k in range(3):     # ice against the tub and instruments on steel
            m.add(at + k * 0.07 + RNG.random() * 0.03, clink(), 0.09, pan=RNG.uniform(-0.6, 0.6))

    # ending: low rumble, the final impact; silence follows
    m.add(65.0, rumble(SILENCE - 65.0, 80, 0.9), 0.36)
    m.add(65.0, bed(SILENCE - 65.0, 200, 1200, 0.19, 0.7, 1.0), 0.05)
    m.add(FINAL_HIT, boom(1.5), 0.9)


# ------------------------------------------------------------ mixdown
def _room(x, wet=0.16):
    """A cheap stereo room: a few decaying echoes."""
    out = x.copy()
    for ms, g, swap in ((29, 0.8, False), (47, 0.6, True), (83, 0.45, False), (131, 0.3, True)):
        d = int(ms * SR / 1000)
        src = x[:, ::-1] if swap else x
        out[d:] += src[:-d] * g * wet
    return out


def _silence_tail(x):
    """Fade out over the last moments of the hit, then true silence."""
    start, end = int((SILENCE - 0.5) * SR), int(SILENCE * SR)
    x[start:end] *= np.linspace(1, 0, end - start)[:, None]
    x[end:] = 0.0
    return x


def stems():
    """(music, effects) as float stereo arrays at their mixed levels."""
    music, fx = Mix(), Mix()
    score(music)
    effects(fx)
    a = _silence_tail(_room(music.buf, 0.22)) * 0.56     # music sits under the effects
    b = _silence_tail(_room(fx.buf, 0.12)) * 0.82
    return a, b


def write(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def _tame(x):
    """Trim the deepest bass, which phone speakers cannot play and which eats headroom."""
    x = x - 0.5 * _filter(x.T, "lowpass", 130).T
    return _filter(x.T, "highpass", 34).T


def master(x):
    """Gentle soft clipping brings quiet passages up without harsh peaks."""
    x = _tame(x)
    x = x * (0.82 / (np.percentile(np.abs(x), 99.8) + 1e-9))
    out = np.tanh(x) * 0.95
    out[int(SILENCE * SR):] = 0.0
    return out


def check(music, fx):
    """Print each stem's level per scene above 200 Hz (what a phone plays) and fail if one is missing."""
    stems_200 = [_filter(s.T, "highpass", 200, 4).T for s in (music, fx)]
    print("scene (dBFS above 200 Hz)   music    fx")
    for name, start, end in SCENES:
        i, j = int(start * SR), int(min(end, SILENCE) * SR)
        level = [20 * np.log10(np.sqrt(np.mean(s[i:j] ** 2)) + 1e-9) for s in stems_200]
        print(f"{name:26s} {level[0]:7.1f} {level[1]:6.1f}")
        if min(level) < -45:
            raise ValueError(f"{name} is missing music or effects")


def build(path):
    music, fx = stems()
    write(path, master(music + fx))
    check(music, fx)


if __name__ == "__main__":
    import pathlib
    out = pathlib.Path(__file__).resolve().parent / "out"
    out.mkdir(exist_ok=True)
    build(out / "audio.wav")
