"""The whole sound track, synthesised with numpy (no samples, no licences)."""
import wave

import numpy as np
from scipy import signal

from timeline import (AMBULANCE_STOPS, BLEED, BRAIN_HITS, CLOSEUP_START, DISRUPTION, DOORS_CLOSE, DURATION,
                      ER_OPEN, FINAL_HIT, FIRST_BEEP, FRACTURE, GLASS_LANDS, HR_ER, HR_STREET, IMPACT, JOLT, LANDED,
                      MASK_ON, MONITOR_START, NERVE_VIEW, NEURON_VIEW)

SR = 44100
RNG = np.random.default_rng(7)


def _t(seconds):
    return np.arange(int(seconds * SR)) / SR


def _noise(seconds):
    return RNG.uniform(-1, 1, int(seconds * SR))


def _filter(x, kind, freq, order=2):
    return signal.sosfilt(signal.butter(order, freq, kind, fs=SR, output="sos"), x)


def _fade(x, attack=0.01, release=0.05):
    n = len(x)
    a, r = min(n, int(attack * SR)), min(n, int(release * SR))
    env = np.ones(n)
    if a:
        env[:a] = np.linspace(0, 1, a)
    if r:
        env[n - r:] *= np.linspace(1, 0, r)
    return x * env


def _sweep(f0, f1, seconds):
    f = np.linspace(f0, f1, int(seconds * SR))
    return np.sin(2 * np.pi * np.cumsum(f) / SR)


class Mix:
    def __init__(self):
        self.buf = np.zeros((int(DURATION * SR), 2))

    def add(self, at, sig, gain=1.0, pan=0.0):
        """pan: -1 left .. +1 right; may be an array the length of sig."""
        i = int(at * SR)
        if i >= len(self.buf) or i < 0:
            return
        sig = sig[:len(self.buf) - i] * gain
        pan = np.broadcast_to(pan, len(sig)) if np.ndim(pan) == 0 else pan[:len(sig)]
        angle = (pan + 1) * np.pi / 4
        self.buf[i:i + len(sig), 0] += sig * np.cos(angle)
        self.buf[i:i + len(sig), 1] += sig * np.sin(angle)


# ------------------------------------------------------------ instruments
def thump(f=62, seconds=0.45, click=0.3):
    t = _t(seconds)
    body = np.sin(2 * np.pi * np.cumsum(f * (0.55 + 0.9 * np.exp(-t * 22))) / SR) * np.exp(-t * 8)
    snap = _filter(_noise(seconds), "lowpass", 900) * np.exp(-t * 45) * click
    return _fade(body + snap, 0.002, 0.05)


def heartbeat(mix, start, end, bpm, gain):
    at = start
    while at < end - 0.3:
        mix.add(at, thump(55, 0.3, 0.1), gain)
        mix.add(at + 0.2, thump(68, 0.25, 0.1), gain * 0.65)
        at += 60 / bpm


def beep(f=990, seconds=0.09):
    t = _t(seconds)
    return _fade(np.sin(2 * np.pi * f * t) + 0.25 * np.sin(4 * np.pi * f * t), 0.004, 0.02)


def whoosh(seconds=0.6):
    t = _t(seconds)
    x = _filter(_noise(seconds), "bandpass", (300, 3200))
    return x * np.sin(np.pi * t / seconds) ** 2


def boom(seconds=2.2):
    t = _t(seconds)
    low = np.sin(2 * np.pi * np.cumsum(38 + 50 * np.exp(-t * 6)) / SR) * np.exp(-t * 1.6)
    hit = _filter(_noise(seconds), "lowpass", 500) * np.exp(-t * 7)
    return _fade(low + hit, 0.003, 0.2)


def rumble(seconds, cutoff=110):
    x = _filter(_noise(seconds), "lowpass", cutoff, 4)
    t = _t(seconds)
    return _fade(x / (np.abs(x).max() + 1e-9) * (0.75 + 0.25 * np.sin(2 * np.pi * 0.23 * t)), 0.6, 0.6)


def glass(seconds=1.1, count=70):
    out = np.zeros(int(seconds * SR))
    for _ in range(count):
        at = RNG.random() ** 2 * seconds * 0.7
        t = _t(0.02 + RNG.random() * 0.12)
        ping = np.sin(2 * np.pi * (2600 + RNG.random() * 6000) * t) * np.exp(-t * 38) * RNG.random()
        i = int(at * SR)
        out[i:i + len(ping)] += ping[:len(out) - i]
    return out / (np.abs(out).max() + 1e-9)


def note(f, seconds, attack=0.02, decay=2.5, bright=0.35):
    t = _t(seconds)
    x = np.sin(2 * np.pi * f * t) + bright * np.sin(4 * np.pi * f * t) + bright * 0.4 * np.sin(6 * np.pi * f * t)
    return _fade(x * np.exp(-t * decay), attack, 0.1)


def pad(freqs, seconds, attack=0.8):
    t = _t(seconds)
    x = sum(np.sin(2 * np.pi * f * d * t + i) for i, f in enumerate(freqs) for d in (0.997, 1.0, 1.004))
    return _fade(x / (3 * len(freqs)), attack, 0.6)


def zap():
    seconds = 0.05 + RNG.random() * 0.08
    t = _t(seconds)
    x = np.sign(np.sin(2 * np.pi * (700 + RNG.random() * 2200) * t)) * 0.5 + _noise(seconds) * 0.5
    return _fade(_filter(x, "highpass", 1200) * np.exp(-t * 30), 0.002, 0.01)


# ------------------------------------------------------------ scene by scene
def scene1(m):
    city = _filter(_noise(IMPACT + 0.02), "lowpass", 420)
    hum = _filter(_noise(IMPACT + 0.02), "bandpass", (600, 1600)) * 0.18
    m.add(0, _fade(city + hum, 0.3, 0.02), 0.30)
    for at, f in ((0.7, 392), (2.1, 330)):   # distant horns
        m.add(at, _fade(note(f, 0.28, 0.02, 1) + note(f * 1.25, 0.28, 0.02, 1), 0.02, 0.08), 0.045, -0.6)
    # light, carefree tune that stops dead at the impact
    tune = [523, 659, 784, 659, 587, 698, 880, 698, 523, 659, 784, 1047, 988, 784, 659]
    for i, f in enumerate(tune):
        m.add(i * 0.333, note(f, 0.33, 0.01, 7), 0.085, (i % 2) * 0.5 - 0.25)
    for i, f in enumerate((131, 147, 131, 165, 175)):
        m.add(i * 1.0, note(f, min(1.0, IMPACT - i), 0.02, 2.2), 0.13)
    for i in range(10):   # footsteps
        m.add(0.12 + i * 0.322, thump(120, 0.09, 0.9), 0.16, -0.6 + i * 0.12)
    # engine: a rising saw with firing ripple, coming in from the right
    seconds = IMPACT - 0.8
    t = _t(seconds)
    f = 46 + 110 * (t / seconds) ** 2
    phase = np.cumsum(f) / SR
    engine = sum(np.sin(2 * np.pi * phase * k) / k for k in range(1, 9))
    engine *= 1 + 0.35 * np.sin(2 * np.pi * phase * 0.5)
    engine = _filter(engine, "lowpass", 1400) * (0.1 + 0.9 * (t / seconds) ** 2)
    m.add(0.8, _fade(engine, 0.4, 0.03), 0.22, np.linspace(0.7, 0.2, len(engine)))
    # tyre screech
    seconds = IMPACT - CLOSEUP_START + 0.35
    t = _t(seconds)
    wob = 1 + 0.018 * np.sin(2 * np.pi * 23 * t) + 0.04 * (t / seconds)
    tone = sum(np.sin(2 * np.pi * np.cumsum(f0 * wob) / SR) * g for f0, g in ((2150, 1), (2720, 0.6), (3400, 0.3)))
    hiss = _filter(_noise(seconds), "bandpass", (1800, 4200)) * 1.6
    m.add(CLOSEUP_START, _fade(tone * 0.5 + hiss, 0.05, 0.3), 0.15)
    # impact
    m.add(IMPACT, thump(80, 0.8, 1.4), 0.95)
    m.add(IMPACT, boom(1.6), 0.55)
    m.add(IMPACT, _fade(_filter(_noise(0.25), "bandpass", (300, 2500)) * np.exp(-_t(0.25) * 14)), 0.7, 0.2)
    for f in (212, 347, 589):   # sheet metal
        m.add(IMPACT + 0.01, note(f, 0.5, 0.002, 9, 0.8), 0.13, 0.3)
    m.add(IMPACT, glass(0.8, 40), 0.25, 0.3)
    m.add(GLASS_LANDS, glass(1.2, 90), 0.30, 0.4)
    m.add(GLASS_LANDS, thump(95, 0.4, 0.8), 0.45, 0.3)
    m.add(LANDED, thump(58, 0.5, 0.6), 0.6, -0.3)
    seconds = 8.0 - IMPACT - 0.3
    t = _t(seconds)
    m.add(IMPACT + 0.3, _fade(np.sin(2 * np.pi * 3100 * t) * np.exp(-t * 0.5), 0.3, 0.4), 0.022)
    m.add(IMPACT + 0.3, _fade(_filter(_noise(seconds), "lowpass", 250), 0.2, 0.3), 0.10)


def scene2(m):
    m.add(7.75, whoosh(0.8), 0.35)
    m.add(8.0, rumble(10.0), 0.30)
    m.add(8.0, boom(2.0), 0.35)
    heartbeat(m, 8.6, 18.0, 62, 0.42)
    for at, seconds in ((9.5, 1.3), (FRACTURE, 0.7)):   # bone vibration
        t = _t(seconds)
        buzz = np.sin(2 * np.pi * 104 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 31 * t)) * np.exp(-t * 2.5)
        m.add(at, _fade(buzz, 0.01, 0.1), 0.30)
    for k, off in enumerate((0.0, 0.035, 0.09)):   # the crack
        burst = _filter(_noise(0.04), "highpass", 1500) * np.exp(-_t(0.04) * 120)
        m.add(FRACTURE + off, burst, 0.7 - k * 0.2, 0.2)
    m.add(FRACTURE, thump(70, 0.5, 0.5), 0.5)
    for at in (10.9, 14.0, 16.0):
        m.add(at, whoosh(0.7), 0.18)


def scene3(m):
    m.add(18.0, rumble(11.0, 190), 0.17)
    heartbeat(m, 18.2, 29.0, 72, 0.50)
    for i in range(26):   # soft fluid sounds
        at = 18.2 + i * 0.41 + RNG.random() * 0.2
        f = 190 + RNG.random() * 260
        m.add(at, _fade(_sweep(f, f * 1.7, 0.09), 0.01, 0.05), 0.045, RNG.random() * 1.2 - 0.6)
    for i in range(10):
        m.add(18.6 + i * 1.04, note(55, 0.7, 0.08, 3, 0.1), 0.17)
    for i in range(9):
        m.add(19.0 + i * 1.11, beep(880), 0.050, 0.45)
    m.add(JOLT - 0.15, whoosh(0.4), 0.4)
    m.add(JOLT, thump(66, 0.8, 0.9), 0.85)
    for i in range(3):
        m.add(BLEED + i * 0.42, _fade(beep(622, 0.16)), 0.13)
        m.add(BLEED + i * 0.42 + 0.18, _fade(beep(466, 0.16)), 0.13)


def scene4(m):
    m.add(29.0, whoosh(1.0), 0.35)
    m.add(29.0, rumble(11.0, 90), 0.34)
    heartbeat(m, 29.6, 40.0, 50, 0.36)
    for i, at in enumerate(BRAIN_HITS):
        m.add(at, thump(52 if i < 2 else 46, 0.6, 0.25), 0.8 - i * 0.12, -0.35 if i % 2 == 0 else 0.35)
    seconds = NEURON_VIEW - BRAIN_HITS[0] + 0.5   # muffled ringing
    t = _t(seconds)
    ring = np.sin(2 * np.pi * 3320 * t) + 0.7 * np.sin(2 * np.pi * 3347 * t)
    m.add(BRAIN_HITS[0], _fade(ring * np.exp(-t * 0.45), 0.05, 0.8), 0.035)
    at = NEURON_VIEW
    while at < NERVE_VIEW:
        broken = at >= DISRUPTION
        m.add(at, zap(), 0.17, RNG.random() * 1.6 - 0.8)
        if broken and RNG.random() < 0.5:
            for k in range(3):
                m.add(at + 0.03 * k, zap(), 0.10)
        at += 0.07 + RNG.random() * (0.28 if broken else 0.14)
    m.add(DISRUPTION, _fade(_sweep(520, 90, 0.7)), 0.14)
    seconds = 40.0 - NERVE_VIEW
    t = _t(seconds)
    hum = np.sin(2 * np.pi * 120 * t) + 0.4 * np.sin(2 * np.pi * 240 * t)
    m.add(NERVE_VIEW, _fade(hum * (0.6 + 0.4 * np.sin(2 * np.pi * 2.2 * t)), 0.3, 0.3), 0.055)
    for i in range(14):
        m.add(NERVE_VIEW + i * 0.18, zap(), 0.07, np.sin(i))


def _siren(seconds, rate=0.85):
    t = _t(seconds)
    f = 980 + 390 * np.sin(2 * np.pi * rate * t)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return _fade(np.sin(ph) + 0.35 * np.sin(2 * ph) + 0.2 * np.sin(3 * ph), 0.25, 0.4)


def _radio(seconds):
    x = _filter(_noise(seconds), "bandpass", (500, 2400))
    t = _t(seconds)
    syllables = np.clip(np.sin(2 * np.pi * 4.3 * t) + 0.5 * np.sin(2 * np.pi * 6.9 * t + 1), 0, 1)
    voice = np.sin(2 * np.pi * np.cumsum(170 + 40 * np.sin(2 * np.pi * 1.7 * t)) / SR)
    voice = _filter(np.sign(voice), "bandpass", (400, 1900))
    return _fade((x * 0.5 + voice) * syllables, 0.01, 0.03)


def scene5(m):
    s = _siren(AMBULANCE_STOPS - 40.0 + 0.3)
    m.add(40.0, s, 0.17, np.linspace(-0.9, -0.3, len(s)))
    m.add(AMBULANCE_STOPS + 0.2, _siren(2.0, 0.7), 0.045, -0.5)
    m.add(40.0, _fade(_filter(_noise(11.0), "lowpass", 380), 0.3, 0.5), 0.12)
    for i in range(9):   # running feet
        m.add(AMBULANCE_STOPS + 0.1 + i * 0.16, thump(130, 0.09, 1.1), 0.24, -0.6 + i * 0.07)
    for at, seconds in ((43.2, 0.9), (46.1, 0.8), (48.0, 0.6)):
        m.add(at - 0.07, beep(1450, 0.05), 0.07, 0.5)
        m.add(at, _radio(seconds), 0.11, 0.5)
        m.add(at + seconds + 0.02, beep(1150, 0.05), 0.07, 0.5)
    # the monitor starts as the checks begin, then changes to the emergency room rate
    for first, last, rate in ((MONITOR_START, ER_OPEN, HR_STREET), (ER_OPEN, 50.9, HR_ER)):
        for at in np.arange(first, last, 60 / rate):
            m.add(at, beep(1046), 0.085, -0.2)
    hiss = _filter(_noise(2.8), "highpass", 3500)
    m.add(MASK_ON, _fade(hiss * (0.55 + 0.45 * np.sin(2 * np.pi * 0.7 * _t(2.8))), 0.2, 0.4), 0.045)
    m.add(DOORS_CLOSE, thump(105, 0.35, 1.5), 0.6, 0.1)
    m.add(DOORS_CLOSE + 0.07, thump(140, 0.2, 1.5), 0.4, 0.1)
    m.add(DOORS_CLOSE + 0.1, _siren(ER_OPEN - DOORS_CLOSE), 0.10, 0.5)
    m.add(ER_OPEN, whoosh(0.7), 0.35)


def scene6(m):
    heartbeat(m, 51.1, 59.4, 60, 0.55)
    for i in range(8):
        m.add(FIRST_BEEP + i, beep(988), 0.05, 0.35)
    chords = [(51.0, (220.0, 261.6, 329.6)), (52.8, (174.6, 220.0, 261.6)), (54.6, (196.0, 261.6, 329.6)),
              (FINAL_HIT, (261.6, 329.6, 392.0, 523.3))]
    for i, (at, notes) in enumerate(chords):
        end = chords[i + 1][0] + 0.4 if i + 1 < len(chords) else 60.0
        m.add(at, pad(notes, end - at, 0.6 if i < 3 else 0.05), 0.24 if i < 3 else 0.34)
        m.add(at, note(notes[0] / 2, end - at, 0.05, 0.6, 0.2), 0.16)
    melody = [(51.4, 659), (52.0, 587), (52.8, 523), (53.4, 440), (54.6, 523), (55.2, 587), (55.8, 659),
              (FINAL_HIT, 784), (57.3, 659), (58.2, 1047)]
    for at, f in melody:
        m.add(at, note(f, 1.4, 0.01, 2.6), 0.12)
    m.add(FINAL_HIT - 0.55, whoosh(0.6), 0.4)
    m.add(FINAL_HIT, boom(2.8), 0.75)
    m.add(58.2, boom(1.8), 0.3)


# per-scene level trim: the rescue mix is all small sounds and needs lifting
GAIN = {"scene5": 2.1}


def build(path):
    """Mix every scene and write a 16-bit stereo WAV."""
    m = Mix()
    for scene in (scene1, scene2, scene3, scene4, scene5, scene6):
        part = Mix()
        scene(part)
        m.buf += part.buf * GAIN.get(scene.__name__, 1.0)
    x = _filter(m.buf.T, "highpass", 28).T
    x = np.tanh(x * 1.25)
    x *= 0.89 / np.abs(x).max()
    tail = int(0.35 * SR)
    x[-tail:] *= np.linspace(1, 0, tail)[:, None]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype("<i2").tobytes())
