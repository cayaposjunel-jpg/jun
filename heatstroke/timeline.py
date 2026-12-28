"""Every timing that picture and sound share. Times are seconds from the start."""
import bisect
from functools import lru_cache

FPS = 30
DURATION = 75.0
SCENES = [
    ("s1_desert", 0.0, 10.0),
    ("s2_brain", 10.0, 22.0),
    ("s3_heart", 22.0, 35.0),
    ("s4_organs", 35.0, 50.0),
    ("s5_emergency", 50.0, 65.0),
    ("s6_final", 65.0, 75.0),
]

# scene 1: desert, close-ups, zoom into the body
S1_FACE, S1_CHEST, S1_HAND, S1_BODY, S1_XRAY = 3.8, 5.1, 6.0, 6.7, 7.4
TEMP_STEPS = [(8.0, 39.0), (8.7, 40.0), (9.4, 42.0)]
FOOTSTEPS = [0.25 + 0.6 * i for i in range(6)]
# scene 2: skull, brain, neurons, confusion
S2_BRAIN, S2_NEURONS, S2_STUMBLE, S2_SEIZE = 11.6, 15.6, 18.6, 20.4
NEURON_FIRES = [15.8, 16.25, 16.65, 17.0, 17.3, 17.55, 17.75, 17.95, 18.1, 18.3]
STUMBLES = [18.9, 19.55, 20.1]
# scene 3: chest, heart chambers, inside a vessel, skin
S3_CHAMBERS, S3_VESSEL, S3_SKIN = 25.0, 29.0, 32.0
# scene 4: abdomen, cells, kidney, muscle, spreading inflammation
S4_CELLS, S4_KIDNEY, S4_MUSCLE, S4_CASCADE = 39.0, 42.2, 45.4, 48.0
CELL_BURSTS = [40.2, 40.9, 41.4]
MUSCLE_TEARS = [46.3, 46.9, 47.4]
# scene 5: organ roll call, then the emergency room
HIGHLIGHTS = [("BRAIN", 50.3), ("HEART", 50.85), ("LUNGS", 51.4), ("LIVER", 51.95), ("KIDNEYS", 52.5),
              ("MUSCLES", 53.05), ("BLOOD VESSELS", 53.6)]
S5_ER = 54.4
POURS = [55.4, 57.6, 59.8, 62.0]     # a jug of cold water is poured, lasting POUR_SECONDS
POUR_SECONDS = 1.3
HOPEFUL = 60.0
COOLING = [(56.0, 42.0), (64.8, 39.4)]
# scene 6: turning body, closing words
FINAL_TEXT, FINAL_HIT, SILENCE = 69.4, 72.4, 73.9

CUTS = [3.8, 5.1, 6.0, 6.7, 10.0, 11.6, 15.6, 18.6, 20.4, 22.0, 25.0, 29.0, 32.0, 35.0, 39.0, 42.2, 45.4, 48.0,
        50.0, 54.4, 65.0]
BIG_CUTS = [10.0, 22.0, 35.0, 50.0, 54.4, 65.0]

# heart rate over the video; picture, heartbeat sound and monitor all read this
_BPM = [(0, 96), (6, 128), (10, 132), (22, 146), (27, 168), (35, 152), (50, 144), (54.4, 136), (65, 120),
        (65.01, 64), (70, 52), (75, 40)]


def interp(t, pts):
    """Piecewise-linear value of [(time, value), ...] at t."""
    if t <= pts[0][0]:
        return pts[0][1]
    for (t0, a), (t1, b) in zip(pts, pts[1:]):
        if t <= t1:
            return a + (b - a) * (t - t0) / (t1 - t0)
    return pts[-1][1]


def bpm(t):
    return interp(t, _BPM)


@lru_cache(maxsize=1)
def beats():
    """The time of every heartbeat."""
    out, t = [], 0.15
    while t < FINAL_HIT:
        out.append(t)
        t += 60.0 / bpm(t)
    return tuple(out)


def beat_phase(t):
    """(seconds since the last beat, length of that beat)."""
    b = beats()
    i = bisect.bisect_right(b, t) - 1
    if i < 0:
        return 1.0, 1.0
    return t - b[i], 60.0 / bpm(b[i])


def temperature(t):
    """Body temperature shown on screen, in degrees Celsius."""
    if t < S1_XRAY:
        return interp(t, [(0, 37.0), (3.8, 37.0), (S1_XRAY, 37.0)])
    if t < COOLING[0][0]:
        value = 37.0
        for at, target in TEMP_STEPS:
            k = min(1.0, max(0.0, (t - at + 0.25) / 0.25))
            value += (target - value) * k
        return value
    return interp(t, COOLING)
