"""22-35 s: the heart, its chambers, the rush of blood and the widening vessels."""
import math

from PIL import ImageDraw

import timeline
from engine import anatomy, heart, stage
from engine.core import Cam, H, W, glow, lerp, rgb, smooth, vignette
from engine.font import label, text
from engine.medical import ecg


def _pulse(t):
    phase, length = timeline.beat_phase(t)
    return phase, length, math.exp(-phase / length * 6)


def _chest(t):
    phase, length, beat = _pulse(t)
    img = stage.backdrop(t, halo="#5a0e14", mote="#a03838", rise=22)
    k = smooth(22.0, 24.8, t)
    zoom = lerp(1.6, 3.5, k)
    cam = Cam(lerp(180, 191, k), lerp(250, 254, k), zoom, W / 2, H * 0.47)
    anatomy.silhouette(img, cam, 1.0, fill="#3a1c4e", rim="#ff9a6a")
    anatomy.organs(img, cam, 1.0, breath=math.sin(t * 9), beat=beat * 1.6)
    anatomy.skeleton(img, cam, lerp(0.85, 0.22, smooth(22.6, 24.2, t)))
    hx, hy = cam.p(193, 254)
    glow(img, hx, hy, cam.s(64), "#ff2a18", 0.3 + 0.6 * beat)
    rings = ImageDraw.Draw(img)
    for age in (phase, phase + length):
        rad = cam.s(26) + age * 260
        if age < 0.8:
            rings.ellipse([hx - rad, hy - rad, hx + rad, hy + rad], outline=rgb("#ff8a68", int(220 * (1 - age / 0.8))), width=3)
    stage.embers(img, t, 40, seed=600)
    return img


def _chambers(t):
    phase, length, beat = _pulse(t)
    img = stage.backdrop(t, halo="#561018", mote="#8c3038", rise=12)
    glow(img, 280, 500, 360, "#ff2a14", 0.35 + 0.45 * beat)
    heart.section(img, t, phase, length)
    age = t - timeline.S3_CHAMBERS
    zoom = 1.0 + 0.05 * age + 0.025 * beat
    cx, cy = 275, 470
    img = stage.camera(img, cx, cy, zoom)
    cam = Cam(cx, cy, zoom, cx, cy)
    for i, (name, part, tag) in enumerate((("RIGHT ATRIUM", (170, 380), (96, 250)),
                                           ("LEFT ATRIUM", (366, 372), (450, 240)),
                                           ("RIGHT VENTRICLE", (196, 556), (116, 744)),
                                           ("LEFT VENTRICLE", (346, 566), (424, 744)))):
        label(img, cam.p(*part), tag, name, age - 0.5 - 0.35 * i, "#ffd0b0", 2)
    return img


def _vessel(t):
    phase, length, beat = _pulse(t)
    img = stage.backdrop(t)
    heart.tunnel(img, t, 1.25 + 0.8 * beat)
    return stage.camera(img, 270, 450, 1.02 + 0.05 * beat)


def _skin(t):
    img = stage.backdrop(t, top="#4a1418", mid="#8a2a1c", bottom="#200a10", halo="#c85018", mote="#ffb060", rise=30)
    glow(img, 440, 130, 240, "#ffb040", 0.9)
    heart.skin(img, t, smooth(32.3, 33.4, t), smooth(32.4, 34.6, t))
    return stage.camera(img, 270, 520 - 20 * (t - timeline.S3_SKIN), 1.0 + 0.04 * (t - timeline.S3_SKIN))


def _monitor(img, t, y, age):
    """Heart rate panel whose spikes line up with the heartbeat on the sound track."""
    k = smooth(0.0, 0.3, age)
    if k <= 0:
        return
    d = ImageDraw.Draw(img)
    x = int(lerp(-500, 20, k))
    d.rectangle([x, y, x + 500, y + 92], fill=(6, 14, 18, 235), outline=rgb("#4dff9a"), width=2)
    phase, length = timeline.beat_phase(t)
    ecg(img, x + 12, y + 58, 330, t, 1.0 / length, t - phase, amp=36)
    text(img, x + 420, y + 12, "HEART RATE", "#8fc8b0", 2, outline=None)
    text(img, x + 420, y + 40, f"{timeline.bpm(t):.0f}", "#4dff9a", 5, outline=None)


def render(t):
    if t < timeline.S3_CHAMBERS:
        img = _chest(t)
        stage.subtitle(img, t, [(22.3, 25.0, ["THE HEART BEATS", "*FASTER AND HARDER*"])])
        stage.cut_flash(img, t, 22.0, "#ff2a10", 0.35)
        _monitor(img, t, 112, t - 23.0)
    elif t < timeline.S3_VESSEL:
        img = _chambers(t)
        stage.subtitle(img, t, [(25.2, 29.0, ["FOUR CHAMBERS PUMP", "UNDER *STRESS*"])], y=800)
        stage.cut_flash(img, t, timeline.S3_CHAMBERS, "#ff8060", 0.25)
    elif t < timeline.S3_SKIN:
        img = _vessel(t)
        stage.subtitle(img, t, [(29.2, 31.0, ["BLOOD RUSHES TOWARD", "THE *SKIN*"]),
                                (31.0, 33.2, ["SKIN VESSELS WIDEN", "TO RELEASE HEAT"])])
        stage.cut_flash(img, t, timeline.S3_VESSEL, "#ffb090", 0.25)
    else:
        img = _skin(t)
        stage.subtitle(img, t, [(31.0, 33.2, ["SKIN VESSELS WIDEN", "TO RELEASE HEAT"]),
                                (33.2, 35.0, ["FLUID LOSS PUTS MORE", "*STRAIN ON THE HEART*"])], y=796)
        stage.cut_flash(img, t, timeline.S3_SKIN, "#ffd0a0", 0.25)
        _monitor(img, t, 112, t - 33.3)
    stage.temperature_chip(img, t)
    stage.rim(img, "#ff1a08", 0.25 + 0.2 * _pulse(t)[2])
    return vignette(img, 0.4)
