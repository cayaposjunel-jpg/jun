"""35-50 s: the abdominal organs, their cells, a kidney filter, muscle, and the cascade."""
import math

from PIL import ImageDraw

import timeline
from engine import anatomy, micro, stage
from engine.core import Cam, H, W, clamp, glow, keys, noise, rgb, shake, smooth, vignette
from engine.font import label

LIVER, STOMACH, GUT, KIDNEY = (158, 308), (204, 314), (180, 376), (214, 334)


def _abdomen(t):
    age = t - 35.0
    x, y, zoom = keys(t, [(35.0, (180, 296, 2.6)), (35.6, (168, 310, 3.7)), (36.4, (196, 314, 3.9)),
                          (37.4, (180, 368, 3.6)), (38.4, (196, 340, 4.1)), (39.0, (200, 338, 4.6))])
    cam = Cam(x, y, zoom, W / 2, H * 0.46)
    phase, length = timeline.beat_phase(t)
    beat = math.exp(-phase / length * 6)
    img = stage.backdrop(t, halo="#54101a", mote="#a04030", rise=20)
    anatomy.silhouette(img, cam, 1.0, fill="#3a1c4e", rim="#ff9a6a")
    anatomy.skeleton(img, cam, 0.2)
    lit = [name for name, at in (("liver", 35.5), ("spleen", 36.4)) if t >= at]
    anatomy.organs(img, cam, 1.0, breath=math.sin(t * 8), beat=beat, lit=lit)
    # food and fluid creeping through the gut
    coil = anatomy.spline([(156, 357), (174, 353), (184, 362), (170, 368), (153, 373), (164, 382), (186, 376), (204, 362),
                           (208, 372), (192, 385), (208, 390), (194, 395), (172, 388), (156, 392), (168, 398), (184, 397)],
                          6, closed=False)
    stage.flow(img, cam.pts(coil), t, "#ffd8a0", count=12, speed=0.1, size=5, light=0.35)
    for side in (-1, 1):
        artery = [(180, 300), (180, 326), (180 + side * 14, 332), (180 + side * 27, 336)]
        stage.flow(img, cam.pts(artery), t, "#ff5a48", count=4, speed=0.7 - 0.45 * smooth(36, 39, t), size=4, light=0.5)
    front = smooth(37.6, 37.9, t)
    anatomy.kidneys(img, cam, front)
    for side in (-1, 1):
        if front:
            px, py = cam.p(180 + side * 29, 335)
            glow(img, px, py, cam.s(26), "#ff6a30", 0.5 * front)
    for i, (name, part, tag) in enumerate((("LIVER", LIVER, (92, 190)), ("STOMACH", STOMACH, (440, 200)),
                                           ("INTESTINES", GUT, (110, 720)), ("KIDNEYS", KIDNEY, (440, 720)))):
        at = 35.5 + i * 0.75
        if at <= t < at + 1.5:
            px, py = cam.p(*part)
            glow(img, px, py, cam.s(34), "#ff5a20", 0.5 + 0.3 * math.sin(t * 9))
            label(img, (clamp(px, 20, W - 20), clamp(py, 120, H - 220)), tag, name, t - at, "#ffc090", 3)
    stage.embers(img, t, 50 + int(10 * age), seed=800)
    return img


def _cells(t):
    damage = smooth(timeline.S4_CELLS + 0.2, timeline.S4_KIDNEY - 0.3, t)
    img = stage.backdrop(t, top="#1a0818", mid="#38102c", bottom="#10040c", halo="#6a1a30", mote="#a05070", rise=8)
    glow(img, 270, 470, 440, "#ff5a10", 0.55 * damage)
    micro.cells(img, t, damage, timeline.CELL_BURSTS)
    age = t - timeline.S4_CELLS
    img = stage.haze(img, t, 0, H, 3 + 3 * damage, 120, 8)
    img = stage.camera(img, 230 + 30 * age, 420 + 14 * age, 1.22 - 0.06 * age, angle=1.8 * math.sin(age))
    kick = max([1 - (t - at) / 0.3 for at in timeline.CELL_BURSTS if 0 <= t - at < 0.3] or [0])
    return shake(img, t, 12 * kick)


def _kidney(t):
    age = t - timeline.S4_KIDNEY
    strain = smooth(timeline.S4_KIDNEY + 0.9, timeline.S4_MUSCLE - 0.3, t)
    img = stage.backdrop(t, top="#140a06", mid="#2e160c", bottom="#0c0604", halo="#5a2c0c", mote="#b08030", rise=6)
    micro.glomerulus(img, t, age * (1.0 - 0.3 * strain) - 0.05 * age * age * strain, strain)
    return stage.camera(img, 262 + 14 * math.sin(age), 420 + 26 * age, 1.0 + 0.09 * age)


def _muscle(t):
    age = t - timeline.S4_MUSCLE
    img = stage.backdrop(t, halo="#54101a", mote="#a04040", rise=14)
    micro.muscle(img, t, 0.5 + 0.5 * math.sin(t * 2 * math.pi * 1.3), timeline.MUSCLE_TEARS)
    img = stage.camera(img, 270 + 30 * math.sin(age), 440, 1.08 + 0.05 * age, angle=-3 + 2 * age)
    kick = max([1 - (t - at) / 0.3 for at in timeline.MUSCLE_TEARS if 0 <= t - at < 0.3] or [0])
    return shake(img, t, 12 * kick)


def _cascade(t):
    age = t - timeline.S4_CASCADE
    cam = Cam(180, 290 + 16 * age, 1.75 - 0.12 * age, W / 2, H * 0.47)
    img = stage.backdrop(t, halo="#701010", mote="#c04830", rise=36)
    anatomy.silhouette(img, cam, 1.0, fill="#3a1c4e", rim="#ff6a4a")
    anatomy.skeleton(img, cam, 0.2)
    anatomy.organs(img, cam, 1.0, breath=math.sin(t * 8), beat=0.5)
    sources = [(158, 308), (214, 334), (146, 334), (180, 376), (194, 254), (150, 232), (180, 76)]
    d = ImageDraw.Draw(img)
    for i, (x, y) in enumerate(sources):
        k = clamp((age - i * 0.17) / 0.3)
        if k <= 0:
            continue
        px, py = cam.p(x, y)
        glow(img, px, py, cam.s(48) * k, "#ff2a08", 0.75 + 0.25 * math.sin(t * 10 + i))
        for n in range(14):     # inflammatory signals spreading out
            life = (age * 0.9 + noise(i * 20 + n)) % 1.0
            a = noise(i * 31 + n * 3) * 2 * math.pi
            qx, qy = px + math.cos(a) * life * cam.s(70), py + math.sin(a) * life * cam.s(70)
            d.ellipse([qx - 3, qy - 3, qx + 3, qy + 3], fill=rgb("#ffd040", int(255 * (1 - life) * k)))
    stage.embers(img, t, 120, speed=100, seed=900)
    return img


def render(t):
    if t < timeline.S4_CELLS:
        img = _abdomen(t)
        stage.cut_flash(img, t, 35.0, "#ff3a10", 0.35)
        stage.subtitle(img, t, [(35.2, 39.0, ["*HEAT* AND POOR BLOOD", "FLOW STRESS THE ORGANS"])], y=800)
    elif t < timeline.S4_KIDNEY:
        img = _cells(t)
        stage.cut_flash(img, t, timeline.S4_CELLS, "#ffffff", 0.2)
        stage.subtitle(img, t, [(39.2, 42.2, ["EXTREME HEAT", "*DAMAGES CELLS*"])])
    elif t < timeline.S4_MUSCLE:
        img = _kidney(t)
        stage.cut_flash(img, t, timeline.S4_KIDNEY, "#ffd080", 0.25)
        stage.subtitle(img, t, [(42.4, 45.4, ["KIDNEY FILTERS", "CAN BE *INJURED*"])])
    elif t < timeline.S4_CASCADE:
        img = _muscle(t)
        stage.cut_flash(img, t, timeline.S4_MUSCLE, "#ff9070", 0.25)
        stage.subtitle(img, t, [(45.6, 48.0, ["MUSCLE FIBERS", "CAN *BREAK DOWN*"])])
    else:
        img = _cascade(t)
        stage.cut_flash(img, t, timeline.S4_CASCADE, "#ffffff", 0.2)
        stage.subtitle(img, t, [(47.7, 50.0, ["WIDESPREAD *INFLAMMATION*", "CAN LEAD TO", "*MULTIPLE ORGAN FAILURE*"])], y=780)
    stage.temperature_chip(img, t)
    stage.rim(img, "#ff1a08", 0.3)
    return vignette(img, 0.4)
