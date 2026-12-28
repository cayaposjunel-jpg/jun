"""0-10 s: the walk under the sun, three close-ups, then into the body."""
import math

from PIL import ImageDraw

import timeline
from engine import anatomy, desert, people, stage
from engine.core import Cam, H, W, Shape, clamp, flat, glow, lerp, noise, rgb, smooth, vignette
from engine.font import label, text

ORGANS = [("BRAIN", (180, 74), (292, 92)), ("LUNGS", (146, 232), (64, 232)), ("HEART", (194, 254), (298, 200)),
          ("LIVER", (150, 310), (66, 344)), ("STOMACH", (206, 312), (300, 306)), ("KIDNEYS", (212, 342), (296, 396))]


def _walk(t):
    img = desert.landscape(t, scroll=t * 70)
    people.walker(img, t, 262 + 8 * math.sin(t * 0.8), 800, stagger=smooth(2.6, 3.8, t))
    desert.dust(img, t)
    img = stage.haze(img, t, desert.HORIZON - 90, desert.HORIZON + 80, 5.5)
    img = stage.camera(img, 280, 600, 1.0 + 0.14 * smooth(0, 3.8, t))
    stage.title(img, ["WHAT HAPPENS IF", "YOUR BODY REACHES"], 62, 4)
    stage.title(img, ["*42°C?*"], 150, 10)
    return img


def _closeup(t):
    if t < timeline.S1_CHEST:
        img = stage.camera(people.face(t), 270, 450, 1.0 + 0.13 * (t - timeline.S1_FACE))
        lines, start = ["SWEAT POURS"], timeline.S1_FACE
    elif t < timeline.S1_HAND:
        img = stage.camera(people.chest(t), 300, 500, 1.0 + 0.12 * (t - timeline.S1_CHEST))
        lines, start = ["THE HEART RACES"], timeline.S1_CHEST
    else:
        img = stage.camera(people.hand(t), 270, 440, 1.0 + 0.14 * (t - timeline.S1_HAND))
        lines, start = ["STRENGTH FADES"], timeline.S1_HAND
    img = stage.haze(img, t, 0, H, 2.2, 90, 7)
    stage.subtitle(img, t, [(start, start + 2.0, lines)])
    return stage.cut_flash(img, t, start, "#ffd9a0", 0.22)


def _body_cam(t):
    k = smooth(timeline.S1_BODY, timeline.S1_XRAY + 0.5, t)
    zoom = lerp(1.0, 1.82, k) + 0.1 * smooth(timeline.S1_XRAY + 0.5, 10, t)
    return Cam(180, lerp(390, 258, k), zoom, W / 2, H * 0.55)


def _inside(t):
    cam = _body_cam(t)
    x = smooth(timeline.S1_XRAY - 0.15, timeline.S1_XRAY + 0.35, t)
    value = timeline.temperature(t)
    hot = clamp((value - 37) / 5)
    img = stage.backdrop(t, halo="#5a1410", mote="#b0482c", rise=30)
    if x < 1:
        sky = desert.landscape(t, scroll=timeline.S1_BODY * 70)
        sky = stage.camera(sky, 270, 500, 1.0 + 0.5 * smooth(timeline.S1_BODY, timeline.S1_XRAY, t))
        sky.putalpha(int(255 * (1 - x)))
        img.alpha_composite(sky)
        people.figure(img, cam, t, 1 - x)
    if x > 0:
        phase, length = timeline.beat_phase(t)
        beat = math.exp(-phase / length * 6)
        anatomy.silhouette(img, cam, x, fill="#3a1c4e", rim="#ff9a6a")
        anatomy.skeleton(img, cam, 0.24 * x)
        lit = [n for n, at in (("lungs", 8.4), ("heart", 8.0), ("liver", 9.0), ("spleen", 9.3)) if t >= at]
        anatomy.organs(img, cam, x, breath=math.sin(t * 8), beat=beat, lit=lit)
        anatomy.nerves(img, cam, t * (1 + hot), 0.34 * x)
        glow(img, *cam.p(180, 76), cam.s(62), "#ff4a20", 0.75 * hot * x)
        glow(img, *cam.p(180, 260), cam.s(190), "#ff2a10", 0.38 * hot * x * (0.85 + 0.15 * beat))
    stage.embers(img, t, int(30 + 90 * hot), speed=90)
    # electrical crackle while the readings climb
    d = ImageDraw.Draw(img)
    for i, (at, _) in enumerate(timeline.TEMP_STEPS):
        if at - 0.25 <= t < at + 0.2:
            for b in range(5):
                k = int(t * 30) * 7 + b * 13 + i
                px, py = cam.p(120 + noise(k) * 120, 90 + noise(k + 1) * 300)
                pts = [(px, py)]
                for s in range(5):
                    pts.append((pts[-1][0] + (noise(k + s * 3) - 0.5) * 60, pts[-1][1] + (noise(k + s * 3 + 2) - 0.5) * 60))
                d.line(pts, fill=rgb("#ffe27a"), width=2)
                glow(img, px, py, 26, "#ffb020", 0.8)
    for i, (name, part, tag) in enumerate(ORGANS):
        age = t - (timeline.S1_XRAY + 0.35 + i * 0.16)
        if t < 9.6:
            label(img, cam.p(*part), cam.p(*tag), name, age, "#ffb27a", 2)
    if value >= 37.5:
        big = smooth(7.8, 8.2, t)
        col = "#ffd23f" if value < 40 else "#ff5a3c"
        flat(img, Shape().oval(384, 56, 148 * big, 42 * big), "#0a0614", 0.8)
        text(img, 384, 33, f"{value:.1f}°C", col, 7, alpha=big)
    stage.rim(img, "#ff2a10", 0.75 * hot)
    return img


def render(t):
    if t < timeline.S1_FACE:
        img = _walk(t)
        stage.subtitle(img, t, [(1.2, 3.8, ["A DAY OF", "*EXTREME HEAT*"])], y=836)
    elif t < timeline.S1_BODY:
        img = _closeup(t)
    else:
        img = _inside(t)
        stage.subtitle(img, t, [(timeline.S1_BODY + 0.1, 8.3, ["THE COOLING SYSTEM", "IS *OVERWHELMED*"]),
                                (8.3, 10.0, ["THIS CAN BE", "*LIFE-THREATENING*", "HEATSTROKE"])], y=800)
        stage.cut_flash(img, t, timeline.S1_BODY, "#ffd9a0", 0.3)
    if t >= timeline.S1_FACE:
        stage.temperature_chip(img, t)
    return vignette(img, 0.4)
