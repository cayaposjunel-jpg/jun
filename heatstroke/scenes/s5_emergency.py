"""50-65 s: every system at risk, then rapid cooling in the emergency room."""
import math

from PIL import Image, ImageDraw

import timeline
from engine import anatomy, room, stage
from engine.core import Cam, H, W, clamp, glow, noise, rgb, spline, vignette
from engine.font import label

ARTERY, VEIN = "#ff4a40", "#4a7cff"


def _vessels():
    half = [
        [(184, 252), (188, 222), (196, 214), (196, 180), (190, 140), (192, 96)],
        [(196, 214), (226, 182), (252, 190), (262, 240), (272, 300), (282, 356), (288, 408), (290, 446)],
        [(188, 262), (182, 300), (182, 344), (182, 370), (204, 400), (206, 440), (208, 500), (206, 552), (207, 620),
         (204, 696), (214, 734)],
        [(182, 310), (200, 314), (214, 320)],
        [(182, 336), (194, 338), (206, 336)],
        [(206, 552), (216, 600), (214, 660), (220, 730)],
        [(262, 240), (268, 270), (264, 300)],
    ]
    return half + [[(360 - x, y) for x, y in p] for p in half]


VESSELS = [spline(p, 8, closed=False) for p in _vessels()]


def _vessel_layer(img, cam, t, alpha):
    if alpha <= 0.02:
        return
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    for i, path in enumerate(VESSELS):
        color = ARTERY if i < len(VESSELS) // 2 else VEIN
        d.line(cam.pts(path), fill=rgb(color), width=max(2, int(cam.s(2.6))), joint="curve")
    over.putalpha(over.getchannel("A").point(lambda v: int(v * alpha)))
    img.alpha_composite(over)
    for i, path in enumerate(VESSELS):
        q = cam.pts(path)
        stage.flow(img, q if i < len(VESSELS) // 2 else q[::-1], t, "#fff0e0", count=4, speed=0.5, size=2,
                   light=0.4 * alpha, phase=noise(i))


SPOTS = {"BRAIN": ([(180, 74)], (300, 70)), "HEART": ([(194, 254)], (304, 214)), "LUNGS": ([(146, 232)], (58, 226)),
         "LIVER": ([(150, 308)], (56, 306)), "KIDNEYS": ([(151, 335), (209, 335)], (306, 334)),
         "MUSCLES": ([(208, 470)], (312, 470)), "BLOOD VESSELS": ([(84, 300)], (64, 520))}


def _rollcall(t):
    age = t - 50.0
    cam = Cam(180, 392, 1.13 + 0.03 * age, W / 2, H * 0.515)
    phase, length = timeline.beat_phase(t)
    beat = math.exp(-phase / length * 6)
    img = stage.backdrop(t, halo="#5a1020", mote="#a04838", rise=24)
    on = dict(timeline.HIGHLIGHTS)
    muscle = clamp((t - on["MUSCLES"]) / 0.25)
    anatomy.silhouette(img, cam, 1.0, fill="#3a1c4e", rim="#ff9a6a")
    anatomy.skeleton(img, cam, 0.22)
    anatomy.muscles(img, cam, 0.8 * muscle * (1 - 0.55 * clamp((t - on["BLOOD VESSELS"]) / 0.3)), flex=math.sin(t * 7))
    anatomy.organs(img, cam, 1.0, breath=math.sin(t * 7), beat=beat)
    anatomy.kidneys(img, cam, clamp((t - on["KIDNEYS"]) / 0.25))
    anatomy.nerves(img, cam, t, 0.3)
    _vessel_layer(img, cam, t, clamp((t - on["BLOOD VESSELS"]) / 0.3))
    for name, at in timeline.HIGHLIGHTS:
        since = t - at
        if since < 0:
            continue
        points, tag = SPOTS[name]
        flash = math.exp(-since * 2.4)
        for x, y in points:
            px, py = cam.p(x, y)
            glow(img, px, py, cam.s(34 + 30 * flash), "#ffb030", 0.3 + 0.7 * flash)
        label(img, cam.p(*points[-1]), cam.p(*tag), name, since, "#ffd23f", 2)
    stage.embers(img, t, 50, seed=1000)
    return img


def _er(t):
    img = room.scene(t)
    # cut between the whole room, the pour and the monitor
    if t < 57.4:
        return stage.camera(img, 270, 520, 1.0 + 0.04 * (t - timeline.S5_ER))
    if t < 59.6:
        return stage.camera(img, 232, 690, 1.66 + 0.015 * (t - 57.4))
    if t < 61.4:
        return stage.camera(img, 176, 340, 1.75 + 0.05 * (t - 59.6))
    return stage.camera(img, 270, 540, 1.16 - 0.04 * (t - 61.4))


def render(t):
    if t < timeline.S5_ER:
        img = _rollcall(t)
        stage.cut_flash(img, t, 50.0, "#ffffff", 0.25)
        stage.subtitle(img, t, [(50.2, 54.4, ["THE WHOLE BODY", "IS AT *RISK*"])], y=856)
    else:
        img = _er(t)
        stage.cut_flash(img, t, timeline.S5_ER, "#ffffff", 0.45)
        for cut in (57.4, 59.6, 61.4):
            stage.cut_flash(img, t, cut, "#d8f6ff", 0.18)
        stage.subtitle(img, t, [(54.6, 57.4, ["HEATSTROKE IS A", "*MEDICAL EMERGENCY*", "CALL FOR HELP NOW"], "#ff5a3c"),
                                (57.5, 59.6, ["*COOL IMMEDIATELY*", "COLD-WATER IMMERSION"]),
                                (59.7, 61.4, ["WATCH THE HEART", "AND TEMPERATURE"]),
                                (61.6, 65.0, ["EVEN WITH TREATMENT,", "*RECOVERY IS NOT*", "*GUARANTEED*"])], y=842)
    stage.temperature_chip(img, t)
    return vignette(img, 0.4)
