"""29-40 s: the brain inside the skull, its neurons, and the nervous system."""
import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from engine import anatomy as A
from engine import font, medical
from engine.core import (H, W, Cam, Shape, flat, glow, keys, layer, noise, pulse, rgb, shade, shake, smooth,
                         spline, tint, vignette, volume)
from timeline import BRAIN_HITS, DISRUPTION, NERVE_VIEW, NEURON_VIEW

START = 29.0

# side view, facing left
SKULL = [(62, 300), (68, 240), (100, 188), (160, 160), (230, 166), (284, 200), (306, 258), (302, 318),
         (276, 364), (238, 384), (214, 410), (198, 446), (160, 452), (140, 478), (98, 480), (76, 458),
         (80, 430), (68, 418), (76, 402), (54, 388), (70, 352), (60, 326)]
CAVITY = [(80, 300), (86, 242), (116, 200), (168, 176), (228, 180), (274, 210), (292, 262), (288, 316),
          (264, 350), (224, 362), (196, 356), (170, 340), (130, 334), (94, 328)]


@lru_cache(maxsize=1)
def _brain():
    """The brain as one sprite (360x640 canvas), with winding folds."""
    img = layer()
    cerebrum = spline([(96, 292), (100, 248), (126, 212), (172, 190), (224, 192), (262, 218), (278, 262),
                       (272, 300), (246, 322), (214, 314), (188, 326), (156, 328), (136, 312), (110, 316)], 8)
    cereb = spline([(214, 322), (246, 318), (270, 308), (276, 332), (254, 352), (222, 352), (206, 338)], 8)
    stem = [(190, 318), (212, 318), (219, 346), (220, 368), (208, 370), (200, 354), (186, 336)]
    volume(img, Shape().poly(stem), ["#4a2a30", "#8a5a58", "#bd867a", "#dfae9a", "#f6d5c0"], 9)
    volume(img, Shape().poly(cereb), ["#3e1830", "#6e2e4a", "#a24a66", "#c97086", "#eaa0aa"], 16)
    d = ImageDraw.Draw(img)
    for k in range(7):
        y = 324 + k * 5
        d.line(spline([(214 + k, y - 4), (244, y + 2), (270 - k * 2, y - 8)], 8, closed=False), fill=rgb("#5a1f3c"))
    s = Shape().poly(cerebrum)
    mask, x0, y0 = s.mask(W, H, 10)
    spr = shade(mask, ["#4a1c34", "#86384e", "#bf5f6c", "#e28a8a", "#fbc0b4"], 48, offset=(x0, y0))
    yy, xx = np.mgrid[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]].astype(float)
    wx = xx + 9 * np.sin(yy / 15.0) + 5 * np.sin((xx + yy) / 9.0)
    wy = yy + 9 * np.sin(xx / 17.0) + 5 * np.sin((xx - yy) / 11.0)
    field = np.sin(wx / 7.4) + np.sin(wy / 8.1)
    inner = ndimage.distance_transform_edt(mask) > 2
    groove = inner & (np.abs(field) < 0.24)
    lip = inner & (field >= 0.24) & (field < 0.5)
    spr[groove, :3] = (spr[groove, :3] * 0.5).astype(np.uint8)
    spr[lip, :3] = np.clip(spr[lip, :3] * 1.12 + 6, 0, 255).astype(np.uint8)
    img.alpha_composite(Image.fromarray(spr, "RGBA"), (x0, y0))
    ImageDraw.Draw(img).line(spline([(130, 296), (166, 282), (196, 268), (214, 236), (230, 224)], 8, closed=False),
                             fill=rgb("#4a1c34"), width=3)
    return img


@lru_cache(maxsize=1)
def _skull():
    img = layer()
    ring = Shape().poly(spline(SKULL, 7))
    ring.cut_poly(spline(CAVITY, 7))
    ring.cut_oval(108, 356, 22, 18)    # eye socket
    ring.cut_poly([(58, 388), (80, 384), (76, 402)])
    ring.cut_oval(196, 384, 12, 13)
    volume(img, ring, A.BONE, 11)
    d = ImageDraw.Draw(img)
    for k in range(6):
        x = 80 + k * 10
        d.line([x, 430, x, 450], fill=rgb("#3c3a52"), width=1)
    d.line(spline([(76, 440), (112, 442), (146, 436)], 6, closed=False), fill=rgb("#3c3a52"), width=2)
    return img


def _offset(t):
    """Brain position relative to the skull; negative is towards the face."""
    a, b, c, d = BRAIN_HITS
    return keys(t, [(a - 0.45, (0,)), (a, (-15,)), (a + 0.35, (-13,)), (b, (15,)), (b + 0.35, (12,)),
                    (c, (-11,)), (d, (8,)), (d + 0.7, (0,))])[0]


def side_view(t):
    img = medical.background(t, "#05051a", "#14123a", "#05061a")
    enter = keys(t, [(START + 1.0, (70,)), (BRAIN_HITS[0] - 0.45, (0,))])[0]
    skin = spline([(34, 300), (46, 220), (92, 164), (170, 136), (250, 146), (312, 196), (332, 272), (320, 350),
                   (286, 400), (264, 450), (268, 560), (150, 560), (140, 510), (84, 508), (52, 480), (60, 440),
                   (44, 414), (24, 378), (44, 344)], 6)
    skin = [(x + enter, y) for x, y in skin]
    flat(img, Shape().poly(skin), rgb("#1c4f8c", 105))
    ImageDraw.Draw(img).line(skin + [skin[0]], fill=rgb("#6fd2ff"), width=2)
    flat(img, Shape().poly([(x + enter, y) for x, y in spline(CAVITY, 7)]), rgb("#0b0d2a", 225))
    dx = _offset(t)
    squash = 1 - 0.05 * max(pulse(t, h, 0.05, 0.25) for h in BRAIN_HITS)
    brain = _brain()
    box = brain.getbbox()
    part = brain.crop(box)
    part = part.resize((max(1, int(part.width * squash)), part.height), Image.NEAREST)
    anchor = box[0] if dx < 0 else box[2] - part.width
    img.alpha_composite(part, (int(anchor + dx + enter), box[1]))
    skull = _skull()
    img.alpha_composite(skull, (max(0, int(enter)), 0), (max(0, int(-enter)), 0))

    for i, hit in enumerate(BRAIN_HITS):
        p = pulse(t, hit, 0.05, 0.55)
        if p > 0.05:
            x, y = (92, 262) if i % 2 == 0 else (284, 262)
            glow(img, x, y, 66, "#ff2a18", p)
            d = ImageDraw.Draw(img)
            for k in range(9):
                a = (math.pi if i % 2 == 0 else 0) - 1.1 + k * 0.275
                r0, r1 = 22, 22 + 26 * p
                d.line([x + math.cos(a) * r0, y + math.sin(a) * r0, x + math.cos(a) * r1, y + math.sin(a) * r1],
                       fill=rgb("#ffd23f"), width=2)
    a, b = BRAIN_HITS[0], BRAIN_HITS[1]
    if a - 0.5 <= t < a + 0.3:
        medical.arrow(img, (232, 130), (130, 130), "#ffd23f", 6, 12)
    if b - 0.6 <= t < b + 0.3:
        medical.arrow(img, (130, 130), (232, 130), "#ffd23f", 6, 12)
    u = t - START
    for lo, hi, anchor_pt, pos, name in ((1.7, 6.0, (120, 184), (50, 150), "SKULL"),
                                         (2.0, 6.0, (190, 230), (286, 110), "BRAIN"),
                                         (2.9, 6.0, (252, 342), (306, 450), "CEREBELLUM"),
                                         (3.2, 6.0, (202, 340), (250, 498), "BRAIN STEM")):
        if lo <= u < hi:
            font.label(img, anchor_pt, pos, name, u - lo, scale=1 if len(name) > 6 else 2)
    if BRAIN_HITS[0] - 0.1 <= t:
        font.text(img, 76, 544, "IMPACT", "#ff8a6a", 2)
    if BRAIN_HITS[1] - 0.1 <= t:
        font.text(img, 284, 544, "REBOUND", "#ff8a6a", 2)
    return img


# ------------------------------------------------------------------ neurons
SOMA = [(70, 190), (250, 170), (160, 268), (58, 352), (290, 300), (190, 392), (84, 486), (286, 470), (170, 556)]
LINKS = [(0, 2), (1, 2), (2, 3), (2, 4), (2, 5), (3, 6), (4, 5), (4, 7), (5, 6), (5, 7), (6, 8), (7, 8), (0, 1)]
BROKEN = (2, 4, 7, 9)


def _axon(i):
    a, b = SOMA[LINKS[i][0]], SOMA[LINKS[i][1]]
    mx, my = (a[0] + b[0]) / 2 + (noise(i) - 0.5) * 70, (a[1] + b[1]) / 2 + (noise(i + 30) - 0.5) * 70
    return spline([a, (mx, my), b], 30, closed=False)


@lru_cache(maxsize=1)
def _cells():
    img = layer()
    ramp = ["#0b1c52", "#123a8c", "#1e68c8", "#3f9cf0", "#b0e6ff"]
    for i, (x, y) in enumerate(SOMA):
        for k in range(6):
            a = noise(i * 9 + k) * math.tau
            mid = (x + math.cos(a) * 28, y + math.sin(a) * 28)
            end = (x + math.cos(a + 0.5) * 50, y + math.sin(a + 0.5) * 50)
            volume(img, Shape().line([(x, y), mid], 6).line([mid, end], 3), ramp, 3)
    return img


@lru_cache(maxsize=1)
def _bodies():
    img = layer()
    for x, y in SOMA:
        volume(img, Shape().oval(x, y, 19, 17), ["#141c66", "#2440a0", "#3a72d8", "#62aef6", "#d4f4ff"], 17)
        volume(img, Shape().oval(x + 2, y + 2, 7), ["#3a1060", "#6a24a0", "#a04ad0", "#d88af8"], 7)
    return img


def neuron_view(t):
    img = medical.background(t, "#07041c", "#140c38", "#05041a")
    hurt = smooth(DISRUPTION, DISRUPTION + 0.5, t)
    img.alpha_composite(_cells())
    d = ImageDraw.Draw(img)
    for i in range(len(LINKS)):
        path = _axon(i)
        broken = hurt > 0 and i in BROKEN
        d.line(path, fill=rgb("#0c2a70"), width=7)
        d.line(path, fill=rgb("#a83050" if broken else "#3f8ae0"), width=3)
        if broken:
            mid = len(path) // 2
            gx, gy = path[mid]
            d.ellipse([gx - 9 * hurt, gy - 9 * hurt, gx + 9 * hurt, gy + 9 * hurt], fill=rgb("#10082c"))
            glow(img, gx, gy, 22, "#ff3050", 0.5 + 0.5 * math.sin(t * 25 + i))
            d = ImageDraw.Draw(img)
        for k in range(2):
            u = (t * (0.75 + noise(i) * 0.3) + noise(i + 5) + k * 0.5) % 1.0
            if broken and u > 0.45:
                continue
            x, y = path[int(u * (len(path) - 1))]
            glow(img, x, y, 15, "#aef6ff", 1.0)
            d = ImageDraw.Draw(img)
            d.rectangle([x - 1, y - 1, x + 1, y + 1], fill=rgb("#ffffff"))
    img.alpha_composite(_bodies())
    for i, (x, y) in enumerate(SOMA):
        fire = pulse((t * 0.9 + noise(i)) % 1.0, 0.3, 0.1, 0.3)
        glow(img, x, y, 38, "#ff4060" if hurt and i in (2, 5) else "#60c8ff", 0.65 * fire)
    zoom = 1.0 + 0.12 * (t - NEURON_VIEW) / (NERVE_VIEW - NEURON_VIEW)
    cw, ch = int(W / zoom), int(H / zoom)
    img = img.crop(((W - cw) // 2, (H - ch) // 2, (W + cw) // 2, (H + ch) // 2)).resize((W, H), Image.NEAREST)
    font.text(img, W / 2, 596, "NEURONS", "#aef6ff", 2)
    return img


def nerve_view(t):
    img = medical.background(t, "#02061a", "#061436", "#02061a")
    cam = Cam(*keys(t - NERVE_VIEW, [(0.0, (180, 150, 1.8)), (1.6, (180, 392, 0.74)), (2.5, (180, 392, 0.76))]),
              sy=390)
    A.silhouette(img, cam, 1.0, "#0e2f66", "#3fa8ff")
    A.skeleton(img, cam, alpha=0.16)
    A.nerves(img, cam, t, broken=0.0)
    return img


def render(t):
    u = t - START
    if u < 1.0:   # dive from the chest up into the head
        img = medical.background(t, "#05051a", "#14123a", "#05061a")
        cam = Cam(*keys(u, [(0.0, (180, 240, 1.4)), (0.9, (180, 90, 4.6))]), sy=330)
        A.silhouette(img, cam)
        A.skeleton(img, cam)
    elif t < NEURON_VIEW:
        img = side_view(t)
    elif t < NERVE_VIEW:
        img = neuron_view(t)
    else:
        img = nerve_view(t)

    for a, b, lines in ((1.5, 3.9, ["THE SKULL STOPS.", "THE *BRAIN* KEEPS MOVING"]),
                        (4.1, 5.95, ["IT CAN HIT THE SKULL", "AT THE *FRONT* AND *BACK*"]),
                        (6.15, 7.3, ["NERVE FIBERS CAN", "*STRETCH* AND MISFIRE"]),
                        (7.4, 8.5, ["*CONCUSSION* OR A MORE", "SERIOUS BRAIN INJURY"]),
                        (8.7, 11.2, ["*WARNING SIGNS:*", "WORSENING HEADACHE,", "VOMITING, CONFUSION,",
                                     "UNUSUAL SLEEPINESS"])):
        font.caption(img, lines, 46, u - a, hold=b - a)

    img = shake(img, t, 9 * max(pulse(t, h, 0.04, 0.4) for h in BRAIN_HITS))
    vignette(img)
    tint(img, "#000000", 1 - smooth(0.0, 0.2, u))
    for cut in (START + 1.0, NEURON_VIEW, NERVE_VIEW):
        tint(img, "#dff4ff", 0.85 * max(0, 1 - abs(t - cut) / 0.14))
    return img
