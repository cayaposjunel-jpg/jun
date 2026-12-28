"""The heart opened into its four chambers, a vessel seen from inside, and skin in section."""
import math
from functools import lru_cache

from PIL import Image, ImageDraw

from .core import H, W, Shape, clamp, flat, glow, noise, rgb, spline, volume
from .stage import BLUE_CELL, RED_CELL, point_on, red_cell

MUSCLE = ["#3a0610", "#70101e", "#a81c2c", "#d83c40", "#ff8872"]
OXY = ["#30040c", "#600a18", "#961426", "#c62a34", "#f06458"]
DEOXY = ["#100a34", "#221a5e", "#38308c", "#5250b8", "#8886e0"]
ARTERY = ["#38040e", "#78101e", "#b81e2e", "#e84440", "#ff9a80"]
VEIN = ["#0e1440", "#1c2a72", "#2e44a8", "#4a68d0", "#8ca8f4"]

# outlines at rest; "viewer left" holds the right side of the heart
CHAMBERS = {
    "RA": ([(132, 330), (190, 308), (246, 330), (248, 420), (206, 452), (146, 440), (116, 388)], (182, 382)),
    "LA": ([(298, 322), (358, 300), (414, 326), (420, 392), (384, 436), (320, 438), (292, 392)], (356, 374)),
    "RV": ([(132, 476), (196, 462), (250, 478), (262, 556), (268, 640), (242, 668), (180, 620), (136, 548)], (196, 544)),
    "LV": ([(300, 474), (356, 462), (398, 486), (400, 560), (372, 640), (322, 700), (300, 660), (292, 560)], (346, 552)),
}
WALL = [(94, 380), (124, 296), (206, 268), (272, 300), (340, 264), (424, 284), (464, 370), (452, 480), (430, 600),
        (374, 710), (316, 752), (236, 712), (150, 640), (96, 530)]

# (path, colour of the cells) for the blood's way through each side
RIGHT_IN = [(150, 130), (158, 250), (176, 330), (188, 390)]
RIGHT_DOWN = [(188, 390), (196, 454), (198, 520), (214, 590)]
RIGHT_OUT = [(214, 590), (246, 540), (262, 440), (262, 330), (242, 230), (180, 200), (60, 196)]
LEFT_IN = [(520, 350), (440, 350), (390, 366), (350, 380)]
LEFT_DOWN = [(350, 380), (346, 452), (344, 540), (334, 626)]
LEFT_OUT = [(334, 626), (306, 540), (296, 420), (290, 260), (306, 170), (366, 138), (426, 172), (442, 300), (446, 420)]


def squeeze(phase, length, ventricle):
    """0 relaxed .. 1 fully contracted. Atria fire first, then the ventricles."""
    u = phase / length
    start, span = (0.12, 0.42) if ventricle else (0.78, 0.3)
    k = (u - start) % 1.0
    return math.sin(math.pi * k / span) if k < span else 0.0


def _scaled(pts, centre, s):
    cx, cy = centre
    return [(cx + (x - cx) * s, cy + (y - cy) * s) for x, y in pts]


def _tube(img, path, width, ramp):
    pts = spline(path, 10, closed=False)
    volume(img, Shape().line(pts, width), ramp, width * 0.45)


def section(img, t, phase, length):
    """The beating four-chambered heart with blood moving through it."""
    atrial, vent = squeeze(phase, length, False), squeeze(phase, length, True)
    _tube(img, [(150, 110), (158, 250), (176, 330)], 58, VEIN)        # superior vena cava
    _tube(img, [(150, 800), (132, 620), (140, 450)], 50, VEIN)        # inferior vena cava
    _tube(img, [(540, 350), (440, 350), (390, 366)], 40, ARTERY)      # pulmonary veins
    _tube(img, [(290, 380), (290, 260), (306, 170), (366, 138), (426, 172), (442, 300), (446, 460)], 60, ARTERY)  # aorta
    for x in (306, 350, 394):
        _tube(img, [(x, 150), (x + (x - 350) * 0.3, 70)], 22, ARTERY)
    _tube(img, [(262, 450), (262, 330), (242, 230), (180, 200), (40, 196)], 52, VEIN)     # pulmonary artery
    wall = _scaled(WALL, (280, 500), 1.0 - 0.035 * vent)
    volume(img, Shape().poly(spline(wall, 8)), MUSCLE, 56)
    d = ImageDraw.Draw(img)
    for i in range(13):     # muscle grain
        a = i / 13 * 2 * math.pi
        d.arc([150 + math.cos(a) * 40, 330 + math.sin(a) * 40, 420 + math.cos(a) * 24, 700 + math.sin(a) * 24],
              int(math.degrees(a)), int(math.degrees(a)) + 60, fill=rgb(MUSCLE[1]), width=3)
    for name, (pts, centre) in CHAMBERS.items():
        ventricle = name.endswith("V")
        s = 1.0 - (0.2 if ventricle else 0.16) * (vent if ventricle else atrial)
        cavity = spline(_scaled(pts, centre, s), 8)
        ramp = DEOXY if name.startswith("R") else OXY
        d.line(cavity + [cavity[0]], fill=rgb(MUSCLE[4]), width=9)
        volume(img, Shape().poly(cavity), ramp, 46, light=(0.45, 0.65, 0.62), outline=False, ambient=0.3)
    d = ImageDraw.Draw(img)
    for x, left, right in ((194, 148, 240), (346, 306, 390)):     # valves open while the ventricles fill
        opening = clamp(1 - vent * 2.2)
        for hinge, side in ((left, 1), (right, -1)):
            tip = (hinge + side * (46 - 26 * opening), 462 + 30 * opening)
            d.line([(hinge, 458), tip], fill=rgb("#ffe0c8"), width=6)
            for k in range(2):
                d.line([tip, (x - side * 14 + side * k * 20, 556)], fill=rgb("#d8a898"), width=1)
    routes = ((RIGHT_IN, BLUE_CELL, 0.55, 5), (RIGHT_DOWN, BLUE_CELL, 0.9 if atrial else 0.4, 5),
              (RIGHT_OUT, BLUE_CELL, 0.5, 11), (LEFT_IN, RED_CELL, 0.6, 5),
              (LEFT_DOWN, RED_CELL, 0.9 if atrial else 0.4, 5), (LEFT_OUT, RED_CELL, 0.5, 13))
    for n, (path, ramp, speed, count) in enumerate(routes):
        pts = spline(path, 10, closed=False)
        for i in range(count):
            u = (t * speed + i / count) % 1.0
            x, y = point_on(pts, u)
            red_cell(img, x + (noise(i + n * 20) - 0.5) * 18, y + (noise(i + n * 20 + 7) - 0.5) * 18, 10,
                     turn=t * 90 + i * 70, ramp=ramp)


def tunnel(img, t, rush):
    """Flying down a vessel among tumbling red cells; rush sets the speed."""
    cx, cy = 270 + 26 * math.sin(t * 1.3), 440 + 22 * math.cos(t * 1.1)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, H], fill=rgb("#2a0208"))
    rings = 22
    offset = (t * rush * 0.45) % 1.0
    for i in range(rings):
        u = (i + offset) / rings           # 0 far .. 1 near
        r = 46 + 640 * u ** 2.3
        ox, oy = cx + (270 - cx) * u, cy + (440 - cy) * u
        shade = 0.25 + 0.75 * u
        wobble = 1 + 0.04 * math.sin(i * 1.7 + t * 7)
        color = (int(60 + 168 * shade * (1.0 if i % 2 else 0.84)), int(6 + 44 * shade), int(14 + 42 * shade), 255)
        d.ellipse([ox - r * wobble, oy - r * wobble * 1.25, ox + r * wobble, oy + r * wobble * 1.25], outline=color,
                  width=max(3, int(6 + 66 * u ** 1.6)))
        for k in range(5):     # endothelial cells lining the wall
            a = k / 5 * 2 * math.pi + i * 1.1
            x, y = ox + math.cos(a) * r * wobble, oy + math.sin(a) * r * wobble * 1.25
            s = 2 + 15 * u ** 1.6
            d.ellipse([x - s * 1.7, y - s * 0.7, x + s * 1.7, y + s * 0.7], fill=(color[0] - 30, color[1], color[2] + 6, 255))
    glow(img, cx, cy, 190, "#ff6a48", 0.85)
    cells = []
    for i in range(46):
        u = (noise(i) + t * rush * (0.16 + noise(i + 3) * 0.14)) % 1.0
        a = noise(i + 11) * 2 * math.pi + t * 0.25
        spread = (30 + 330 * u ** 2.1) * (0.25 + 0.75 * noise(i + 19))
        cells.append((u, cx + math.cos(a) * spread, cy + math.sin(a) * spread * 1.35, i))
    for u, x, y, i in sorted(cells):
        r = 4 + 62 * u ** 2.2
        if i % 17 == 3:     # an occasional white cell
            volume(img, Shape().oval(x, y, r, r * 0.94), ["#4a4460", "#8c84a0", "#c8c0d4", "#ece8f4", "#ffffff"], r * 0.8)
            flat(img, Shape().oval(x + r * 0.15, y, r * 0.42, r * 0.34), "#7a5aa0", 0.75)
        else:
            red_cell(img, x, y, r, turn=t * (60 + i * 3) + i * 41, squash=0.45 + 0.5 * abs(math.sin(t * 1.7 + i)))


@lru_cache(maxsize=1)
def _skin_base():
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    surface = [(x, 372 + 10 * math.sin(x / 37.0) + 5 * math.sin(x / 13.0)) for x in range(-10, 561, 10)]
    d.polygon(surface + [(560, 960), (-10, 960)], fill=rgb("#7c3a30"))
    d.polygon(surface + [(560, 470), (-10, 470)], fill=rgb("#d8906c"))
    d.polygon([(x, y + 14) for x, y in surface] + [(560, 450), (-10, 450)], fill=rgb("#c2745a"))
    d.line(surface, fill=rgb("#ffd0a8"), width=8)
    d.rectangle([0, 760, W, H], fill=rgb("#c89440"))
    for i in range(240):     # cells and fibres
        x, y = noise(i) * W, 400 + noise(i + 300) * 66
        d.ellipse([x - 7, y - 4, x + 7, y + 4], fill=rgb("#a85a48"), outline=rgb("#e8a884"))
    for i in range(150):
        x, y = noise(i + 40) * W, 480 + noise(i + 500) * 260
        d.line(spline([(x, y), (x + 22, y + (noise(i) - 0.5) * 24), (x + 46, y)], 6, closed=False),
               fill=rgb("#98524a" if i % 2 else "#b06a58"), width=3)
    for i in range(40):
        x, y = noise(i + 70) * W, 790 + noise(i + 90) * 170
        volume(img, Shape().oval(x, y, 26 + noise(i) * 14), ["#7a5418", "#b0802c", "#dcae48", "#f4d070", "#fff0b0"], 26)
    return img


def skin(img, t, dilate, sweat):
    """Capillary loops near the surface widen and carry heat up and out."""
    img.alpha_composite(_skin_base())
    width = 9 + 17 * dilate
    for y, ramp in ((690, ARTERY), (724, VEIN)):
        volume(img, Shape().line(spline([(-30, y), (150, y - 14), (330, y + 10), (570, y - 6)], 10, closed=False),
                                 26 + 8 * dilate), ramp, 14)
    loops = []
    for i, x in enumerate((60, 168, 372, 474)):
        path = spline([(x - 26, 690), (x - 30, 580), (x - 20, 470), (x, 438), (x + 20, 470), (x + 30, 580),
                       (x + 26, 716)], 10, closed=False)
        half = len(path) // 2
        volume(img, Shape().line(path[half:], width), VEIN, max(3, width * 0.45))
        volume(img, Shape().line(path[:half + 1], width), ARTERY, max(3, width * 0.45))
        loops.append(path)
        if dilate:
            glow(img, x, 455, 80, "#ff4420", 0.65 * dilate * (0.8 + 0.2 * math.sin(t * 8 + i)))
    for i, path in enumerate(loops):
        for k in range(8):
            u = (t * (0.22 + 0.22 * dilate) + k / 8 + noise(i)) % 1.0
            x, y = point_on(path, u)
            red_cell(img, x, y, 4 + 4 * dilate, turn=t * 80 + k * 50, ramp=RED_CELL if u < 0.5 else BLUE_CELL)
    # sweat gland: a coil with a duct to the surface
    coil = [(270 + math.cos(k * 0.55) * (34 - k * 0.2), 614 + math.sin(k * 0.8) * 24 + k * 0.6) for k in range(48)]
    duct = [(270, 612), (262, 560), (280, 520), (262, 480), (280, 440), (268, 402), (272, 370)]
    d = ImageDraw.Draw(img)
    for path in (spline(coil, 3, closed=False), spline(duct, 8, closed=False)):
        d.line(path, fill=rgb("#4a3050"), width=16, joint="curve")
        d.line(path, fill=rgb("#c89ad0"), width=9, joint="curve")
    pts = spline(duct, 8, closed=False)
    for k in range(5):
        x, y = point_on(pts, (t * 0.5 + k / 5) % 1.0)
        d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=rgb("#d8f4ff"))
    r = 7 + 17 * sweat
    flat(img, Shape().oval(272, 372 - r * 0.6, r, r * 0.75), "#bfe9ff", 0.85)
    flat(img, Shape().oval(266, 368 - r * 0.8, r * 0.3, r * 0.2), "#ffffff")
    waves = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    w = ImageDraw.Draw(waves)
    for i, x in enumerate((60, 168, 272, 372, 474)):
        for k in range(3):
            life = (t * 0.6 + k / 3 + i * 0.13) % 1.0
            base = 352 - life * 190
            pts = [(x + math.sin(s * 0.9 + t * 4 + i) * 13, base - s * 9) for s in range(8)]
            w.line(spline(pts, 5, closed=False), fill=(255, 176, 80, int(230 * (1 - life) * (0.35 + 0.65 * dilate))), width=5)
    img.alpha_composite(waves)
