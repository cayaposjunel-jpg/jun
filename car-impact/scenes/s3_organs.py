"""18-29 s: muscles, organs that keep moving, and bleeding you cannot see."""
import math

from PIL import ImageDraw

from engine import anatomy as A
from engine import font, medical
from engine.core import (W, Cam, Shape, flat, glow, keys, noise, pulse, rgb, shake, smooth, spline, tint, vignette,
                         volume)
from timeline import BLEED, JOLT

START = 18.0

CAMERA = [(0.0, (182, 252, 2.25)), (1.1, (180, 316, 1.2)), (3.2, (180, 318, 1.27)), (4.3, (181, 284, 2.25)),
          (6.6, (181, 290, 2.3)), (7.7, (194, 312, 2.95)), (11.0, (198, 318, 3.15))]


def _jolt(t):
    age = t - JOLT
    if age < 0:
        return (0.0, 0.0)
    a = math.exp(-age * 2.6)
    return (-13 * a * math.sin(age * 13), 4 * a * math.sin(age * 17))


def _fibres(img, u):
    """Close-up of muscle fibres stretching past their limit."""
    x0, y0, w, h = 24, 448, 312, 120
    d = ImageDraw.Draw(img)
    d.rectangle([x0 - 3, y0 - 3, x0 + w + 3, y0 + h + 3], fill=rgb("#05081a"), outline=rgb("#ffd23f"))
    panel = img.crop((x0, y0, x0 + w, y0 + h))
    ImageDraw.Draw(panel).rectangle([0, 0, w, h], fill=rgb("#2a0a18"))
    stretch = math.sin(u * 4.2) * (0.6 if u < 2.2 else 1.0)
    torn = smooth(2.2, 2.7, u)
    for i in range(7):
        cy = 10 + i * 17
        thick = 13 - 3 * stretch
        pts = [(x, cy + math.sin(x / 34 + i * 1.7) * 2.5) for x in range(-20, w + 40, 24)]
        gap = torn * (8 + 6 * noise(i)) if i in (2, 3, 5) else 0
        cut = 140 + noise(i + 3) * 40
        shapes = [Shape().line(pts, thick)]
        if gap:
            shapes[0].cut_poly([(cut - gap, cy - 12), (cut + gap * 0.4, cy - 12), (cut + gap, cy + 12),
                                (cut - gap * 0.4, cy + 12)])
        for s in shapes:
            volume(panel, s, A.MUSCLE, 7)
        dd = ImageDraw.Draw(panel)
        period = 13 * (1 + 0.28 * stretch)   # sarcomere banding widens as it stretches
        x = (w / 2) % period
        while x < w:
            if not (gap and abs(x - cut) < gap + 3):
                yy = cy + math.sin(x / 34 + i * 1.7) * 2.5
                dd.line([x, yy - thick / 2 + 2, x, yy + thick / 2 - 2], fill=rgb("#6e1524"), width=2)
            x += period
        if gap:
            glow(panel, cut, cy, 24, "#ff4a30", 0.8 * torn)
    img.paste(panel, (x0, y0))
    out = 8 + int(abs(stretch) * 6)
    medical.arrow(img, (x0 + 60, y0 + h + 16), (x0 + 30 - out, y0 + h + 16))
    medical.arrow(img, (x0 + w - 60, y0 + h + 16), (x0 + w - 30 + out, y0 + h + 16))
    font.text(img, W / 2, y0 + h + 10, "MUSCLE FIBERS", "#ffd23f", 2)


def _bleeding(img, cam, u):
    """A dark pool slowly gathering under the spleen and along the liver."""
    k = smooth(0.1, 3.6, u)
    pool = [(214, 326), (226, 330), (232, 324), (234, 338), (228, 350), (216, 354), (204, 348), (196, 340),
            (206, 334)]
    cx, cy = 220, 330
    q = [(cx + (x - cx) * k, cy + (y - cy) * k) for x, y in pool]
    if k > 0.05:
        volume(img, Shape().poly(cam.pts(spline(q, 6))), ["#220006", "#46020d", "#6e0615", "#981122", "#c42a34"],
               max(3, cam.s(9)), alpha=0.9)
    low = [(132, 336), (150, 342), (164, 336), (160, 346), (146, 352), (134, 346)]
    q2 = [(148 + (x - 148) * k * 0.9, 340 + (y - 340) * k) for x, y in low]
    if k > 0.3:
        volume(img, Shape().poly(cam.pts(spline(q2, 6))), ["#220006", "#46020d", "#6e0615", "#981122", "#c42a34"],
               max(3, cam.s(7)), alpha=0.85)
    for i in range(14):
        age = (u * 0.8 + noise(i)) % 1.0
        sx, sy = (222, 320) if i % 2 else (150, 330)
        x, y = cam.p(sx + (noise(i + 9) - 0.5) * 16, sy + age * 26)
        flat(img, Shape().oval(x, y, 1.6 + 2 * (1 - age)), rgb("#c81c2c", int(230 * (1 - age))))


def render(t):
    u = t - START
    img = medical.background(t, "#0a0618", "#1d0f30", "#0a0818")
    cam = Cam(*keys(u, CAMERA), sy=340)
    A.silhouette(img, cam, 1.0)

    muscle_a = smooth(0.35, 1.1, u) * (1 - smooth(3.3, 4.1, u))
    organ_a = smooth(3.4, 4.2, u)
    bleeding = t >= BLEED
    A.skeleton(img, cam, alpha=1 - 0.72 * smooth(0.0, 0.8, u))
    A.muscles(img, cam, muscle_a, flex=math.sin(u * 4.2))
    throb = 0.5 + 0.5 * math.sin((t - BLEED) * 7)
    hurt = ("liver", "spleen") if bleeding and throb > 0.45 else ()
    lit = ("liver", "spleen") if bleeding else ()
    breath = math.sin(t * 2.6)
    beat = pulse((t * 1.25) % 1.0, 0.12, 0.08, 0.22)
    A.organs(img, cam, organ_a, breath=breath, beat=beat, jolt=_jolt(t), hurt=hurt, lit=lit)

    if 0.9 <= u < 3.4:
        _fibres(img, u - 0.9)

    if JOLT <= t < JOLT + 1.4:
        a, b = cam.p(262, 270), cam.p(228, 270)
        medical.arrow(img, a, b, "#ff5a3c", 7, 13)
        a, b = cam.p(98, 270), cam.p(132, 270)
        medical.arrow(img, a, b, "#ff5a3c", 7, 13)

    if bleeding:
        v = t - BLEED
        _bleeding(img, cam, v)
        on = int(v * 4) % 2 == 0
        medical.warning(img, *cam.p(150, 272), 13, on)
        medical.warning(img, *cam.p(236, 282), 13, not on)

    for a, b, anchor, pos, name in ((4.2, 7.0, (146, 214), (54, 168), "LUNGS"),
                                    (4.4, 7.0, (203, 262), (308, 196), "HEART"),
                                    (4.6, 7.0, (148, 308), (54, 446), "LIVER"),
                                    (4.8, 7.0, (226, 310), (308, 468), "SPLEEN"),
                                    (7.9, 11.0, (148, 310), (60, 170), "LIVER"),
                                    (8.1, 11.0, (224, 308), (300, 190), "SPLEEN"),
                                    (8.9, 11.0, (222, 346), (268, 452), "INTERNAL BLEEDING")):
        if a <= u < b:
            colour = "#ff8a6a" if name in ("INTERNAL BLEEDING",) else "#7fe7ff"
            font.label(img, cam.p(*anchor), pos, name, u - a, colour, 2 if len(name) < 10 else 1)

    for a, b, lines in ((0.3, 3.3, ["MUSCLES AND LIGAMENTS", "CAN *STRETCH* AND *TEAR*"]),
                        (3.8, 6.9, ["THE BODY STOPS FAST.", "THE *ORGANS* KEEP MOVING"]),
                        (7.25, 9.05, ["THE *LIVER* AND *SPLEEN*", "CAN BLEED INSIDE"]),
                        (9.15, 11.2, ["YOU MAY NOT SEE IT", "FROM THE *OUTSIDE*"])):
        font.caption(img, lines, 46, u - a, hold=b - a)

    img = shake(img, t, 8 * pulse(t, JOLT, 0.03, 0.6))
    vignette(img)
    tint(img, "#ffffff", 0.6 * pulse(t, JOLT, 0.03, 0.2))
    tint(img, "#dff4ff", 1 - smooth(0.0, 0.2, u))
    tint(img, "#000000", smooth(10.75, 11.0, u))
    return img
