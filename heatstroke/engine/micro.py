"""Heat-stressed cells, a kidney filter and muscle fibres, seen under the microscope."""
import math
from functools import lru_cache

from PIL import Image, ImageDraw

from .core import H, W, Shape, clamp, flat, glow, mix, noise, rgb, spline, volume
from .stage import RED_CELL, point_on, red_cell

TISSUE = ["#2a1230", "#56264e", "#8a3e6a", "#bc6288", "#eca0b4"]
DEAD = ["#1c1a22", "#35323e", "#55505e", "#787282", "#a49eac"]
NUCLEUS = ["#160a38", "#2c1666", "#48289c", "#6e4cd0", "#ac94f4"]
MITO = ["#4a1c08", "#8a3a10", "#c8641c", "#f29434", "#ffd080"]
MUSCLE = ["#3a0a18", "#6e1524", "#a02431", "#c94445", "#ea7a68"]
TUBULE = ["#3c2408", "#70480e", "#a8761c", "#d8a838", "#f8da80"]
ARTERY = ["#38040e", "#78101e", "#b81e2e", "#e84440", "#ff9a80"]

CELLS = [(96, 236, 92), (300, 196, 84), (478, 300, 90), (188, 408, 100), (394, 456, 106), (70, 584, 86),
         (274, 622, 104), (486, 650, 82), (130, 786, 94), (370, 808, 100), (490, 130, 70), (40, 92, 66)]


def cells(img, t, damage, bursts):
    """Living cells swell, blister and dim as damage goes from 0 to 1."""
    d = ImageDraw.Draw(img)
    for n, (x, y, r) in enumerate(CELLS):
        hurt = clamp(damage * 1.5 - noise(n) * 0.55)
        x += math.sin(t * 1.3 + n) * 4
        y += math.cos(t * 1.1 + n * 2) * 4
        swell = 1 + 0.13 * hurt + 0.015 * math.sin(t * 6 + n)
        outline = []
        for i in range(10):
            a = i / 10 * 2 * math.pi
            k = 0.86 + noise(n * 13 + i) * 0.2 + math.sin(t * 5 + i * 2 + n) * 0.06 * hurt
            outline.append((x + math.cos(a) * r * k * swell, y + math.sin(a) * r * k * swell))
        ramp = [mix(rgb(a), rgb(b), clamp((hurt - 0.45) * 1.8)) for a, b in zip(TISSUE, DEAD)]
        ramp = ["#%02x%02x%02x" % c[:3] for c in ramp]
        body = spline(outline, 6)
        volume(img, Shape().poly(body), ramp, r * 0.5)
        d = ImageDraw.Draw(img)
        d.line(body + [body[0]], fill=rgb("#ffb8c8" if hurt < 0.5 else "#8c8494"), width=4)
        for k in range(4):
            a = k / 4 * 2 * math.pi + n + t * 0.25 * (1 - hurt)
            mx, my = x + math.cos(a) * r * 0.54, y + math.sin(a) * r * 0.54
            ex, ey = math.cos(a + 1.5) * 15, math.sin(a + 1.5) * 15
            volume(img, Shape().line([(mx - ex, my - ey), (mx + ex, my + ey)], 15), MITO if hurt < 0.7 else DEAD, 8)
        nx, ny = x + math.sin(n) * 8, y + math.cos(n) * 8
        volume(img, Shape().oval(nx, ny, r * 0.3 * (1 - 0.3 * hurt)), NUCLEUS, r * 0.24)
        d = ImageDraw.Draw(img)
        for k in range(int(3 * hurt)):     # cracks
            a = noise(n * 7 + k) * 2 * math.pi
            pts = [(x, y)]
            for s in range(1, 5):
                a += (noise(n + k * 9 + s) - 0.5) * 1.1
                pts.append((pts[-1][0] + math.cos(a) * r * 0.25, pts[-1][1] + math.sin(a) * r * 0.25))
            d.line(pts, fill=rgb("#14040c"), width=4)
            d.line([(px + 2, py + 2) for px, py in pts], fill=rgb("#ff8a50"), width=1)
        if hurt > 0.35:     # blisters on the membrane
            for k in range(3):
                a = noise(n * 3 + k + 40) * 2 * math.pi
                br = 6 + 14 * clamp(hurt - 0.35) + 3 * math.sin(t * 7 + k + n)
                flat(img, Shape().oval(x + math.cos(a) * r * swell * 0.96, y + math.sin(a) * r * swell * 0.96, br),
                     "#f0a8c0" if hurt < 0.75 else "#948c9c", 0.8)
    d = ImageDraw.Draw(img)
    for i, at in enumerate(bursts):
        age = t - at
        if 0 <= age < 0.9:
            x, y, r = CELLS[(i * 3 + 3) % len(CELLS)]
            glow(img, x, y, r * 2, "#ffb060", 1 - age / 0.9)
            for k in range(26):
                a = k / 26 * 2 * math.pi + noise(k + i)
                dist = r * 0.5 + age * (120 + noise(k * 3) * 200)
                px, py = x + math.cos(a) * dist, y + math.sin(a) * dist
                s = 7 * (1 - age / 0.9) + 1
                d.ellipse([px - s, py - s, px + s, py + s], fill=rgb("#ffd0a0" if k % 3 else "#c878b0"))


def _tuft():
    """Looping capillaries packed into one ball."""
    out = []
    for k in range(7):
        pts = []
        for i in range(9):
            a = i / 9 * 2 * math.pi * 1.4 + k * 0.9
            r = 34 + 118 * noise(k * 11 + i)
            pts.append((262 + math.cos(a) * r, 372 + math.sin(a) * r * 0.95))
        out.append(spline(pts, 10, closed=False))
    return out


TUFT = _tuft()
AFFERENT = [(-20, 150), (60, 162), (132, 208), (170, 268), (214, 320)]
EFFERENT = [(308, 300), (312, 214), (352, 152), (440, 124), (560, 112)]
TUBE = [(286, 564), (296, 640), (370, 650), (452, 626), (470, 690), (402, 724), (262, 704), (138, 712), (96, 768),
        (158, 814), (320, 800), (430, 830), (440, 900), (430, 980)]


@lru_cache(maxsize=1)
def _glomerulus_base():
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    capsule = [(262, 168), (392, 208), (468, 340), (448, 474), (360, 552), (318, 584), (254, 590), (214, 560),
               (104, 500), (58, 372), (92, 246), (180, 184)]
    volume(img, Shape().line(spline(TUBE, 12, closed=False), 62), TUBULE, 30)
    volume(img, Shape().poly(spline(capsule, 8)), TUBULE, 60)
    inner = [(262 + (x - 262) * 0.83, 372 + (y - 372) * 0.83) for x, y in capsule]
    volume(img, Shape().poly(spline(inner, 8)), ["#1c0e14", "#32181c", "#4c2624", "#66362c", "#84503c"], 90,
           light=(0.45, 0.65, 0.62))
    for path, width in ((AFFERENT, 40), (EFFERENT, 30)):
        volume(img, Shape().line(spline(path, 10, closed=False), width), ARTERY, width * 0.5)
    for path in TUFT:
        volume(img, Shape().line(path, 21), ARTERY, 11)
    return img


def glomerulus(img, t, flow_speed, strain):
    """One kidney filter; flow_speed falls and the tissue darkens as strain rises."""
    img.alpha_composite(_glomerulus_base())
    travel = flow_speed
    for i, path in enumerate(TUFT):
        for k in range(5):
            x, y = point_on(path, (travel * 0.35 + k / 5 + noise(i)) % 1.0)
            red_cell(img, x, y, 8, turn=t * 90 + k * 40 + i * 25, ramp=RED_CELL)
    for path in (spline(AFFERENT, 10, closed=False), spline(EFFERENT, 10, closed=False)):
        for k in range(7):
            x, y = point_on(path, (travel * 0.5 + k / 7) % 1.0)
            red_cell(img, x, y, 11, turn=t * 100 + k * 50)
    d = ImageDraw.Draw(img)
    tube = spline(TUBE, 12, closed=False)
    for k in range(22):     # filtrate drifting down the tubule
        x, y = point_on(tube, (travel * 0.22 + k / 22) % 1.0)
        x += (noise(k) - 0.5) * 30
        y += (noise(k + 9) - 0.5) * 30
        d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=rgb("#fff2a8"))
    for k in range(40):     # droplets squeezed out of the capillaries
        life = (travel * 0.6 + noise(k)) % 1.0
        a = noise(k + 30) * 2 * math.pi
        r = 70 + life * 130
        x, y = 262 + math.cos(a) * r, 372 + math.sin(a) * r + life * 70
        d.rectangle([x - 2, y - 2, x + 2, y + 2], fill=rgb("#ffe890", int(255 * (1 - life))))
    for k in range(9):     # clogged, injured patches
        grow = clamp(strain * 1.6 - noise(k + 3) * 0.6)
        if grow > 0:
            x, y = 262 + (noise(k + 60) - 0.5) * 250, 372 + (noise(k + 70) - 0.5) * 250
            flat(img, Shape().oval(x, y, 30 * grow, 24 * grow), "#1a0a16", 0.75)
            glow(img, x, y, 44 * grow, "#ff5a20", 0.5 * (0.6 + 0.4 * math.sin(t * 8 + k)))


def muscle(img, t, contraction, tears):
    """Striped fibres that shorten and bulge; each tear opens and leaks."""
    for n in range(6):
        y = 176 + n * 128 + 6 * math.sin(t * 2 + n)
        squeeze = contraction * (0.75 + 0.25 * math.sin(n * 1.9))
        thick = 98 * (1 + 0.16 * squeeze)
        pts = [(x, y + 24 * math.sin(x / 150.0 + n * 1.3) * (1 - 0.4 * squeeze)) for x in range(-60, 601, 20)]
        volume(img, Shape().line(pts, thick), MUSCLE, thick * 0.55, outline=True)
        d = ImageDraw.Draw(img)
        spacing = 30 * (1 - 0.2 * squeeze)
        x = (noise(n) * 30 + t * 6) % spacing - 40
        while x < W + 40:     # sarcomere bands
            yy = y + 24 * math.sin(x / 150.0 + n * 1.3) * (1 - 0.4 * squeeze)
            d.line([(x, yy - thick * 0.42), (x + 4, yy), (x, yy + thick * 0.42)], fill=rgb(MUSCLE[1]), width=6)
            d.line([(x + 8, yy - thick * 0.38), (x + 12, yy), (x + 8, yy + thick * 0.38)], fill=rgb(MUSCLE[4]), width=2)
            x += spacing
        for k in (-1, 1):
            d.line([(px, py + k * thick * 0.2) for px, py in pts], fill=rgb(MUSCLE[1]), width=2)
    d = ImageDraw.Draw(img)
    for i, at in enumerate(tears):
        age = t - at
        if age < 0:
            continue
        x, n = 150 + i * 150 - (i == 2) * 80, 1 + i * 2 - (i == 2)
        y = 176 + n * 128 + 24 * math.sin(x / 150.0 + n * 1.3)
        gape = 34 * clamp(age / 0.35)
        jag = []
        for k in range(18):
            ang = k / 18 * 2 * math.pi
            r = 0.55 + noise(i * 40 + k) * 0.9
            jag.append((x + math.cos(ang) * gape * r + math.sin(ang) * 10, y + math.sin(ang) * 60 * (0.6 + 0.4 * r)))
        flat(img, Shape().poly(jag), "#1c020a")
        d = ImageDraw.Draw(img)
        d.line(jag + [jag[0]], fill=rgb("#ff9a80"), width=3)
        if age < 0.5:
            glow(img, x, y, 110, "#ffd080", 1 - age * 2)
        for k in range(22):     # contents spilling out
            life = (age * 0.6 + noise(k + i * 30)) % 1.0
            a = noise(k * 5 + i) * 2 * math.pi
            px, py = x + math.cos(a) * life * 110, y + math.sin(a) * life * 110
            s = 2 + 4 * (1 - life)
            d.ellipse([px - s, py - s, px + s, py + s], fill=rgb("#c8803a" if k % 2 else "#ffc070", int(255 * (1 - life))))
