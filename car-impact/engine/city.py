"""City backdrops: a street seen head-on in perspective, and from the side."""
import math
from functools import lru_cache

from PIL import ImageDraw

from .core import H, W, Shape, flat, glow, gradient, layer, line, noise, poly, rect, rgb, volume

HORIZON, FOCAL, CAM_H = 250, 520, 2.6
CX = 180


def project(x, y, z):
    """World metres (x right, y up, z away) to screen pixels."""
    return (CX + FOCAL * x / z, HORIZON + FOCAL * (CAM_H - y) / z)


def _sky(h=H):
    return gradient(W, h, [(0, "#171a45"), (0.18, "#3b2f6b"), (0.3, "#8e4a7e"),
                           (0.37, "#e4736a"), (0.41, "#ffc078"), (1, "#ffd99a")])


def _clouds(img, seed, y0, y1, color):
    for i in range(14):
        x = noise(seed + i) * 420 - 30
        y = y0 + noise(seed + i * 3) * (y1 - y0)
        w = 30 + noise(seed + i * 7) * 70
        flat(img, Shape().oval(x, y, w / 2, 3).oval(x + w * 0.15, y - 2, w / 4, 4), rgb(color, 120))


@lru_cache(maxsize=1)
def perspective_base():
    img = _sky()
    _clouds(img, 4, 30, 210, "#ff9f86")
    glow(img, 196, 236, 120, "#ffb45e", 0.6)
    volume(img, Shape().oval(196, 232, 17), ["#ffcf6e", "#ffe08f", "#fff0b4", "#fff9d8"], 17, outline=False)
    for i in range(26):   # far skyline
        x = i * 15 - 10
        h = 20 + noise(i + 50) * 58
        if 120 < x < 250:
            h *= 0.45
        rect(img, x, HORIZON - h, x + 13, HORIZON + 4, "#5a3a6e" if i % 2 else "#4a3263")
    # ground
    rect(img, 0, HORIZON, W, H, "#3a3550")
    road = [project(-5, 0, 200), project(5, 0, 200), project(5, 0, 3), project(-5, 0, 3)]
    poly(img, road, "#242238")
    for i in range(900):   # asphalt grain
        x, y = noise(i) * W, HORIZON + 8 + noise(i + 5000) * (H - HORIZON - 8)
        rect(img, x, y, x + 1, y, "#34314c" if i % 3 else "#181628")
    for s in (-1, 1):   # kerbs and lane lines
        line(img, [project(5 * s, 0, 200), project(5 * s, 0, 3)], "#8d86a8", 3)
        line(img, [project(5.3 * s, 0, 200), project(5.3 * s, 0, 3)], "#565072", 2)
    for z in range(12, 90, 7):
        poly(img, [project(-0.08, 0, z), project(0.08, 0, z), project(0.08, 0, z + 3.5),
                   project(-0.08, 0, z + 3.5)], "#e8c65a")
    for k in range(-4, 5):   # zebra crossing: stripes run along the traffic
        x = k * 1.05
        poly(img, [project(x - 0.28, 0, 7.6), project(x + 0.28, 0, 7.6),
                   project(x + 0.28, 0, 5.3), project(x - 0.28, 0, 5.3)], "#c9c2d6")
    poly(img, [project(-5, 0, 9.3), project(5, 0, 9.3), project(5, 0, 8.9), project(-5, 0, 8.9)], "#d8d2e4")
    # buildings on both sides
    walls = ["#4b2c55", "#2f2a55", "#5b3448", "#263460", "#3f2d5e"]
    for s in (-1, 1):
        blocks = [(70, 110, 17), (45, 68, 11), (30, 44, 14), (20, 29, 9), (13.5, 19.5, 12), (6.5, 13, 8.5)]
        for bi, (z0, z1, hgt) in enumerate(blocks):
            x = 6.6 * s
            face = [project(x, 0, z0), project(x, hgt, z0), project(x, hgt, z1), project(x, 0, z1)]
            col = walls[(bi + (s > 0) * 2) % len(walls)]
            poly(img, face, col)
            end = [project(x, 0, z0), project(x, hgt, z0), project(x + 5 * s, hgt, z0), project(x + 5 * s, 0, z0)]
            poly(img, end, "#1e1a3a")
            rows = int(hgt / 1.7)
            cols = max(2, int((z1 - z0) / 1.6))
            for r in range(1, rows):
                for c in range(cols):
                    za = z0 + (c + 0.2) * (z1 - z0) / cols
                    zb = z0 + (c + 0.75) * (z1 - z0) / cols
                    ya, yb = r * 1.7 + 0.5, r * 1.7 + 1.5
                    lit = noise(bi * 100 + r * 10 + c + s * 7)
                    wc = "#ffd27a" if lit > 0.72 else "#ffab5c" if lit > 0.62 else "#16183a"
                    poly(img, [project(x, ya, za), project(x, yb, za), project(x, yb, zb), project(x, ya, zb)], wc)
            poly(img, [project(x, 2.4, z0), project(x, 2.9, z0), project(x, 2.9, z1), project(x, 2.4, z1)],
                 ["#e2556b", "#2fbfae", "#f2a43a"][(bi + (s > 0)) % 3])
            poly(img, [project(x, 0.1, z0 + 0.4), project(x, 2.2, z0 + 0.4), project(x, 2.2, z1 - 0.4),
                       project(x, 0.1, z1 - 0.4)], "#ffcf86" if bi % 2 else "#8fd8e6")
            for c in range(1, 4):
                zc = z0 + c * (z1 - z0) / 4
                line(img, [project(x, 0.1, zc), project(x, 2.2, zc)], "#3a2b48", 2)
    for s in (-1, 1):   # street lamps
        for z in (26, 16, 9.8):
            a, b = project(5.6 * s, 0, z), project(5.6 * s, 5, z)
            line(img, [a, b], "#14122a", max(1, int(30 / z)))
            c = project(4.6 * s, 5, z)
            line(img, [b, c], "#14122a", max(1, int(24 / z)))
            glow(img, c[0], c[1] + 2, 190 / z, "#ffd27a", 0.75)
    return img


def traffic_light(img, x, y, state, scale=1.0):
    """state: 'green', 'yellow' or 'red' for the cars."""
    w, h = 16 * scale, 42 * scale
    volume(img, Shape().poly([(x - w / 2, y), (x + w / 2, y), (x + w / 2, y + h), (x - w / 2, y + h)]),
           ["#05060a", "#10121c", "#1c1f2e", "#30354a"], 5)
    for i, (name, on, off) in enumerate((("red", "#ff3b30", "#3d1216"), ("yellow", "#ffcc20", "#3a2f10"),
                                         ("green", "#2dfc7a", "#0f3322"))):
        cy = y + (7 + i * 14) * scale
        flat(img, Shape().oval(x, cy, 5 * scale), rgb(on if state == name else off))
        if state == name:
            glow(img, x, cy, 24 * scale, on, 0.8)


def walk_signal(img, x, y):
    rect(img, x - 8, y, x + 8, y + 18, "#0b0d16")
    d = ImageDraw.Draw(img)
    g = rgb("#e9fff2")
    d.ellipse([x - 1, y + 2, x + 2, y + 5], fill=g)
    d.line([x, y + 6, x, y + 10], fill=g, width=2)
    d.line([x - 4, y + 9, x, y + 7, x + 4, y + 9], fill=g)
    d.line([x - 3, y + 15, x, y + 11, x + 3, y + 15], fill=g)
    glow(img, x, y + 9, 18, "#40ffa0", 0.45)


@lru_cache(maxsize=1)
def side_base():
    """Street seen from the kerb; the road runs left to right. 360x640."""
    img = _sky()
    _clouds(img, 90, 40, 230, "#ff9f86")
    for i in range(20):
        x = i * 21 - 8
        h = 60 + noise(i + 300) * 130
        rect(img, x, 340 - h, x + 18, 360, "#5a3a6e" if i % 2 else "#4a3263")
        for r in range(int(h // 12)):
            for c in range(2):
                if noise(i * 31 + r * 5 + c) > 0.7:
                    rect(img, x + 4 + c * 8, 346 - h + r * 12, x + 6 + c * 8, 349 - h + r * 12, "#ffc98a")
    fronts = [(-12, 92, 175, "#6b3550"), (94, 196, 132, "#27456a"), (198, 290, 196, "#4a2f62"),
              (292, 376, 150, "#7a4640")]
    for bi, (x0, x1, h, col) in enumerate(fronts):
        top = 392 - h
        volume(img, Shape().poly([(x0, top), (x1, top), (x1, 392), (x0, 392)]),
               [col, col, col], 2)
        rect(img, x0, top, x1, top + 5, "#c7a6b8")
        for r in range(int((h - 70) // 30)):
            for c in range(3):
                wx = x0 + 9 + c * (x1 - x0 - 12) / 3
                wy = top + 14 + r * 30
                lit = noise(bi * 77 + r * 9 + c) > 0.55
                rect(img, wx, wy, wx + 17, wy + 19, "#1a1430")
                rect(img, wx + 2, wy + 2, wx + 15, wy + 17, "#ffd27a" if lit else "#232a58")
                line(img, [(wx + 8, wy + 2), (wx + 8, wy + 17)], "#1a1430")
                rect(img, wx - 2, wy + 20, wx + 19, wy + 22, "#8c6a80")
        awning = ["#e2556b", "#2fbfae", "#f2a43a", "#5c8cff"][bi]
        rect(img, x0 + 8, 346, x1 - 8, 392, "#1a1430")
        rect(img, x0 + 11, 349, x1 - 11, 389, "#ffcf86" if bi % 2 else "#9fe0ea")
        for k in range(x0 + 30, x1 - 12, 22):
            line(img, [(k, 349), (k, 389)], "#3a2b48", 2)
        for k in range(x0 + 6, x1 - 8, 12):
            poly(img, [(k, 334), (k + 12, 334), (k + 12, 346), (k + 6, 351), (k, 346)],
                 awning if (k // 12) % 2 else "#f4ead8")
    # pavement, road, crossing
    rect(img, 0, 392, W, 424, "#8a7f98")
    for x in range(-20, 380, 34):
        line(img, [(x, 424), (x + 20, 392)], "#6e6480")
    rect(img, 0, 424, W, 431, "#c8bdd0")
    rect(img, 0, 431, W, 560, "#272438")
    for i in range(700):
        x, y = noise(i + 7) * W, 432 + noise(i + 900) * 126
        rect(img, x, y, x + 1, y, "#37334e" if i % 3 else "#1b1929")
    for i, (y, hgt) in enumerate(((437, 5), (448, 7), (462, 9), (479, 11), (500, 14), (526, 17))):
        inset = 22 - i * 7
        poly(img, [(168 + inset, y), (262 - inset, y), (264 - inset, y + hgt), (164 + inset, y + hgt)], "#d5cede")
    rect(img, 0, 560, W, 568, "#c8bdd0")
    rect(img, 0, 568, W, H, "#4c4562")
    for x in range(-10, 380, 40):
        line(img, [(x, 640), (x + 30, 568)], "#3b3550")
    for x in (26, 334):   # lamps
        line(img, [(x, 424), (x, 250)], "#14122a", 5)
        line(img, [(x, 252), (x + (18 if x < 180 else -18), 250)], "#14122a", 4)
        lx = x + (20 if x < 180 else -20)
        glow(img, lx, 256, 75, "#ffd27a", 0.7)
        flat(img, Shape().oval(lx, 253, 5, 3), rgb("#fff4cc"))
    return img


def reflections(img, x, y, color, t, length=90, spread=10):
    """Broken vertical streaks of light on a slightly wet road."""
    d = layer(img.width, img.height)
    dd = ImageDraw.Draw(d)
    c = rgb(color)
    for i in range(0, length, 4):
        k = 1 - i / length
        wob = math.sin(i * 0.7 + t * 9) * 3
        half = spread * (0.4 + noise(i + 13) * 0.8) * k
        dd.line([x - half + wob, y + i, x + half + wob, y + i], fill=(c[0], c[1], c[2], int(190 * k)), width=2)
    img.alpha_composite(d)
