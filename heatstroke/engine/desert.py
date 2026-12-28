"""The desert: sky, blazing sun, mountains, cracked earth and blowing dust."""
import math
from functools import lru_cache

from PIL import Image, ImageDraw

from .core import H, W, flat, glow, gradient, noise, rgb, Shape

HORIZON = 540


@lru_cache(maxsize=1)
def _sky():
    return gradient(W, H, [(0.0, "#2c0d33"), (0.16, "#8a2230"), (0.33, "#e4571f"), (0.47, "#ffad42"),
                           (0.57, "#ffe9ae"), (0.6, "#e89a45"), (0.78, "#b25a2c"), (1.0, "#4a1f18")], step=6)


def sun(img, t, x=392, y=232, r=62):
    glow(img, x, y, 330, "#ff7a1a", 0.75 + 0.06 * math.sin(t * 3))
    rays = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(rays)
    for i in range(18):
        a = i / 18 * 2 * math.pi + t * 0.09
        length = r + 90 + 46 * math.sin(t * 1.7 + i * 2.3)
        half = 0.035
        d.polygon([(x + math.cos(a - half) * r, y + math.sin(a - half) * r),
                   (x + math.cos(a) * length, y + math.sin(a) * length),
                   (x + math.cos(a + half) * r, y + math.sin(a + half) * r)], fill=(255, 214, 120, 105))
    img.alpha_composite(rays)
    glow(img, x, y, r * 2.4, "#ffd060", 0.95)
    for radius, color in ((r, "#ffd86a"), (r - 7, "#fff0b0"), (r - 18, "#fffbe6")):
        k = radius + 1.5 * math.sin(t * 5 + radius)
        ImageDraw.Draw(img).ellipse([x - k, y - k, x + k, y + k], fill=rgb(color))


def _ridge(img, scroll, base, amp, color, light, seed):
    pts = []
    for x in range(-6, W + 12, 6):
        u = (x + scroll) / 90.0
        v = (math.sin(u * 0.9 + seed) * 0.5 + math.sin(u * 2.3 + seed * 3) * 0.3
             + math.sin(u * 5.7 + seed * 7) * 0.12 + (noise(int((x + scroll) // 24) + seed) - 0.5) * 0.14)
        pts.append((x, base - amp * (0.55 + v)))
    ImageDraw.Draw(img).polygon(pts + [(W + 12, HORIZON + 4), (-6, HORIZON + 4)], fill=rgb(color))
    ImageDraw.Draw(img).line(pts, fill=rgb(light), width=2)


def _cracks(img, scroll):
    """A cracked clay floor drawn in perspective."""
    d = ImageDraw.Draw(img)
    rows, z = [], 1.0
    while z < 15:
        rows.append(z)
        z *= 1.16
    rows.reverse()

    def node(i, j):
        z = rows[j]
        span = 150.0
        wx = (i + (noise(i * 57 + j * 13) - 0.5) * 0.75 + (0.5 if j % 2 else 0)) * span
        sx = W / 2 + (wx - scroll) / z
        sy = HORIZON + 440 / z + (noise(i * 31 + j * 91) - 0.5) * 26 / z
        return (sx, sy)

    for j in range(len(rows) - 1):
        z = rows[j]
        first = int((scroll - W / 2 * z) // 150) - 1
        last = int((scroll + W / 2 * z) // 150) + 2
        width = max(1, int(round(3.6 / z)))
        dark = "#4a1a14" if z < 4 else "#7a3820"
        lit = "#e6a060" if z < 4 else "#d99050"
        for i in range(first, last):
            a, b, c = node(i, j), node(i + 1, j), node(i, j + 1)
            mid = ((a[0] + c[0]) / 2 + (noise(i * 7 + j) - 0.5) * 30 / z, (a[1] + c[1]) / 2)
            for path in ((a, mid, c), (a, b)):
                if path[-1] is b and noise(i * 3 + j * 5) < 0.3:
                    continue
                d.line([(x, y + width) for x, y in path], fill=rgb(lit), width=1)
                d.line(path, fill=rgb(dark), width=width)


def dust(img, t, n=90, strength=1.0):
    d = ImageDraw.Draw(img)
    for i in range(n):
        speed = 90 + noise(i + 5) * 220
        x = (noise(i) * (W + 80) + t * speed) % (W + 80) - 40
        y = HORIZON - 30 + noise(i + 31) * (H - HORIZON) + math.sin(t * 3 + i) * 9
        length = 3 + noise(i + 2) * 12
        d.line([x, y, x + length, y - 1], fill=rgb("#ffd9a0", int(150 * strength)), width=1 if i % 5 else 2)


def landscape(t, scroll=0.0):
    img = _sky().copy()
    sun(img, t)
    _ridge(img, scroll * 0.08, HORIZON + 2, 118, "#a8483c", "#e8805a", 3)
    _ridge(img, scroll * 0.18, HORIZON + 6, 78, "#7c2c2e", "#c85a3c", 11)
    glow(img, W / 2, HORIZON + 8, 320, "#ffcf7a", 0.42)
    ImageDraw.Draw(img).rectangle([0, HORIZON + 4, W, H], fill=rgb("#b4602c"))
    ground = gradient(W, H - HORIZON - 4, [(0, "#e3a055"), (0.3, "#c4702f"), (0.72, "#8c4022"), (1, "#4c2016")], step=7)
    img.paste(ground, (0, HORIZON + 4))
    _cracks(img, scroll)
    for i in range(14):   # pebbles
        z = 1.1 + noise(i + 70) * 5
        x = (noise(i + 40) * 1400 - scroll / z) % (W + 120) - 60
        y = HORIZON + 440 / z - 8
        flat(img, Shape().oval(x, y + 3 / z, 26 / z, 8 / z), "#3a140e", 0.5)
        flat(img, Shape().oval(x, y, 17 / z, 11 / z), "#8a4a30")
        flat(img, Shape().oval(x - 4 / z, y - 3 / z, 9 / z, 5 / z), "#c87a4a")
    return img
