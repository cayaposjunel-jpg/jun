"""A see-through body that can be turned about its vertical axis.

Points are (x, y, z) in the anatomy module's body space, measured from the
body's midline (x) and depth centre (z, positive towards the viewer at rest).
"""
import math

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .core import H, W, Shape, bayer, flat, glow, noise, paste, rgb, spline, volume

# (y, half width, half depth) down the head, neck and trunk
TRUNK = [(40, 6, 8), (50, 28, 32), (68, 39, 43), (92, 42, 45), (116, 34, 38), (136, 20, 22), (156, 22, 22),
         (168, 62, 30), (182, 78, 37), (214, 66, 42), (252, 56, 40), (300, 46, 31), (336, 42, 29), (380, 52, 36),
         (412, 54, 38), (436, 34, 28)]
ARM = [(66, 180, 0, 27), (80, 232, 0, 23), (92, 300, 0, 19), (104, 352, 3, 16), (110, 405, 6, 11), (114, 446, 8, 13)]
LEG = [(27, 404, 0, 44), (30, 480, 0, 36), (28, 556, 0, 24), (28, 610, -3, 25), (24, 704, 0, 13), (30, 738, 22, 15)]

BRAIN = ["#3c0f22", "#7c2a44", "#b4506a", "#dc8290", "#f8bcb8"]
LUNG = ["#4a2040", "#80385c", "#b75a76", "#de8593", "#f6b6b4"]
HEART = ["#380510", "#720c1e", "#ad1a2c", "#dd3b41", "#ff8a74"]
LIVER = ["#2a0c10", "#4e1a1a", "#7a2b22", "#a3432c", "#c97046"]
KIDNEY = ["#2c0c10", "#57171c", "#86282a", "#ae443c", "#d27458"]
STOMACH = ["#4a2418", "#844430", "#b86a4c", "#dc936c", "#f4c29a"]
GUT = ["#4a2630", "#80424a", "#b06468", "#d68e88", "#f2bdae"]

# name, centre, (half width, half height, half depth), colours
ORGANS = [("lung", (-27, 236, -4), (22, 48, 22), LUNG), ("lung", (27, 236, -4), (21, 46, 22), LUNG),
          ("heart", (9, 254, 16), (19, 21, 16), HEART), ("liver", (-18, 306, 8), (34, 19, 25), LIVER),
          ("stomach", (20, 312, 9), (17, 20, 15), STOMACH), ("kidney", (-23, 332, -17), (10, 18, 9), KIDNEY),
          ("kidney", (23, 332, -17), (10, 18, 9), KIDNEY), ("gut", (0, 372, 8), (34, 33, 21), GUT),
          ("brain", (0, 78, -2), (31, 28, 37), BRAIN)]


def _nerve_paths():
    cord = [(0, y, -14) for y in (100, 140, 200, 260, 320, 380)]
    paths = [cord]
    for s in (-1, 1):
        paths.append([(0, 160, -12), (s * 34, 180, -6), (s * 68, 190, 0), (s * 82, 240, 0), (s * 93, 300, 0),
                      (s * 105, 356, 4), (s * 112, 410, 7), (s * 115, 444, 9)])
        paths.append([(0, 380, -14), (s * 18, 404, -10), (s * 28, 440, -6), (s * 30, 510, -2), (s * 28, 560, -4),
                      (s * 27, 630, -6), (s * 24, 700, -2), (s * 29, 736, 18)])
        for i in range(7):
            y = 190 + i * 21
            paths.append([(0, y, -14), (s * 30, y + 4, -18), (s * 46, y + 12, 0), (s * 32, y + 22, 24), (s * 10, y + 26, 30)])
    return paths


NERVES = _nerve_paths()


class Turn:
    def __init__(self, angle, scale, cx=W / 2, cy=H / 2, mid=390):
        self.c, self.s = math.cos(angle), math.sin(angle)
        self.scale, self.cx, self.cy, self.mid = scale, cx, cy, mid

    def p(self, x, y, z=0.0):
        return (self.cx + (x * self.c + z * self.s) * self.scale, self.cy + (y - self.mid) * self.scale)

    def depth(self, x, z):
        return z * self.c - x * self.s

    def breadth(self, a, b):
        return math.hypot(a * self.c, b * self.s) * self.scale


def _glass(img, shape, alpha, fill, edge_color):
    """Translucent flesh with a bright outline."""
    mask, x0, y0 = shape.mask(img.width, img.height, 6)
    if mask is None or alpha <= 0.02:
        return
    dist = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    edge = mask & (dist <= 1.8)
    soft = np.clip(1 - dist / 24, 0, 1) * mask
    a = np.floor((mask * 52 + soft * 118) / 16 + bayer(*mask.shape, x0, y0) + 0.5) * 16
    out = np.zeros(mask.shape + (4,), np.uint8)
    out[..., :3] = rgb(fill)[:3]
    out[..., 3] = np.clip(a * alpha, 0, 255)
    out[edge, :3] = rgb(edge_color)[:3]
    out[edge, 3] = int(235 * alpha)
    paste(img, Image.fromarray(out, "RGBA"), x0, y0)


def skin(img, view, alpha, fill="#4a1c5c", edge="#ff9a6a"):
    shape = Shape()
    left = [(view.cx - view.breadth(a, b), view.p(0, y)[1]) for y, a, b in TRUNK]
    right = [(view.cx + view.breadth(a, b), view.p(0, y)[1]) for y, a, b in TRUNK]
    shape.poly(spline(right + left[::-1], 5))
    for s in (-1, 1):
        for limb in (ARM, LEG):
            for (x0, y0, z0, w0), (x1, y1, z1, w1) in zip(limb, limb[1:]):
                a, b = view.p(s * x0, y0, z0), view.p(s * x1, y1, z1)
                width = (w0 + w1) / 2 * view.scale
                shape.line([a, b], width).oval(a[0], a[1], width / 2).oval(b[0], b[1], width / 2)
    _glass(img, shape, alpha, fill, edge)


def nerves(img, view, t, alpha):
    if alpha <= 0.02:
        return
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    paths = [spline([view.p(*q) for q in path], 6, closed=False) for path in NERVES]
    for i, path in enumerate(paths):
        d.line(path, fill=rgb("#1668ff", 140), width=8 if i == 0 else 4, joint="curve")
        d.line(path, fill=rgb("#8ceaff"), width=3 if i == 0 else 1, joint="curve")
    over.putalpha(over.getchannel("A").point(lambda v: int(v * alpha)))
    img.alpha_composite(over)
    for i, path in enumerate(paths):
        x, y = path[int(((t * 0.6 + noise(i)) % 1.0) * (len(path) - 1))]
        glow(img, x, y, 13, "#d0fbff", alpha)


def organs(img, view, beat, alpha):
    """Painted back to front so the turn reads correctly."""
    if alpha <= 0.02:
        return
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    for name, (x, y, z), (a, h, b), ramp in sorted(ORGANS, key=lambda o: view.depth(o[1][0], o[1][2])):
        px, py = view.p(x, y, z)
        rx, ry = view.breadth(a, b), h * view.scale
        if name == "heart":
            rx, ry = rx * (1 + 0.14 * beat), ry * (1 + 0.14 * beat)
            glow(over, px, py, rx * 3, "#ff3020", 0.4 + 0.5 * beat)
        if name == "gut":
            frame = [(px - rx, py + ry), (px - rx * 1.05, py - ry * 0.7), (px, py - ry), (px + rx * 1.05, py - ry * 0.7),
                     (px + rx * 0.9, py + ry * 0.7), (px + rx * 0.1, py + ry)]
            volume(over, Shape().line(spline(frame, 8, closed=False), 11 * view.scale), STOMACH, 8)
            coil = []
            for k in range(29):
                sweep = math.sin(k * math.pi / 3.6) * rx * 0.66
                coil.append((px + sweep, py - ry * 0.6 + k * ry * 0.046 + math.sin(k * 2.4) * 4))
            volume(over, Shape().line(spline(coil, 6, closed=False), 9 * view.scale), ramp, 6)
            continue
        if name == "lung":
            shape = Shape().poly(spline([(px - rx * 0.3, py - ry), (px + rx * 0.5, py - ry * 0.7), (px + rx, py + ry * 0.3),
                                         (px + rx * 0.8, py + ry), (px, py + ry * 0.75), (px - rx * 0.9, py + ry * 0.95),
                                         (px - rx * 0.85, py - ry * 0.2)], 6))
        elif name == "liver":
            shape = Shape().poly(spline([(px - rx, py - ry * 0.5), (px, py - ry), (px + rx, py - ry * 0.2),
                                         (px + rx * 0.2, py + ry * 0.3), (px - rx * 0.6, py + ry), (px - rx, py + ry * 0.4)], 6))
        else:
            shape = Shape().oval(px, py, rx, ry)
        volume(over, shape, ramp, max(4, min(rx, ry) * 0.8))
        d = ImageDraw.Draw(over)
        if name == "brain":
            for k in range(11):
                u = px - rx * 0.75 + noise(k) * rx * 1.5
                v = py - ry * 0.7 + noise(k + 20) * ry * 1.3
                d.line(spline([(u - 9, v), (u - 2, v - 7), (u + 3, v + 5), (u + 10, v - 2)], 5, closed=False),
                       fill=rgb(ramp[1]), width=3)
    if alpha < 1:
        over.putalpha(over.getchannel("A").point(lambda v: int(v * alpha)))
    img.alpha_composite(over)


def halo(img, view, t, alpha):
    """Embers circling the body, passing behind and in front of it."""
    d = ImageDraw.Draw(img)
    for i in range(70):
        a = noise(i) * 2 * math.pi + t * (0.35 + noise(i + 5) * 0.4)
        r = 120 + noise(i + 11) * 60
        x, z = math.cos(a) * r, math.sin(a) * r
        px, py = view.p(x * view.c - z * view.s, 80 + noise(i + 23) * 640, x * view.s + z * view.c)
        s = 2 if z > 0 else 1
        d.rectangle([px, py, px + s, py + s], fill=rgb("#ff8a40", int(255 * alpha * (1 if z > 0 else 0.5))))
    flat(img, Shape().oval(view.cx, view.p(0, 750)[1], 130, 22), "#ff5a20", 0.18 * alpha)
