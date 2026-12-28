"""Pixel canvas helpers: colour, easing, volumetric shading, lights, camera.

Everything is drawn at the native pixel-art size (540x960) and scaled up 2x
with nearest-neighbour by ffmpeg, so one drawn pixel is a 2x2 block on screen.
"""
import math

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

W, H = 540, 960
SCALE = 2

LIGHT = (-0.45, -0.65, 0.62)   # from the upper left


# ------------------------------------------------------------------ numbers
def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def lerp(a, b, t):
    return a + (b - a) * t


def smooth(a, b, x):
    t = clamp((x - a) / (b - a))
    return t * t * (3 - 2 * t)


def ease_out(t):
    return 1 - (1 - clamp(t)) ** 3


def ease_in(t):
    return clamp(t) ** 2


def pulse(t, at, rise=0.08, fall=0.6):
    """0..1 envelope that jumps at `at` and dies away."""
    if t < at - rise:
        return 0.0
    if t < at:
        return (t - at + rise) / rise
    return math.exp(-(t - at) / fall * 3)


def noise(i):
    x = math.sin(i * 127.1 + 311.7) * 43758.5453
    return x - math.floor(x)


def keys(t, frames):
    """Smoothly interpolate tuples between [(time, values), ...] keyframes."""
    if t <= frames[0][0]:
        return frames[0][1]
    for (t0, a), (t1, b) in zip(frames, frames[1:]):
        if t <= t1:
            k = smooth(t0, t1, t)
            return tuple(lerp(x, y, k) for x, y in zip(a, b))
    return frames[-1][1]


# ------------------------------------------------------------------ colour
def rgb(h, a=255):
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), a)


def mix(c1, c2, t):
    return tuple(int(lerp(x, y, t)) for x, y in zip(c1, c2))


_BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16 - 0.5


def bayer(h, w, ox=0, oy=0):
    reps = (h // 4 + 2, w // 4 + 2)
    return np.tile(_BAYER, reps)[oy % 4:oy % 4 + h, ox % 4:ox % 4 + w]


def gradient(w, h, stops, step=6):
    """Dithered vertical gradient. stops = [(0..1, '#rrggbb'), ...]."""
    pos = [p for p, _ in stops]
    cols = np.array([rgb(c)[:3] for _, c in stops], float)
    ys = np.linspace(0, 1, h)
    col = np.stack([np.interp(ys, pos, cols[:, i]) for i in range(3)], -1)
    arr = np.repeat(col[:, None, :], w, axis=1)
    arr = np.floor(arr / step + bayer(h, w)[..., None] + 0.5) * step
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")


def layer(w=W, h=H):
    return Image.new("RGBA", (w, h), (0, 0, 0, 0))


# ------------------------------------------------------------------ shapes
def spline(points, n=8, closed=True):
    """Catmull-Rom through the control points: smooth organic outlines."""
    p = list(points)
    if closed:
        p = [p[-1]] + p + [p[0], p[1]]
    else:
        p = [p[0]] + p + [p[-1]]
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        for j in range(n):
            t = j / n
            t2, t3 = t * t, t * t * t
            out.append(tuple(
                0.5 * (2 * p1[k] + (-p0[k] + p2[k]) * t + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2
                       + (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3)
                for k in (0, 1)))
    if not closed:
        out.append(tuple(points[-1]))
    return out


class Shape:
    """A union (and subtraction) of primitives, rasterised to one mask."""

    def __init__(self):
        self.ops = []   # (kind, points, width, fill)

    def poly(self, pts, fill=255):
        self.ops.append(("poly", [tuple(p) for p in pts], 0, fill))
        return self

    def oval(self, cx, cy, rx, ry=None, fill=255):
        ry = rx if ry is None else ry
        self.ops.append(("oval", [(cx - rx, cy - ry), (cx + rx, cy + ry)], 0, fill))
        return self

    def line(self, pts, width, fill=255):
        self.ops.append(("line", [tuple(p) for p in pts], max(1, int(round(width))), fill))
        return self

    def cut_oval(self, cx, cy, rx, ry=None):
        return self.oval(cx, cy, rx, ry, fill=0)

    def cut_line(self, pts, width):
        return self.line(pts, width, fill=0)

    def cut_poly(self, pts):
        return self.poly(pts, fill=0)

    def mask(self, w, h, margin):
        """Return (bool mask, x0, y0); the box may reach `margin` off-canvas."""
        xs, ys = [], []
        for _, pts, width, fill in self.ops:
            if fill:
                pad = width / 2 + 1
                xs += [min(p[0] for p in pts) - pad, max(p[0] for p in pts) + pad]
                ys += [min(p[1] for p in pts) - pad, max(p[1] for p in pts) + pad]
        if not xs:
            return None, 0, 0
        x0 = max(-margin, int(math.floor(min(xs))) - 1)
        y0 = max(-margin, int(math.floor(min(ys))) - 1)
        x1 = min(w + margin, int(math.ceil(max(xs))) + 2)
        y1 = min(h + margin, int(math.ceil(max(ys))) + 2)
        if x1 <= max(x0, 0) or y1 <= max(y0, 0) or x0 >= w or y0 >= h:
            return None, 0, 0
        m = Image.new("L", (x1 - x0, y1 - y0), 0)
        d = ImageDraw.Draw(m)
        for kind, pts, width, fill in self.ops:
            q = [(x - x0, y - y0) for x, y in pts]
            if kind == "poly":
                d.polygon(q, fill=fill)
            elif kind == "oval":
                d.ellipse([q[0], q[1]], fill=fill)
            else:
                d.line(q, fill=fill, width=width, joint="curve")
                r = (width - 1) / 2
                if r >= 1:
                    for x, y in (q[0], q[-1]):
                        d.ellipse([x - r, y - r, x + r, y + r], fill=fill)
        return np.asarray(m) > 127, x0, y0


def shade(mask, ramp, radius=6.0, light=LIGHT, outline=True, dither=0.6, ambient=0.22, offset=(0, 0)):
    """Light a flat mask as if it were rounded, then quantise to the ramp."""
    pad = np.pad(mask, 1)
    dist = ndimage.distance_transform_edt(pad)[1:-1, 1:-1]
    t = np.clip(dist / max(radius, 1.0), 0, 1)
    height = np.sqrt(1 - (1 - t) ** 2) * radius
    gy, gx = np.gradient(height) if min(mask.shape) > 1 else (height * 0, height * 0)
    nz = 1.0 / np.sqrt(gx * gx + gy * gy + 1)
    lx, ly, lz = light
    lum = np.clip((-gx * lx - gy * ly + lz) * nz, 0, 1)
    lum = ambient + (1 - ambient) * lum
    cols = np.array([rgb(c)[:3] for c in ramp], np.uint8)
    h, w = mask.shape
    idx = np.floor(lum * (len(ramp) - 1) + 0.5 + bayer(h, w, offset[0], offset[1]) * dither)
    idx = np.clip(idx, 0, len(ramp) - 1).astype(int)
    out = np.zeros((h, w, 4), np.uint8)
    out[..., :3] = cols[idx]
    out[..., 3] = mask * 255
    if outline:
        edge = mask & (dist <= 1.0)
        out[edge, :3] = (cols[0] * 0.55).astype(np.uint8)
    return out


def paste(dst, sprite, x, y):
    """alpha_composite that accepts negative or overflowing positions."""
    x, y = int(round(x)), int(round(y))
    sx, sy = max(0, -x), max(0, -y)
    ex, ey = min(sprite.width, dst.width - x), min(sprite.height, dst.height - y)
    if ex > sx and ey > sy:
        dst.alpha_composite(sprite, (x + sx, y + sy), (sx, sy, ex, ey))


def volume(dst, shape, ramp, radius=6.0, alpha=1.0, **kw):
    """Rasterise a Shape, shade it and composite it onto dst."""
    if alpha <= 0.01:
        return
    mask, x0, y0 = shape.mask(dst.width, dst.height, int(radius) + 3)
    if mask is None or not mask.any():
        return
    spr = shade(mask, ramp, radius, offset=(x0, y0), **kw)
    if alpha < 1:
        spr[..., 3] = (spr[..., 3] * alpha).astype(np.uint8)
    paste(dst, Image.fromarray(spr, "RGBA"), x0, y0)


def flat(dst, shape, color, alpha=1.0):
    """Unshaded translucent fill."""
    mask, x0, y0 = shape.mask(dst.width, dst.height, 2)
    if mask is None or alpha <= 0.01:
        return
    c = rgb(color) if isinstance(color, str) else color
    spr = np.zeros(mask.shape + (4,), np.uint8)
    spr[..., :3] = c[:3]
    spr[..., 3] = (mask * c[3] * alpha).astype(np.uint8)
    paste(dst, Image.fromarray(spr, "RGBA"), x0, y0)


def poly(dst, pts, color):
    """Opaque or translucent polygon drawn straight onto dst."""
    c = rgb(color) if isinstance(color, str) else color
    if c[3] >= 255:
        ImageDraw.Draw(dst).polygon(pts, fill=c)
    else:
        flat(dst, Shape().poly(pts), c)


def rect(dst, x0, y0, x1, y1, color):
    poly(dst, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], color)


def line(dst, pts, color, width=1, alpha=1.0):
    c = rgb(color) if isinstance(color, str) else color
    if alpha >= 1 and c[3] >= 255:
        ImageDraw.Draw(dst).line([tuple(p) for p in pts], fill=c, width=max(1, int(round(width))), joint="curve")
    else:
        flat(dst, Shape().line(pts, width), c, alpha)


# ------------------------------------------------------------------ light
def glow(dst, x, y, r, color, strength=1.0, bands=10):
    """Additive radial light, posterised with dithering to stay pixel-like."""
    if r < 1 or strength <= 0.01:
        return
    x0, y0 = max(0, int(x - r)), max(0, int(y - r))
    x1, y1 = min(dst.width, int(x + r) + 1), min(dst.height, int(y + r) + 1)
    if x1 <= x0 or y1 <= y0:
        return
    region = np.array(dst.crop((x0, y0, x1, y1)), np.float32)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    f = np.clip(1 - np.hypot(xx - x, yy - y) / r, 0, 1) ** 2
    f = np.floor(f * bands + bayer(y1 - y0, x1 - x0, x0, y0) + 0.5) / bands
    c = np.array(rgb(color)[:3], np.float32)
    add = f[..., None] * c * strength
    alpha = region[..., 3:4]
    region[..., :3] = np.clip(region[..., :3] + add, 0, 255)
    region[..., 3:4] = np.maximum(alpha, np.clip(add.max(-1, keepdims=True), 0, 255))
    dst.paste(Image.fromarray(region.astype(np.uint8), "RGBA"), (x0, y0))


def tint(dst, color, a):
    """Blend the whole frame towards one colour (flashes and fades)."""
    if a <= 0.004:
        return dst
    over = Image.new("RGBA", dst.size, rgb(color, int(255 * clamp(a))))
    dst.alpha_composite(over)
    return dst


_VIG = {}


def vignette(dst, strength=0.45):
    key = (dst.size, strength)
    if key not in _VIG:
        w, h = dst.size
        yy, xx = np.mgrid[0:h, 0:w]
        d = np.hypot((xx - w / 2) / (w * 0.75), (yy - h / 2) / (h * 0.68))
        a = np.clip((d - 0.45) * 1.4, 0, 1) * strength * 255
        a = np.clip(np.floor(a / 14 + bayer(h, w) + 0.5) * 14, 0, 255)
        v = np.zeros((h, w, 4), np.uint8)
        v[..., 3] = a.astype(np.uint8)
        _VIG[key] = Image.fromarray(v, "RGBA")
    dst.alpha_composite(_VIG[key])
    return dst


def shake(img, t, amount):
    if amount < 0.5:
        return img
    dx = int(round((noise(int(t * 30)) - 0.5) * 2 * amount))
    dy = int(round((noise(int(t * 30) + 99) - 0.5) * 2 * amount))
    out = Image.new("RGBA", img.size, (0, 0, 0, 255))
    out.paste(img, (dx, dy))
    return out


# ------------------------------------------------------------------ camera
class Cam:
    """Maps body/world coordinates to the screen."""

    def __init__(self, cx, cy, zoom=1.0, sx=W / 2, sy=H / 2):
        self.cx, self.cy, self.zoom, self.sx, self.sy = cx, cy, zoom, sx, sy

    def p(self, x, y):
        return (self.sx + (x - self.cx) * self.zoom, self.sy + (y - self.cy) * self.zoom)

    def pts(self, pts):
        return [self.p(*q) for q in pts]

    def s(self, v):
        return v * self.zoom
