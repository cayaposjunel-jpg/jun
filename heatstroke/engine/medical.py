"""Shared dressing for the inside-the-body scenes."""
import math
from functools import lru_cache

from PIL import ImageDraw

from .core import H, W, glow, gradient, noise, rgb


@lru_cache(maxsize=4)
def _base(top, mid, bottom):
    img = gradient(W, H, [(0, top), (0.45, mid), (1, bottom)], step=5)
    d = ImageDraw.Draw(img)
    for x in range(0, W, 24):
        d.line([x, 0, x, H], fill=rgb("#123062"), width=1)
    for y in range(0, H, 24):
        d.line([0, y, W, y], fill=rgb("#123062"), width=1)
    return img


def background(t, top="#04081a", mid="#0c1c42", bottom="#060a1e"):
    img = _base(top, mid, bottom).copy()
    glow(img, 180, 290, 300, "#12366e", 0.55)
    d = ImageDraw.Draw(img)
    for i in range(70):   # drifting motes
        x = int((noise(i) * W + math.sin(t * 0.7 + i) * 8) % W)
        y = int((noise(i + 50) * H - t * (4 + noise(i + 9) * 12)) % H)
        c = "#2f6fb8" if i % 3 else "#6fc8f0"
        s = 1 if i % 7 else 2
        d.rectangle([x, y, x + s - 1, y + s - 1], fill=rgb(c))
    y = (t * 90) % (H + 80) - 40   # scanner sweep
    for k, a in enumerate((70, 40, 22, 10)):
        d.line([0, y - k * 3, W, y - k * 3], fill=(60, 170, 255, a))
    return img


def ecg(dst, x0, y, width, t, bps, beat0, color="#4dff9a", amp=22):
    """A scrolling heart-monitor trace: a spike reaches the right edge at beat0, then bps times a second."""
    d = ImageDraw.Draw(dst)
    pts = []
    for i in range(width):
        u = ((i - (width - 1)) / 90.0 + (t - beat0) * bps + 0.28) % 1.0
        v = 0.0
        if 0.10 < u < 0.18:
            v = 0.16 * math.sin((u - 0.10) / 0.08 * math.pi)
        elif 0.24 < u < 0.27:
            v = -0.18
        elif 0.27 <= u < 0.31:
            v = 1.0
        elif 0.31 <= u < 0.35:
            v = -0.32
        elif 0.48 < u < 0.64:
            v = 0.24 * math.sin((u - 0.48) / 0.16 * math.pi)
        pts.append((x0 + i, y - v * amp))
    d.line(pts, fill=rgb(color), width=2)
    glow(dst, pts[-1][0], pts[-1][1], 10, color, 0.9)


def warning(dst, x, y, s=12, on=True):
    d = ImageDraw.Draw(dst)
    col = "#ff3b30" if on else "#7a1c18"
    d.polygon([(x, y - s), (x + s, y + s * 0.8), (x - s, y + s * 0.8)], fill=rgb(col), outline=rgb("#ffffff"))
    d.rectangle([x - 1, y - s * 0.45, x + 1, y + s * 0.2], fill=rgb("#ffffff"))
    d.rectangle([x - 1, y + s * 0.4, x + 1, y + s * 0.6], fill=rgb("#ffffff"))
    if on:
        glow(dst, x, y, s * 2.6, "#ff2a20", 0.5)


def arrow(dst, a, b, color="#ffd23f", width=4, head=9):
    d = ImageDraw.Draw(dst)
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    base = (b[0] - math.cos(ang) * head, b[1] - math.sin(ang) * head)
    tri = [b, (base[0] - math.sin(ang) * head * 0.7, base[1] + math.cos(ang) * head * 0.7),
           (base[0] + math.sin(ang) * head * 0.7, base[1] - math.cos(ang) * head * 0.7)]
    d.line([a, base], fill=rgb("#05060f"), width=width + 3)
    d.polygon(tri, fill=rgb(color), outline=rgb("#05060f"))
    d.line([a, base], fill=rgb(color), width=width)
