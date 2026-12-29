"""Small pixel-art drawing kit (numpy + Pillow) used by the volcano scenes.

Every image is a float32 array of shape (height, width, 3) in the 0..255 range.
The base canvas is 360x640 and is scaled up with nearest-neighbour by ffmpeg.
"""
import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

W, H = 360, 640
TEX = 512  # size of the tileable noise textures


def c(hexcode):
    """'#rrggbb' -> float32 colour."""
    h = hexcode.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


def smooth(a, b, x):
    """Smoothstep of x between a and b, clamped to 0..1."""
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


# ------------------------------------------------------------------ noise
def _tile_noise(cells, seed):
    g = np.random.default_rng(seed).random((cells, cells))
    p = np.arange(TEX) * cells / TEX
    i = p.astype(int)
    f = p - i
    f = f * f * (3 - 2 * f)
    j = (i + 1) % cells
    top = g[i][:, i] * (1 - f) + g[i][:, j] * f
    bot = g[j][:, i] * (1 - f) + g[j][:, j] * f
    return top * (1 - f[:, None]) + bot * f[:, None]


@lru_cache(maxsize=32)
def fbm(seed, base=8, octaves=4):
    """Tileable fractal noise, normalised to 0..1."""
    out = np.zeros((TEX, TEX))
    amp = 1.0
    for o in range(octaves):
        out += amp * _tile_noise(base * 2 ** o, seed * 31 + o)
        amp *= 0.55
    out -= out.min()
    return (out / out.max()).astype(np.float32)


def sample(tex, x, y):
    return tex[np.asarray(y).astype(np.int32) % TEX, np.asarray(x).astype(np.int32) % TEX]


@lru_cache(maxsize=8)
def grid(w=W, h=H):
    yy, xx = np.mgrid[0:h, 0:w]
    return xx.astype(np.float32), yy.astype(np.float32)


# ------------------------------------------------------------------ fills
def palette(stops, n=256):
    """Lookup table from [(position 0..1, '#hex'), ...]."""
    pos = [p for p, _ in stops]
    cols = np.array([c(h) for _, h in stops])
    x = np.linspace(0, 1, n)
    return np.stack([np.interp(x, pos, cols[:, k]) for k in range(3)], 1).astype(np.float32)


def apply_palette(lut, v):
    return lut[np.clip(v * (len(lut) - 1), 0, len(lut) - 1).astype(np.int32)]


BAYER = ((np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16
         - 0.5).astype(np.float32)


def bayer(w=W, h=H):
    return np.tile(BAYER, (h // 4 + 1, w // 4 + 1))[:h, :w]


def vgrad(stops, w=W, h=H, bands=40):
    """Dithered vertical gradient."""
    lut = palette(stops)
    v = np.linspace(0, 1, h, dtype=np.float32)[:, None] + bayer(w, h) / bands
    v = np.round(v * bands) / bands
    return apply_palette(lut, v).copy()


def blend(img, mask, color, alpha=1.0):
    if alpha >= 1.0:
        img[mask] = color
    else:
        img[mask] = img[mask] * (1 - alpha) + color * alpha


def poly_mask(polys, w=W, h=H):
    m = Image.new("1", (w, h))
    d = ImageDraw.Draw(m)
    for p in polys:
        d.polygon([(float(x), float(y)) for x, y in p], fill=1)
    return np.array(m, bool)


def line_mask(lines, width=1, w=W, h=H):
    m = Image.new("1", (w, h))
    d = ImageDraw.Draw(m)
    for p in lines:
        if len(p) > 1:
            d.line([(float(x), float(y)) for x, y in p], fill=1, width=width)
    return np.array(m, bool)


def poly(img, pts, color, alpha=1.0):
    blend(img, poly_mask([pts], img.shape[1], img.shape[0]), color, alpha)


def line(img, pts, color, width=1, alpha=1.0):
    blend(img, line_mask([pts], width, img.shape[1], img.shape[0]), color, alpha)


def _region(img, x, y, r):
    h, w = img.shape[:2]
    x0, x1 = max(0, int(x - r)), min(w, int(x + r) + 2)
    y0, y1 = max(0, int(y - r)), min(h, int(y + r) + 2)
    if x0 >= x1 or y0 >= y1:
        return None
    xx = np.arange(x0, x1, dtype=np.float32) - x
    yy = np.arange(y0, y1, dtype=np.float32)[:, None] - y
    return (slice(y0, y1), slice(x0, x1)), xx, yy


def disk(img, x, y, r, color, alpha=1.0):
    reg = _region(img, x, y, r)
    if reg is None:
        return
    sl, xx, yy = reg
    blend(img[sl], xx * xx + yy * yy <= r * r, color, alpha)


def ellipse(img, x, y, rx, ry, color, alpha=1.0):
    reg = _region(img, x, y, max(rx, ry))
    if reg is None:
        return
    sl, xx, yy = reg
    blend(img[sl], (xx / rx) ** 2 + (yy / ry) ** 2 <= 1, color, alpha)


def glow(img, x, y, r, color, strength=1.0):
    reg = _region(img, x, y, r)
    if reg is None:
        return
    sl, xx, yy = reg
    a = np.clip(1 - np.sqrt(xx * xx + yy * yy) / r, 0, 1) ** 2 * strength
    img[sl] += a[..., None] * color


def puff(img, x, y, r, dark, lit, light=(0.0, 1.0), alpha=1.0, seed=0):
    """A lumpy, cel-shaded smoke / cloud / ash ball lit from direction `light`."""
    if r < 1:
        disk(img, x, y, 1, dark, alpha)
        return
    reg = _region(img, x, y, r * 1.25)
    if reg is None:
        return
    sl, xx, yy = reg
    tex = fbm(3, 16, 3)
    rough = sample(tex, xx * 90 / r + seed * 37, yy * 90 / r + seed * 91) - 0.5
    d = np.sqrt(xx * xx + yy * yy) / r + rough * 0.55
    m = d <= 1
    shade = np.clip(0.45 + 0.75 * (xx * light[0] + yy * light[1]) / r + rough * 0.9, 0, 1)
    shade = np.round(shade * 4) / 4
    col = dark + (lit - dark) * shade[..., None]
    sub = img[sl]
    a = alpha * np.where(d > 0.82, 0.65, 1.0)[m][:, None]
    sub[m] = sub[m] * (1 - a) + col[m] * a


def dots(img, xs, ys, color, size=1):
    """Many small square particles at once."""
    h, w = img.shape[:2]
    xs = np.asarray(xs).astype(np.int32)
    ys = np.asarray(ys).astype(np.int32)
    for dx in range(size):
        for dy in range(size):
            x, y = xs + dx, ys + dy
            m = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            img[y[m], x[m]] = color


# ------------------------------------------------------------------ camera
def camera(img, zoom=1.0, cx=None, cy=None, w=W, h=H):
    """Nearest-neighbour crop/zoom of a (possibly larger) world image."""
    ih, iw = img.shape[:2]
    cx = iw / 2 if cx is None else cx
    cy = ih / 2 if cy is None else cy
    half_w, half_h = w / 2 / zoom, h / 2 / zoom
    cx = min(max(cx, half_w), iw - half_w) if iw >= 2 * half_w else iw / 2
    cy = min(max(cy, half_h), ih - half_h) if ih >= 2 * half_h else ih / 2
    xs = np.clip((np.arange(w) - w / 2 + 0.5) / zoom + cx, 0, iw - 1).astype(np.int32)
    ys = np.clip((np.arange(h) - h / 2 + 0.5) / zoom + cy, 0, ih - 1).astype(np.int32)
    return img[ys[:, None], xs[None, :]]


def push(top, bottom, k):
    """Camera move: `top` leaves upward while `bottom` comes in from below.

    k=0 gives exactly `top` and k=1 exactly `bottom`; in between they share a
    dithered band that opens and closes again, so there is no hard seam.
    """
    over = 110 * math.sin(math.pi * min(1.0, max(0.0, k)))  # shared rows
    off = k * (H - over)
    rows = np.arange(H, dtype=np.float32)
    mix = np.clip((rows - (H - over - off) + 0.5) / max(over, 1e-3), 0, 1)
    a = top[np.clip(rows + off, 0, H - 1).astype(int)]
    b = bottom[np.clip(rows - (H - over - off), 0, H - 1).astype(int)]
    return np.where((mix[:, None] > 0.5 + bayer())[..., None], b, a)


def shake(img, t, amount):
    if amount <= 0.05:
        return img
    dx = int(round(math.sin(t * 71.0) * amount + math.sin(t * 43.0) * amount * 0.5))
    dy = int(round(math.sin(t * 59.0) * amount))
    xs = np.clip(np.arange(img.shape[1]) + dx, 0, img.shape[1] - 1)
    ys = np.clip(np.arange(img.shape[0]) + dy, 0, img.shape[0] - 1)
    return img[ys[:, None], xs[None, :]]


# ------------------------------------------------------------------ text
_GLYPHS = """
A .###. #...# #...# ##### #...# #...# #...#
B ####. #...# #...# ####. #...# #...# ####.
C .###. #...# #.... #.... #.... #...# .###.
D ####. #...# #...# #...# #...# #...# ####.
E ##### #.... #.... ####. #.... #.... #####
F ##### #.... #.... ####. #.... #.... #....
G .###. #...# #.... #.### #...# #...# .####
H #...# #...# #...# ##### #...# #...# #...#
I ##### ..#.. ..#.. ..#.. ..#.. ..#.. #####
J ..### ...#. ...#. ...#. ...#. #..#. .##..
K #...# #..#. #.#.. ##... #.#.. #..#. #...#
L #.... #.... #.... #.... #.... #.... #####
M #...# ##.## #.#.# #.#.# #...# #...# #...#
N #...# ##..# #.#.# #..## #...# #...# #...#
O .###. #...# #...# #...# #...# #...# .###.
P ####. #...# #...# ####. #.... #.... #....
Q .###. #...# #...# #...# #.#.# #..#. .##.#
R ####. #...# #...# ####. #.#.. #..#. #...#
S .#### #.... #.... .###. ....# ....# ####.
T ##### ..#.. ..#.. ..#.. ..#.. ..#.. ..#..
U #...# #...# #...# #...# #...# #...# .###.
V #...# #...# #...# #...# #...# .#.#. ..#..
W #...# #...# #...# #.#.# #.#.# ##.## #...#
X #...# #...# .#.#. ..#.. .#.#. #...# #...#
Y #...# #...# .#.#. ..#.. ..#.. ..#.. ..#..
Z ##### ....# ...#. ..#.. .#... #.... #####
0 .###. #...# #..## #.#.# ##..# #...# .###.
1 ..#.. .##.. ..#.. ..#.. ..#.. ..#.. .###.
2 .###. #...# ....# ...#. ..#.. .#... #####
3 ####. ....# ....# .###. ....# ....# ####.
4 ...#. ..##. .#.#. #..#. ##### ...#. ...#.
5 ##### #.... ####. ....# ....# #...# .###.
6 .###. #.... #.... ####. #...# #...# .###.
7 ##### ....# ...#. ..#.. .#... .#... .#...
8 .###. #...# #...# .###. #...# #...# .###.
9 .###. #...# #...# .#### ....# ....# .###.
. ..... ..... ..... ..... ..... .##.. .##..
, ..... ..... ..... ..... .##.. .##.. .#...
! ..#.. ..#.. ..#.. ..#.. ..#.. ..... ..#..
? .###. #...# ....# ...#. ..#.. ..... ..#..
' ..#.. ..#.. ..... ..... ..... ..... .....
: ..... .##.. .##.. ..... .##.. .##.. .....
- ..... ..... ..... ##### ..... ..... .....
"""
FONT = {}
for _row in _GLYPHS.strip().splitlines():
    _ch, *_lines = _row.split(" ")
    FONT[_ch] = np.array([[p == "#" for p in ln] for ln in _lines], bool)


def text_width(s, scale):
    return len(s) * 6 * scale - scale


def text(img, s, cx, y, scale=2, color=None, outline=None, alpha=1.0):
    """Centred pixel text with a dark outline."""
    s = s.upper()
    color = c("#fff6e0") if color is None else color
    outline = c("#160a14") if outline is None else outline
    w = text_width(s, scale)
    m = np.zeros((7, max(1, len(s) * 6 - 1)), bool)
    for i, ch in enumerate(s):
        if ch in FONT:
            m[:, i * 6:i * 6 + 5] = FONT[ch]
    big = np.kron(m, np.ones((scale, scale), bool))
    pad = max(1, scale // 2 + 1)
    big = np.pad(big, pad)
    edge = big.copy()
    for k in range(1, pad + 1):
        edge[k:] |= big[:-k]
        edge[:-k] |= big[k:]
    edge2 = edge.copy()
    for k in range(1, pad + 1):
        edge2[:, k:] |= edge[:, :-k]
        edge2[:, :-k] |= edge[:, k:]
    x0, y0 = int(cx - w / 2) - pad, int(y) - pad
    hh, ww = big.shape
    ih, iw = img.shape[:2]
    sx, sy = max(0, -x0), max(0, -y0)
    ex, ey = min(ww, iw - x0), min(hh, ih - y0)
    if sx >= ex or sy >= ey:
        return
    sub = img[y0 + sy:y0 + ey, x0 + sx:x0 + ex]
    blend(sub, edge2[sy:ey, sx:ex] & ~big[sy:ey, sx:ex], outline, alpha)
    blend(sub, big[sy:ey, sx:ex], color, alpha)


def label(img, s, x, y, tx, ty, t_in):
    """Science label with a leader line from (x, y) to the target (tx, ty)."""
    if t_in <= 0:
        return
    a = min(1.0, t_in * 3)
    w = text_width(s, 2)
    line(img, [(x, y + 7), (tx, ty)], c("#fff2c4"), 1, a)
    disk(img, tx, ty, 3, c("#fff2c4"), a)
    x0, x1 = int(x - w / 2 - 6), int(x + w / 2 + 6)
    sub = img[max(0, y - 6):y + 20, max(0, x0):x1]
    sub *= 1 - 0.6 * a
    text(img, s, x, y, 2, c("#ffe9a8"), alpha=a)
