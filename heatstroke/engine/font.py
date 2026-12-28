"""5x7 bitmap font, captions and anatomy labels."""
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFilter

from .core import W, clamp, ease_out, rgb

_G = """
A .###. #...# #...# ##### #...# #...# #...#
B ####. #...# #...# ####. #...# #...# ####.
C .###. #...# #.... #.... #.... #...# .###.
D ####. #...# #...# #...# #...# #...# ####.
E ##### #.... #.... ####. #.... #.... #####
F ##### #.... #.... ####. #.... #.... #....
G .###. #...# #.... #.### #...# #...# .###.
H #...# #...# #...# ##### #...# #...# #...#
I ##### ..#.. ..#.. ..#.. ..#.. ..#.. #####
J ..### ...#. ...#. ...#. ...#. #..#. .##..
K #...# #..#. #.#.. ##... #.#.. #..#. #...#
L #.... #.... #.... #.... #.... #.... #####
M #...# ##.## #.#.# #.#.# #...# #...# #...#
N #...# ##..# ##..# #.#.# #..## #..## #...#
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
2 .###. #...# ....# ..##. .#... #.... #####
3 ####. ....# ....# .###. ....# ....# ####.
4 ...#. ..##. .#.#. #..#. ##### ...#. ...#.
5 ##### #.... ####. ....# ....# #...# .###.
6 .###. #.... #.... ####. #...# #...# .###.
7 ##### ....# ...#. ..#.. .#... .#... .#...
8 .###. #...# #...# .###. #...# #...# .###.
9 .###. #...# #...# .#### ....# ....# .###.
. ..... ..... ..... ..... ..... .##.. .##..
, ..... ..... ..... ..... .##.. ..#.. .#...
! ..#.. ..#.. ..#.. ..#.. ..#.. ..... ..#..
? .###. #...# ....# ..##. ..#.. ..... ..#..
' ..#.. ..#.. .#... ..... ..... ..... .....
: ..... .##.. .##.. ..... .##.. .##.. .....
- ..... ..... ..... ##### ..... ..... .....
+ ..... ..#.. ..#.. ##### ..#.. ..#.. .....
& .##.. #..#. #.#.. .#... #.#.# #..#. .##.#
/ ....# ....# ...#. ..#.. .#... #.... #....
% ##..# ##.#. ...#. ..#.. .#... .#.## #..##
° .##.. #..#. .##.. ..... ..... ..... .....
· ..... ..... ..... .##.. .##.. ..... .....
"""
GLYPHS = {}
for _row in _G.strip().splitlines():
    _parts = _row.split(" ")
    GLYPHS[_parts[0]] = _parts[1:8]


def text_width(s, scale=2):
    return (len(s) * 6 - 1) * scale if s else 0


@lru_cache(maxsize=512)
def _sprite(s, color, scale, outline):
    w = max(1, len(s) * 6 - 1)
    m = Image.new("L", (w, 7), 0)
    px = m.load()
    for i, ch in enumerate(s.upper()):
        for y, row in enumerate(GLYPHS.get(ch, ())):
            for x, v in enumerate(row):
                if v == "#":
                    px[i * 6 + x, y] = 255
    m = m.resize((w * scale, 7 * scale), Image.NEAREST)
    pad = max(1, scale // 2 + 1) if outline else 0
    big = Image.new("L", (m.width + 2 * pad, m.height + 2 * pad), 0)
    big.paste(m, (pad, pad))
    out = Image.new("RGBA", big.size, (0, 0, 0, 0))
    if outline:
        edge = big.filter(ImageFilter.MaxFilter(2 * pad + 1))
        out.paste(rgb(outline), (0, 0), edge)
        out.paste(rgb(outline), (0, max(1, scale // 2)), edge)   # drop shadow
    out.paste(rgb(color), (0, 0), big)
    return out, pad


def text(dst, x, y, s, color="#ffffff", scale=2, outline="#05060f", anchor="c", alpha=1.0):
    """Draw text; anchor is 'l', 'c' or 'r' horizontally, y is the top."""
    if not s or alpha <= 0.02:
        return
    spr, pad = _sprite(s, color, scale, outline)
    if alpha < 1:
        spr = spr.copy()
        spr.putalpha(spr.getchannel("A").point(lambda v: int(v * alpha)))
    w = text_width(s, scale)
    x = x - (w / 2 if anchor == "c" else w if anchor == "r" else 0)
    px, py = int(round(x)) - pad, int(round(y)) - pad
    sx, sy = max(0, -px), max(0, -py)
    if px + sx < dst.width and py + sy < dst.height and sx < spr.width and sy < spr.height:
        dst.alpha_composite(spr, (px + sx, py + sy), (sx, sy))


def caption(dst, lines, y, age, scale=2, accent="#ffd23f", left=None, hold=None):
    """A centred caption panel. Words wrapped in *stars* use the accent colour.

    age is seconds since the caption appeared; hold is how long it stays.
    """
    if age < 0 or (hold is not None and age > hold):
        return
    a = ease_out(age / 0.3)
    if hold is not None:
        a *= clamp((hold - age) / 0.25)
    plain = [ln.replace("*", "") for ln in lines]
    lh = 10 * scale
    pw = max(text_width(p, scale) for p in plain) + 7 * scale
    ph = lh * len(lines) + 3 * scale
    y = y + int((1 - ease_out(age / 0.3)) * 12)
    panel = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    d = ImageDraw.Draw(panel)
    d.rectangle([0, 0, pw - 1, ph - 1], fill=(8, 10, 24, int(205 * a)))
    d.rectangle([0, 0, 2, ph - 1], fill=rgb(accent, int(255 * a)))
    d.rectangle([pw - 3, 0, pw - 1, ph - 1], fill=rgb(accent, int(255 * a)))
    dst.alpha_composite(panel, (max(0, (W - pw) // 2), y))

    budget = int(age * 90)   # typewriter
    hot = False
    for i, ln in enumerate(lines):
        x = W / 2 - text_width(plain[i], scale) / 2
        ty = y + 3 * scale + i * lh
        for j, seg in enumerate(ln.split("*")):
            if j:
                hot = not hot
            if seg and budget > 0:
                shown = seg[:budget]
                text(dst, x, ty, shown, accent if hot else "#ffffff", scale, anchor="l", alpha=a)
            budget -= len(seg)
            x += 6 * scale * len(seg)


def label(dst, anchor_pt, pos, s, age, color="#7fe7ff", scale=1):
    """A leader line from a body part to a small tag."""
    if age < 0:
        return
    k = ease_out(age / 0.35)
    ax, ay = anchor_pt
    px, py = pos
    w = text_width(s, scale)
    px = clamp(px, w / 2 + 8, W - w / 2 - 8)
    d = ImageDraw.Draw(dst)
    edge_x = px - w / 2 - 5 if ax < px else px + w / 2 + 5
    end = (ax + (edge_x - ax) * k, ay + (py + 3 * scale - ay) * k)
    d.line([(ax, ay), end], fill=(5, 6, 15, 255), width=3)
    d.line([(ax, ay), end], fill=rgb(color), width=1)
    d.rectangle([ax - 2, ay - 2, ax + 2, ay + 2], fill=rgb(color), outline=(5, 6, 15, 255))
    if k > 0.85:
        d.rectangle([px - w / 2 - 5, py - 4, px + w / 2 + 5, py + 7 * scale + 3], fill=(8, 10, 24, 235),
                    outline=rgb(color))
        text(dst, px, py, s, "#ffffff", scale, outline=None)
