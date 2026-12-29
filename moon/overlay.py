"""2D layer drawn on the 360x640 frame: titles, labels, holograms and subtitles."""
import json
import math
import pathlib
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from engine import H, W

HERE = pathlib.Path(__file__).resolve().parent
FONT = str(HERE / "fonts" / "Jersey10-Regular.ttf")  # pixel font with a clear "B"

WHITE = (255, 255, 255)
YELLOW = (255, 214, 46)
CYAN = (110, 232, 255)
RED = (255, 84, 72)
GREEN = (120, 255, 150)
INK = (8, 10, 24)


@lru_cache(maxsize=64)
def font(size):
    return ImageFont.truetype(FONT, round(size * 1.34))


@lru_cache(maxsize=512)
def sprite(text, size, fill=WHITE, stroke=2, ink=INK):
    """Crisp outlined text with a drop shadow as an RGBA array."""
    f = font(size)
    x0, _, x1, _ = f.getbbox(text, stroke_width=stroke)
    _, y0, _, y1 = f.getbbox("ABgjy?!(", stroke_width=stroke)  # same baseline for every word
    drop = max(1, size // 14)
    img = Image.new("RGBA", (x1 - x0 + 2, y1 - y0 + drop + 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.fontmode = "1"
    d.text((1 - x0, 1 - y0 + drop), text, font=f, fill=(0, 0, 0, 150), stroke_width=stroke,
           stroke_fill=(0, 0, 0, 150))
    d.text((1 - x0, 1 - y0), text, font=f, fill=fill + (255,), stroke_width=stroke, stroke_fill=ink + (255,))
    return np.array(img)


def paste(img, spr, x, y, alpha=1.0):
    """Alpha-composite an RGBA sprite with its top-left corner at (x, y)."""
    x, y = int(round(x)), int(round(y))
    h, w = spr.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1 or alpha <= 0:
        return
    s = spr[y0 - y:y1 - y, x0 - x:x1 - x]
    a = s[..., 3:4].astype(np.float32) / 255 * min(alpha, 1.0)
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * (1 - a) + s[..., :3] * a + 0.5).astype(np.uint8)


def text(img, s, cx, cy, size=22, fill=WHITE, alpha=1.0, scale=1.0, stroke=2):
    """Text centred on (cx, cy), optionally scaled for pop-in animation."""
    spr = sprite(s, size, fill, stroke, INK)
    if abs(scale - 1) > 0.01:
        h, w = spr.shape[:2]
        spr = np.array(Image.fromarray(spr).resize((max(1, int(w * scale)), max(1, int(h * scale))),
                                                   Image.NEAREST))
    paste(img, spr, cx - spr.shape[1] / 2, cy - spr.shape[0] / 2, alpha)


def pop(age, dur=0.22):
    """Scale of a pop-in: starts big and settles with a small bounce."""
    if age <= 0:
        return 0.0
    if age >= dur:
        return 1.0
    k = age / dur
    return 1.0 + 0.55 * (1 - k) ** 2 - 0.08 * math.sin(k * math.pi)


def title(img, lines, cy, age, size=40, gap=4, fills=None, shake=0.0):
    """Big multi-line title, each line popping in after the one before."""
    total = len(lines) * (size + gap)
    for i, line in enumerate(lines):
        a = age - i * 0.09
        if a <= 0:
            continue
        dx = shake * math.sin(a * 91 + i) if shake else 0
        dy = shake * math.cos(a * 77 + i * 2) if shake else 0
        text(img, line, W / 2 + dx, cy - total / 2 + i * (size + gap) + size / 2 + dy, size,
             fills[i] if fills else WHITE, scale=pop(a), stroke=3)


def fill_rect(img, x0, y0, x1, y1, color, alpha):
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))
    if x0 < x1 and y0 < y1:
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * (1 - alpha) + np.array(color) * alpha + 0.5).astype(np.uint8)


def line(img, pts, color, width=1, alpha=1.0):
    pil = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(pil)
    d.line([(float(x), float(y)) for x, y in pts], fill=255, width=width)
    a = np.array(pil, np.float32)[..., None] / 255 * alpha
    img[:] = (img * (1 - a) + np.array(color) * a + 0.5).astype(np.uint8)


def panel(img, cx, cy, label, age, color=CYAN, size=18, check=False, anchor=None):
    """Holographic label: opens sideways, optional tick box and leader line."""
    if age <= 0:
        return
    k = min(1.0, age / 0.28)
    spr = sprite(label, size, WHITE, 1)
    extra = size + 8 if check else 0
    w, h = spr.shape[1] + 18 + extra, spr.shape[0] + 10
    cx = min(max(cx, w / 2 + 6), W - w / 2 - 6)
    half = w / 2 * k
    if anchor is not None:
        ax, ay = anchor
        edge = cy + h / 2 if ay > cy else cy - h / 2
        line(img, [(cx, edge), (ax, ay)], color, 1, 0.9 * k)
        fill_rect(img, ax - 2, ay - 2, ax + 3, ay + 3, color, k)
    fill_rect(img, cx - half, cy - h / 2, cx + half, cy + h / 2, (6, 30, 52), 0.72 * k)
    for y in range(int(cy - h / 2) + 2, int(cy + h / 2), 3):
        fill_rect(img, cx - half, y, cx + half, y + 1, color, 0.09 * k)
    for y in (cy - h / 2, cy + h / 2 - 1):
        fill_rect(img, cx - half, y, cx + half, y + 1, color, k)
    for x in (cx - half, cx + half - 2):
        for y in (cy - h / 2, cy + h / 2 - 6):
            fill_rect(img, x, y, x + 2, y + 6, color, k)
    if k < 1:
        return
    paste(img, spr, cx - w / 2 + 9 + extra, cy - spr.shape[0] / 2)
    if check:
        bx, by = cx - w / 2 + 8, cy - size / 2
        fill_rect(img, bx, by, bx + size, by + size, (10, 60, 40), 0.9)
        t = min(1.0, (age - 0.28) / 0.2)
        if t > 0:
            pts = [(bx + 3, by + size * 0.55), (bx + size * 0.42, by + size - 4), (bx + size - 2, by + 2)]
            line(img, pts[:2] if t < 0.5 else pts, GREEN, 3)


def big_mark(img, s, x, y, age, color=YELLOW, size=30):
    if age > 0:
        text(img, s, x, y - 2 * math.sin(age * 6), size, color, scale=pop(age))


# ------------------------------------------------------------------ subtitles
def _with_punctuation(source, words):
    """Attach the punctuation of the script to the TTS word boundaries."""
    out, cursor = [], 0
    for w in words:
        at = source.find(w["word"], cursor)
        shown = w["word"]
        if at >= 0:
            end = at + len(shown)
            while end < len(source) and source[end] in ".,!?…":
                shown += source[end]
                end += 1
            cursor = end
        out.append((shown, w["start"], w["end"]))
    return out


def _wrap(words, width=24):
    lines = [[]]
    for i, (w, _, _) in enumerate(words):
        used = sum(len(words[j][0]) + 1 for j in lines[-1])
        if lines[-1] and used + len(w) > width:
            lines.append([])
        lines[-1].append(i)
    return lines


class Subtitles:
    """Karaoke-style captions: the word being spoken turns yellow."""

    def __init__(self, starts):
        """`starts` maps line id -> second at which its voice file is placed."""
        script = json.loads((HERE / "script.json").read_text(encoding="utf-8"))
        timing = json.loads((HERE / "voice" / "words.json").read_text(encoding="utf-8"))
        self.chunks = []
        for item in script["lines"]:
            key = str(item["id"])
            offset = starts[item["id"]]
            words = _with_punctuation(item["text"], timing[key]["words"])
            chunk = []
            for i, (w, a, b) in enumerate(words):
                chunk.append((w, a + offset, b + offset))
                size = sum(len(x[0]) + 1 for x in chunk)
                stop = w[-1] in ".!?…" or (w[-1] == "," and size > 18)
                if stop or size > 30 or i == len(words) - 1:
                    self.chunks.append(chunk)
                    chunk = []
        self.ends = []
        for i, c in enumerate(self.chunks):
            nxt = self.chunks[i + 1][0][1] if i + 1 < len(self.chunks) else 1e9
            self.ends.append(min(nxt, c[-1][2] + 0.45))

    def draw(self, img, t, cy=505):
        for chunk, end in zip(self.chunks, self.ends):
            if not chunk[0][1] - 0.05 <= t < end:
                continue
            current = max((i for i, w in enumerate(chunk) if w[1] <= t + 0.03), default=0)
            lines = _wrap(chunk)
            for n, idx in enumerate(lines):
                sprs = [sprite(chunk[i][0], 23, YELLOW if i == current else WHITE, 2) for i in idx]
                width = sum(s.shape[1] for s in sprs) + 4 * (len(sprs) - 1)
                x = (W - width) / 2
                y = cy + (n - (len(lines) - 1) / 2) * 29
                for s in sprs:
                    paste(img, s, x, y - 14)
                    x += s.shape[1] + 4
            return
