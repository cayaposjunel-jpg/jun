"""Shared staging: backdrops, camera moves, heat effects, blood cells, the temperature readout."""
import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

import timeline

from .core import H, W, Shape, clamp, ease_out, flat, glow, gradient, noise, paste, rgb, volume
from .font import caption, text


@lru_cache(maxsize=16)
def _grad(top, mid, bottom):
    return gradient(W, H, [(0, top), (0.45, mid), (1, bottom)], step=5)


def backdrop(t, top="#07040f", mid="#1a0b22", bottom="#09040c", mote="#8a3a3a", halo="#4a1020", rise=14):
    """Dark gradient with a soft halo and drifting motes."""
    img = _grad(top, mid, bottom).copy()
    glow(img, W / 2 + math.sin(t * 0.4) * 30, H * 0.45, 420, halo, 0.7)
    d = ImageDraw.Draw(img)
    for i in range(110):
        x = int((noise(i) * W + math.sin(t * 0.8 + i) * 14) % W)
        y = int((noise(i + 57) * H - t * (rise * 0.4 + noise(i + 9) * rise)) % H)
        s = 1 if i % 6 else 2
        d.rectangle([x, y, x + s, y + s], fill=rgb(mote))
    return img


def camera(img, cx=W / 2, cy=H / 2, zoom=1.0, angle=0.0):
    """Punch in on (cx, cy). Never shows anything outside the drawn frame."""
    zoom = max(1.0, zoom)
    if angle:
        zoom = max(zoom, 1.0 + abs(angle) * 0.04)
    w, h = W / zoom, H / zoom
    x0 = clamp(cx - w / 2, 0, W - w)
    y0 = clamp(cy - h / 2, 0, H - h)
    out = img.transform((W, H), Image.EXTENT, (x0, y0, x0 + w, y0 + h), Image.NEAREST)
    if angle:
        out = out.rotate(angle, Image.NEAREST, center=(W / 2, H / 2), fillcolor=(0, 0, 0, 255))
    return out


def haze(img, t, y0, y1, amp=4.0, wavelength=17.0, speed=9.0):
    """Rows between y0 and y1 wobble sideways, strongest in the middle of the band."""
    arr = np.array(img)
    ys = np.arange(max(0, int(y0)), min(H, int(y1)))
    if not len(ys):
        return img
    fall = np.sin(np.pi * (ys - ys[0]) / max(1, len(ys) - 1))
    dx = np.round(amp * fall * np.sin(ys / wavelength * 2 * np.pi + t * speed)).astype(int)
    cols = np.clip(np.arange(W)[None, :] + dx[:, None], 0, W - 1)
    arr[ys] = arr[ys[:, None], cols]
    return Image.fromarray(arr, "RGBA")


def double_vision(img, t, amount):
    """Blurred, drifting vision: two offset copies, a swim and a red rim."""
    if amount <= 0.02:
        return img
    dx, dy = int(30 * amount * math.sin(t * 2.3)), int(14 * amount * math.cos(t * 3.1))
    ghost = Image.new("RGBA", img.size, (0, 0, 0, 255))
    ghost.paste(img, (dx, dy))
    out = Image.blend(img, ghost, 0.45 * amount)
    ghost2 = Image.new("RGBA", img.size, (0, 0, 0, 255))
    ghost2.paste(img, (-dx, -dy))
    out = Image.blend(out, ghost2, 0.3 * amount)
    return haze(out, t, 0, H, 14 * amount, 160, 4)


@lru_cache(maxsize=4)
def _rim(color):
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.hypot((xx - W / 2) / (W * 0.72), (yy - H / 2) / (H * 0.66))
    a = np.clip((d - 0.42) * 1.5, 0, 1)
    out = np.zeros((H, W, 4), np.uint8)
    out[..., :3] = rgb(color)[:3]
    out[..., 3] = (np.floor(a * 16) / 16 * 255).astype(np.uint8)
    return out


def rim(img, color="#ff2a10", strength=0.5):
    """Coloured pressure around the edges of the frame."""
    if strength <= 0.01:
        return img
    over = _rim(color).copy()
    over[..., 3] = (over[..., 3] * clamp(strength)).astype(np.uint8)
    img.alpha_composite(Image.fromarray(over, "RGBA"))
    return img


@lru_cache(maxsize=256)
def _cell_sprite(r, turn, squash, ramp):
    size = r * 3
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    c = size / 2
    volume(img, Shape().oval(c, c, r, max(2, r * squash)), list(ramp), max(2, r * 0.5))
    dimple = Shape().oval(c, c, r * 0.48, max(1, r * squash * 0.42))
    flat(img, dimple, ramp[1], 0.75)
    flat(img, Shape().oval(c - r * 0.1, c + r * squash * 0.12, r * 0.3, max(1, r * squash * 0.22)), ramp[2], 0.8)
    return img.rotate(turn, Image.NEAREST)


RED_CELL = ("#3c0410", "#7d0c1c", "#bd1c2a", "#ec4438", "#ff9a7a")
BLUE_CELL = ("#120c3a", "#27206e", "#3d3aa6", "#605ed0", "#a7a8f4")


def red_cell(img, x, y, r, turn=0.0, squash=0.75, ramp=RED_CELL):
    """A biconcave red blood cell centred on (x, y)."""
    r = max(2, min(70, int(round(r))))
    spr = _cell_sprite(r, int(turn // 15 * 15) % 360, round(clamp(squash, 0.25, 1.0) * 8) / 8, ramp)
    paste(img, spr, x - spr.width / 2, y - spr.height / 2)


def point_on(path, u):
    """Point a fraction u (0..1) of the way along a polyline."""
    lens = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])]
    total = sum(lens) or 1.0
    d = clamp(u) * total
    for (a, b), n in zip(zip(path, path[1:]), lens):
        if d <= n and n > 0:
            k = d / n
            return (a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k)
        d -= n
    return path[-1]


def flow(img, path, t, color, count=8, speed=0.35, size=3, light=0.0, phase=0.0):
    """Beads of light travelling along a path."""
    d = ImageDraw.Draw(img)
    for i in range(count):
        x, y = point_on(path, (t * speed + i / count + phase) % 1.0)
        d.ellipse([x - size, y - size, x + size, y + size], fill=rgb(color))
        if light:
            glow(img, x, y, size * 4, color, light)


def embers(img, t, n=50, color="#ff7a30", speed=60, seed=0):
    """Sparks of heat drifting upwards."""
    d = ImageDraw.Draw(img)
    for i in range(n):
        k = i + seed
        life = (t * (0.25 + noise(k + 3) * 0.4) + noise(k)) % 1.0
        x = noise(k + 11) * W + math.sin(t * 2 + k) * 16
        y = (noise(k + 23) * H - life * speed * 3) % H
        s = 2 if life < 0.6 else 1
        d.rectangle([x, y, x + s, y + s], fill=rgb(color, int(255 * (1 - life))))


def temperature_chip(img, t, x=20, y=20, pulse_hot=True):
    """The body temperature readout in the top corner."""
    value = timeline.temperature(t)
    hot = clamp((value - 37.0) / 5.0)
    col = "#6fe8a0" if value < 38 else "#ffd23f" if value < 40 else "#ff5a3c"
    d = ImageDraw.Draw(img)
    d.rectangle([x, y, x + 196, y + 74], fill=(8, 10, 24, 225), outline=rgb(col), width=2)
    # thermometer
    d.rectangle([x + 14, y + 10, x + 24, y + 52], fill=rgb("#2a2c40"), outline=rgb("#e8ecf8"))
    top = y + 48 - 34 * (0.18 + 0.82 * hot)
    d.rectangle([x + 17, top, x + 21, y + 56], fill=rgb(col))
    d.ellipse([x + 9, y + 47, x + 29, y + 67], fill=rgb(col), outline=rgb("#e8ecf8"))
    text(img, x + 44, y + 9, "BODY TEMP", "#aab4d8", 2, anchor="l", outline=None)
    text(img, x + 44, y + 34, f"{value:.1f}°C", col, 4, anchor="l", outline=None)
    if pulse_hot and value >= 40:
        phase, length = timeline.beat_phase(t)
        glow(img, x + 19, y + 57, 36, "#ff3a20", 0.8 * math.exp(-phase / length * 3))


def subtitle(img, t, cues, y=792, scale=3):
    """Show whichever cue (start, end, lines[, accent]) covers t."""
    for cue in cues:
        start, end, lines = cue[:3]
        if start <= t < end:
            caption(img, lines, y, t - start, scale, cue[3] if len(cue) > 3 else "#ffd23f", hold=end - start)


def title(img, lines, y, scale=4, color="#ffffff", alpha=1.0, step=12):
    """Big centred lines; words between *stars* are accented."""
    for i, line in enumerate(lines):
        plain = line.replace("*", "")
        width = (len(plain) * 6 - 1) * scale
        x, hot = W / 2 - width / 2, False
        for j, seg in enumerate(line.split("*")):
            if j:
                hot = not hot
            if seg:
                text(img, x, y + i * (7 * scale + step), seg, "#ff5a3c" if hot else color, scale, anchor="l", alpha=alpha)
            x += 6 * scale * len(seg)


def cut_flash(img, t, start, color="#000000", length=0.3):
    """Come out of a cut from a solid colour."""
    k = 1 - ease_out((t - start) / length)
    if 0 <= t - start < length:
        img.alpha_composite(Image.new("RGBA", img.size, rgb(color, int(255 * k))))
    return img
