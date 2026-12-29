"""The wide shot of the island: sky, volcano, sea, village, palms and birds.

Shared by scenes 1, 4, 6 and 8 so the island looks the same from start to end.
"""
import math
from functools import lru_cache

import numpy as np

from pixel import (H, W, bayer, blend, c, disk, ellipse, fbm, glow, grid, line,
                   line_mask, poly, poly_mask, puff, sample, vgrad)

HORIZON = 448
PEAK = (182, 232)

MOODS = {
    "sunset": dict(
        sky=[(0, "#1b1446"), (.35, "#59307a"), (.62, "#c4507a"), (.82, "#ff8a55"), (1, "#ffd27a")],
        sun=("#fff0a8", "#ff9a4a", 74, 356), stars=0.5,
        cloud=("#8a3f74", "#ffb084"), tint=(1.0, 1.0, 1.0), sea="#3a2a66", health=1.0),
    "eruption": dict(
        sky=[(0, "#07040c"), (.45, "#1d0b17"), (.75, "#57171a"), (1, "#b8431c")],
        sun=None, stars=0.0,
        cloud=("#1c1018", "#7a2a1e"), tint=(0.72, 0.52, 0.55), sea="#2a0f1c", health=0.8),
    "ashen": dict(
        sky=[(0, "#17161b"), (.5, "#35323a"), (.8, "#5c5052"), (1, "#8b6a58")],
        sun=None, stars=0.0,
        cloud=("#2b282e", "#6d6263"), tint=(0.62, 0.58, 0.60), sea="#26242c", health=0.6),
    "sunrise": dict(
        sky=[(0, "#3562b8"), (.45, "#73aee0"), (.72, "#ffc2b0"), (1, "#ffe9a0")],
        sun=("#ffffe0", "#ffc85a", 292, 300), stars=0.0,
        cloud=("#d88aa8", "#fff0c8"), tint=(1.05, 1.05, 1.0), sea="#2a6f9c", health=1.0),
}


def _side(x_base, x_rim, y_rim, n=40):
    u = np.linspace(0, 1, n)
    x = x_base + (x_rim - x_base) * u
    y = HORIZON - (HORIZON - y_rim) * u ** 1.55
    j = np.sin(u * 41) * 2.0 + np.sin(u * 97) * 1.2
    return list(zip(x, y + j * (u < 0.97)))


def outline():
    left = _side(-46, PEAK[0] - 24, PEAK[1])
    right = _side(410, PEAK[0] + 26, PEAK[1] + 4)[::-1]
    rim = [(PEAK[0] - 13, PEAK[1] + 8), (PEAK[0] - 3, PEAK[1] + 5),
           (PEAK[0] + 8, PEAK[1] + 10), (PEAK[0] + 17, PEAK[1] + 3)]
    return left + rim + right


@lru_cache(maxsize=8)
def mountain_layer(mood):
    """(mask, rgb) of the volcano with rock gullies and jungle."""
    m = MOODS[mood]
    xx, yy = grid()
    mask = poly_mask([outline()])
    ang = np.arctan2(xx - PEAK[0], yy - PEAK[1] + 40)
    n = fbm(11, 8, 4)
    gully = sample(n, ang * 170 + sample(n, xx, yy) * 34, yy * 0.22) - 0.5
    light = 0.5 - (xx - PEAK[0]) / 260 + gully * 1.7 + bayer() * 0.12
    img = np.zeros((H, W, 3), np.float32)
    rock = [c("#24142e"), c("#402242"), c("#6b3450"), c("#a85a55"), c("#e08c62")]
    jungle = [c("#0d2430"), c("#16403c"), c("#25603f"), c("#4a8445"), c("#95a84c")]
    idx = np.clip((light * 4.4).astype(int), 0, 4)
    canopy = sample(fbm(23, 64, 2), xx * 1.7, yy * 1.9)
    tree_line = 352 + (sample(n, xx * 1.3, yy * 0.5) - 0.5) * 80
    green = (yy > tree_line) & (canopy > 0.5 - (yy - tree_line) / 120 * m["health"])
    gidx = np.clip((light * 3.2 + (canopy - 0.5) * 4).astype(int), 0, 4)
    for k in range(5):
        img[mask & (idx == k)] = rock[k]
        img[mask & green & (gidx == k)] = jungle[k]
    streak = sample(fbm(29, 32, 3), ang * 620, yy * 0.45)
    img[mask & ~green & (streak > 0.68)] *= 0.78
    img[mask & ~green & (streak < 0.26)] *= 1.18
    img *= np.array(m["tint"], np.float32)
    return mask, img


def _cloud(img, x, y, size, dark, lit, seed):
    rng = np.random.default_rng(seed)
    for i in range(7):
        ox = (i - 3) * size * 0.55 + rng.uniform(-4, 4)
        r = size * (1.0 - abs(i - 3) * 0.2) * rng.uniform(0.8, 1.1)
        puff(img, x + ox, y - r * 0.25, r * 0.72, dark, lit, (0, 1), 0.92, seed + i)


def sky_layer(t, mood, clouds=True, sun_shift=0.0):
    m = MOODS[mood]
    img = vgrad(tuple(m["sky"]), W, HORIZON)
    if m["stars"]:
        rng = np.random.default_rng(5)
        xs, ys = rng.integers(0, W, 90), rng.integers(0, 190, 90)
        for i, (x, y) in enumerate(zip(xs, ys)):
            k = m["stars"] * (0.55 + 0.45 * math.sin(t * 3 + i * 1.7)) * (1 - y / 200)
            img[y, x] += 230 * max(0, k)
            if i % 17 == 0 and k > 0.25:
                img[y, max(0, x - 1):x + 2] += 90
                img[max(0, y - 1):y + 2, x] += 90
    if m["sun"]:
        core, rim, sx, sy = m["sun"]
        sy += sun_shift
        glow(img, sx, sy, 150, c(rim), 0.55)
        disk(img, sx, sy, 34, c(rim))
        disk(img, sx, sy, 27, c(core))
        for k in range(5):
            yb = int(sy + 6 + k * 6)
            if 0 <= yb < HORIZON:
                band = img[yb:yb + 1 + k // 2, max(0, sx - 36):sx + 36]
                band[:] = band * 0.45 + c(rim) * 0.55
    if clouds:
        dark, lit = c(m["cloud"][0]), c(m["cloud"][1])
        for i, (x, y, s, sp) in enumerate([(40, 120, 20, 5.0), (250, 178, 16, 7.5),
                                           (130, 296, 12, 3.5), (330, 92, 14, 4.2),
                                           (20, 252, 11, 6.0)]):
            _cloud(img, (x + sp * t + 80) % (W + 160) - 80, y, s, dark, lit, 100 + i * 9)
    return img


def palm(img, bx, by, height, t, lean=1.0, seed=0, dark="#0c1a26", rim="#2f4a3a"):
    """A swaying palm tree silhouette with jagged fronds."""
    dark, rim = c(dark), c(rim)
    sway = math.sin(t * 1.6 + seed) * height * 0.03 + math.sin(t * 3.1 + seed * 2) * height * 0.01
    trunk = []
    for i in range(9):
        u = i / 8
        trunk.append((bx + lean * height * 0.28 * u * u + sway * u * u, by - height * u))
    for i in range(8):
        line(img, trunk[i:i + 2], dark, max(2, int(height * 0.07 * (1 - i / 14))))
    tx, ty = trunk[-1]
    leaf_len = height * 0.55
    for k, ang in enumerate((-168, -135, -100, -62, -28, -4, 26)):
        a = math.radians(ang) + math.sin(t * 2.2 + k + seed) * 0.07
        spine, upper, lower = [], [], []
        for i in range(11):
            s = i / 10
            x = tx + math.cos(a) * leaf_len * s + sway * s
            y = ty + math.sin(a) * leaf_len * s + leaf_len * 0.55 * s * s
            wdt = math.sin(math.pi * min(0.97, s + 0.05)) * height * 0.085 * (1.0 if i % 2 else 0.45)
            spine.append((x, y))
            upper.append((x, y - wdt * 0.5))
            lower.append((x + math.cos(a) * 2, y + wdt))
        poly(img, upper + lower[::-1], dark)
        line(img, spine, rim, 1)
    for dx, dy in ((-3, 3), (3, 4), (0, 7)):
        disk(img, tx + dx, ty + dy, max(1.5, height * 0.03), dark)


def bird(img, x, y, t, phase, size=5, color="#1b0f24"):
    flap = math.sin(t * 9 + phase) * size * 0.8
    line(img, [(x - size, y - flap), (x, y), (x + size, y - flap)], c(color), 2)


def village(img, t, lit=True, ash=0.0):
    for i, (x, y, w, h) in enumerate([(232, 436, 17, 11), (256, 440, 21, 13),
                                      (284, 435, 16, 10), (306, 441, 19, 12)]):
        img[y - h:y, x:x + w] = c("#3b2338")
        roof = [(x - 3, y - h), (x + w / 2, y - h - 9), (x + w + 3, y - h)]
        poly(img, roof, c("#8e3f3c") * (1 - ash) + c("#8f8a8a") * ash)
        if lit:
            flick = 0.85 + 0.15 * math.sin(t * 5 + i * 2)
            img[y - h + 3:y - h + 7, x + 4:x + 7] = c("#ffd76a") * flick
            img[y - h + 3:y - h + 7, x + w - 7:x + w - 4] = c("#ffd76a") * flick
            glow(img, x + w / 2, y - 6, 14, c("#ff9d3a"), 0.18)


def reflect_sea(img, t, mood):
    """Fill everything below the horizon with a rippling mirror of the sky."""
    m = MOODS[mood]
    full = np.empty((H, W, 3), np.float32)
    full[:HORIZON] = img[:HORIZON]
    n = H - HORIZON
    d = np.arange(n, dtype=np.float32)
    src = np.clip(HORIZON - 1 - d * 1.5, 0, HORIZON - 1).astype(int)
    off = (np.sin(d * 0.55 - t * 3.2) * (1 + d * 0.035)
           + np.sin(d * 0.21 + t * 1.9) * 2).astype(int)
    xs = (np.arange(W)[None, :] + off[:, None]) % W
    mirror = img[src[:, None], xs]
    k = np.clip(0.42 + d / n * 0.45, 0, 1)[:, None, None]
    full[HORIZON:] = mirror * (1 - k) + c(m["sea"]) * k
    xx, yy = grid()
    ripple = sample(fbm(41, 32, 2), xx[HORIZON:] * 0.6 + t * 14, yy[HORIZON:] * 5.0)
    full[HORIZON:][ripple > 0.74] += 34
    full[HORIZON:][ripple < 0.2] *= 0.8
    return full


def boat(img, x, y, t):
    y += math.sin(t * 2.3) * 1.5
    poly(img, [(x - 16, y), (x + 17, y), (x + 10, y + 7), (x - 10, y + 7)], c("#1a0e1e"))
    line(img, [(x, y), (x, y - 24)], c("#1a0e1e"), 2)
    poly(img, [(x + 2, y - 23), (x + 15, y - 4), (x + 2, y - 4)], c("#f3d9b0"))
    line(img, [(x - 30, y + 9), (x - 12, y + 8)], c("#ffe0c0"), 1, 0.5)


def shore(img, t, mood, ash=0.0):
    """Beach at the foot of the volcano."""
    tint = np.array(MOODS[mood]["tint"], np.float32)
    top = [(x, 443 + math.sin(x * 0.11) * 2.5) for x in range(-10, 381, 10)]
    poly(img, top + [(380, 455), (300, 462), (200, 452), (90, 459), (-10, 451)],
         c("#c9905f") * tint * (1 - ash) + c("#8c8786") * ash)
    foam = [(x, 456 + math.sin(x * 0.07 + t * 2) * 2 + (6 if 250 < x < 350 else 0)
             * math.sin((x - 250) / 100 * math.pi)) for x in range(0, 361, 6)]
    line(img, foam, c("#ffe9d8") * tint, 2, 0.8)
    for i in range(26):
        x = (i * 29 + 7) % W
        if 222 < x < 335:
            continue
        r = 5 + (i * 7) % 5
        col = c("#123a34") * tint * (1 - ash) + c("#56545a") * ash
        puff(img, x, 445 - (i % 3) * 2, r + 2, col * 0.75, col * 1.6, (-0.4, -0.9), 1.0, 40 + i)


def foreground(img, t, mood, ash=0.0):
    tint = np.array(MOODS[mood]["tint"], np.float32)

    def hexof(col):
        v = np.clip(col * (1 - ash) + c("#6f6c70") * ash, 0, 255).astype(int)
        return "#%02x%02x%02x" % tuple(v)

    dark, rim = hexof(c("#0a1620") * tint), hexof(c("#35593c") * tint)
    mound = [(-10, 650), (-10, 566), (34, 580), (66, 610), (92, 650)]
    poly(img, mound, c(dark))
    poly(img, [(370, 650), (370, 552), (322, 577), (290, 612), (262, 650)], c(dark))
    palm(img, 18, 605, 150, t, 0.9, 1, dark, rim)
    palm(img, 352, 612, 128, t, -0.6, 4, dark, rim)
    palm(img, 318, 628, 92, t, -1.1, 2, dark, rim)
    for i in range(30):
        x = (i * 13) % 96 if i < 15 else 264 + (i * 17) % 96
        y = 622 + (i * 11) % 22
        s = math.sin(t * 2 + i) * 2
        poly(img, [(x - 4, y + 16), (x + s - 9, y - 6), (x + 1, y + 6), (x + s + 9, y - 12),
                   (x + 5, y + 16)], c(dark) * (1.0 + (i % 3) * 0.25))


def smoke_column(img, t, strength, x=PEAK[0], y=PEAK[1] + 6, glow_col="#ff6a2a", height=190):
    """Gentle smoke rising from the crater."""
    if strength <= 0:
        return
    dark, lit = c("#2a2230"), c("#8a6a72")
    n = 26
    for i in range(n):
        age = (t * 0.22 + i / n) % 1.0
        px = x + math.sin(age * 7 + i) * 14 * age + age * age * 46
        py = y - age * height
        a = strength * min(1.0, age * 8) * (1 - age ** 2)
        puff(img, px, py, 4 + age * 24, dark, lit, (-0.4, 0.9), min(0.9, a), i)
    glow(img, x, y, 30, c(glow_col), 0.5 * strength)


def crater_glow(img, t, k):
    if k <= 0:
        return
    pulse = 0.8 + 0.2 * math.sin(t * 7)
    glow(img, PEAK[0], PEAK[1] + 6, 26 + 46 * k, c("#ff5a18"), k * pulse)
    ellipse(img, PEAK[0] + 2, PEAK[1] + 8, 15, 3 + 2 * k, c("#ff9a2a"), k)
    ellipse(img, PEAK[0] + 2, PEAK[1] + 8, 8, 2, c("#fff0a0"), k)


def _stream_path(end_x, end_y, seed):
    rng = np.random.default_rng(seed)
    n = 24
    u = np.linspace(0, 1, n)
    x = PEAK[0] + (end_x - PEAK[0]) * u ** 1.3 + np.cumsum(rng.normal(0, 2.4, n))
    y = PEAK[1] + 9 + (end_y - PEAK[1] - 9) * u
    return list(zip(x, y))


STREAMS = [_stream_path(70, 438, 3), _stream_path(150, 446, 8),
           _stream_path(262, 420, 13), _stream_path(318, 441, 21)]


def lava_streams(img, t, progress, cool=0.0):
    if progress <= 0:
        return
    paths = []
    for i, p in enumerate(STREAMS):
        k = max(0.0, min(1.0, progress * 1.25 - i * 0.08))
        paths.append(p[:int(k * (len(p) - 1)) + 1])
    hot = c("#ff5a14") * (1 - cool) + c("#3a1a1c") * cool
    core = c("#ffd23a") * (1 - cool) + c("#8a2a14") * cool
    blend(img, line_mask(paths, 5), hot)
    blend(img, line_mask(paths, 2), core)
    for i, p in enumerate(paths):
        for j in range(2, len(p), 4):
            glow(img, *p[j], 13, c("#ff4a10"), 0.35 * (1 - cool))
        if len(p) > 2:
            j = int((t * 9 + i * 5) % (len(p) - 1))
            disk(img, *p[j], 2, core * 0.5 + c("#ffffff") * 0.5, 1 - cool)


def base_scene(t, mood, health_mood=None, clouds=True, sun_shift=0.0, extras=None, ash=0.0):
    """Sky + mountain (+ extras drawn on top, before the sea mirrors them)."""
    img = sky_layer(t, mood, clouds, sun_shift)
    mask, rgb = mountain_layer(health_mood or mood)
    m = mask[:HORIZON]
    body = rgb[:HORIZON][m]
    if ash > 0:
        body = body * (1 - ash * 0.7) + c("#7d777a") * ash * 0.7
    img[m] = body
    full = np.zeros((H, W, 3), np.float32)
    full[:HORIZON] = img
    if extras:
        extras(full)
    return full
