"""The eight scenes. Each scene_N(t) returns a 360x640 frame for local time t.

Every frame is a pure function of t (all randomness is seeded), so frames can be
rendered in any order and on several processes.
"""
import math
from functools import lru_cache

import numpy as np

import island as isl
from pixel import (H, W, apply_palette, bayer, c, camera, disk, dots, ellipse,
                   fbm, glow, grid, label, lerp, line, palette, poly, poly_mask,
                   puff, push, sample, shake, smooth, text, vgrad)

PX, PY = isl.PEAK

LAVA = palette([(0, "#2a0608"), (.3, "#7a120c"), (.52, "#d3330c"), (.7, "#ff7a10"),
                (.86, "#ffc032"), (1, "#fff4b0")])


@lru_cache(maxsize=16)
def rand(seed, n, k=1):
    return np.random.default_rng(seed).random((n, k)).astype(np.float32)


def embers(img, t, seed, n, x0, x1, y0, y1, rise=40.0, color="#ffb03a", size=1):
    r = rand(seed, n, 4)
    span = y1 - y0
    ys = y1 - ((r[:, 1] * span + t * rise * (0.5 + r[:, 2])) % span)
    xs = x0 + r[:, 0] * (x1 - x0) + np.sin(t * 2 + r[:, 3] * 9) * 6
    dots(img, xs, ys, c(color), size)


def bolt(img, x0, y0, x1, y1, seed, alpha=1.0):
    rng = np.random.default_rng(seed)
    pts = [(x0 + (x1 - x0) * i / 9 + (rng.normal(0, 8) if 0 < i < 9 else 0),
            y0 + (y1 - y0) * i / 9) for i in range(10)]
    line(img, pts, c("#b9a8ff"), 3, 0.55 * alpha)
    line(img, pts, c("#ffffff"), 1, alpha)
    line(img, [pts[4], (pts[4][0] + rng.uniform(-30, 30), pts[4][1] + 30)], c("#e8e0ff"), 1, alpha)
    glow(img, x1, y1, 50, c("#8a70ff"), 0.45 * alpha)


# ================================================= 1. something is waking up
def scene_1(t):
    quake = smooth(2.6, 4.0, t)
    wake = smooth(3.0, 6.5, t)

    def on_mountain(img):
        # cracks spreading over the upper slopes
        for i, (dx, dy, seed) in enumerate([(-30, 62, 2), (26, 70, 5), (-6, 98, 9), (50, 116, 4)]):
            k = smooth(3.0 + i * 0.45, 6.2 + i * 0.3, t)
            if k <= 0:
                continue
            rng = np.random.default_rng(seed)
            pts = [(PX + dx * j / 9 + rng.normal(0, 4), PY + 16 + dy * j / 9) for j in range(10)]
            pts = pts[:2 + int(k * 8)]
            line(img, pts, c("#2a0c14"), 3)
            line(img, pts, c("#ff7a28"), 1, 0.5 + 0.5 * math.sin(t * 8 + i))
            glow(img, *pts[-1], 12, c("#ff5a18"), 0.45 * k)
        isl.crater_glow(img, t, wake * 0.55)
        # falling rocks
        r = rand(12, 26, 4)
        for i in range(26):
            start = 3.0 + r[i, 0] * 3.6
            age = t - start
            if 0 < age < 1.5:
                side = -1 if r[i, 1] < 0.5 else 1
                x = PX + side * (20 + r[i, 2] * 30 + age * 52)
                y = PY + 34 + r[i, 3] * 50 + age * 42 + 46 * age * age
                y -= abs(math.sin(age * 9)) * 9
                if y < 440:
                    disk(img, x, y, 2 + r[i, 2] * 2, c("#2c1420"))
                    disk(img, x - 1, y - 1, 1.2, c("#d98a62"))
                    puff(img, x - side * 7, y - 2, 3 + age * 4, c("#6a4450"), c("#c98a78"),
                         alpha=0.45, seed=i)
        isl.smoke_column(img, t, smooth(3.4, 6.5, t), height=170)

    img = isl.base_scene(t, "sunset", extras=on_mountain)
    img = isl.reflect_sea(img, t, "sunset")
    isl.boat(img, 92 + t * 5.5, 500, t)
    isl.shore(img, t, "sunset")
    isl.village(img, t)
    # birds: calm flock, then startled
    scare = max(0.0, t - 3.6)
    for i in range(9):
        r = rand(31, 9, 3)[i]
        x = 30 + i * 17 + r[0] * 14 + t * 19 + scare * scare * 14 * (r[1] - 0.2)
        y = 160 + abs(i - 4) * 9 + r[2] * 10 + math.sin(t * 1.5 + i) * 4 - scare * scare * 8 * r[1]
        isl.bird(img, x, y, t * (1.7 if scare else 1.0), i, 4 + r[1] * 2)
    isl.foreground(img, t, "sunset")

    zoom = 1.0 + 0.55 * smooth(2.8, 7.4, t) + 1.9 * smooth(6.3, 7.4, t)
    img = camera(img, zoom, lerp(W / 2, PX, smooth(2.8, 6.0, t)),
                 lerp(H / 2, 280, smooth(2.8, 6.0, t)))
    img = shake(img, t, quake * 2.2)
    if t < 3.1:
        a = smooth(0.0, 0.35, t + 0.35) * (1 - smooth(2.5, 3.1, t))
        for k, (s, y, sc) in enumerate([("WHAT HAPPENS", 62, 4), ("WHEN A VOLCANO", 100, 3),
                                        ("ERUPTS?", 134, 6)]):
            text(img, s, W / 2, y, sc, c("#ffd25a") if k == 2 else c("#fff6e0"), alpha=a)
    return img.copy()


# ================================================= 2. deep inside the volcano
WORLD2_H = 1180
CHAMBER = (180, 862, 158, 168)  # cx, cy, rx, ry


@lru_cache(maxsize=1)
def world_inside():
    """Static cross-section: sky, volcano, rock strata, chamber walls, crystals."""
    img = np.zeros((WORLD2_H, W, 3), np.float32)
    img[:300] = vgrad(((0, "#2a1c58"), (.6, "#c4507a"), (1, "#ffc070")), W, 300)
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(WORLD2_H, dtype=np.float32))
    n = fbm(51, 8, 5)
    wav = (sample(n, xx * 1.4, yy * 0.2) - 0.5) * 60
    bands = [("#4a2a30", 300), ("#5e3634", 372), ("#3c2430", 450), ("#52303a", 540),
             ("#2e1c2c", 640), ("#241524", 780), ("#1a0e1c", 960)]
    speck = sample(fbm(53, 128, 2), xx * 2, yy * 2)
    for col, top in bands:
        m = yy + wav > top
        img[m] = c(col)
        edge = m & (yy + wav < top + 4)
        img[edge] = c(col) * 1.5
    rock = yy + wav > 300
    img[rock & (speck > 0.7)] *= 1.28
    img[rock & (speck < 0.3)] *= 0.74
    vein = np.abs(sample(fbm(55, 16, 3), xx * 1.1, yy * 1.1) - 0.5) < 0.012
    img[rock & vein] *= 0.55
    surface = poly_mask([[(0, 302), (60, 270), (130, 180), (162, 122), (198, 126), (232, 190),
                          (300, 268), (360, 296), (360, 330), (0, 330)]], W, WORLD2_H)
    img[surface] = c("#2c1b36")
    img[surface & (speck > 0.62)] = c("#4a2c48")
    img[surface & (yy > 258) & (speck > 0.45)] = c("#1d4a3a")
    cx, cy, rx, ry = CHAMBER
    pipe = poly_mask([[(172, 124), (190, 126), (188, 330), (201, 470), (188, 600), (205, cy - ry + 20),
                       (165, cy - ry + 20), (172, 600), (182, 470), (170, 330)]], W, WORLD2_H)
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) + (sample(n, xx * 3, yy * 3) - .5) * .5
    cavity = (d < 1) | pipe
    heat = np.clip(1.75 - d, 0, 1) * (d >= 1)
    img += heat[..., None] ** 2 * c("#ff4a10") * 0.85
    halo = np.clip(1 - np.abs(xx - 186) / 30, 0, 1) * ((yy > 124) & (yy < cy - ry + 30))
    img += halo[..., None] * c("#ff3a08") * 0.35
    r = np.random.default_rng(9)
    for _ in range(44):
        x, y = r.uniform(5, 355), r.uniform(420, 1170)
        if cavity[int(y), int(x)] or d[int(y), int(x)] < 1.18:
            continue
        col = c(["#66e0ff", "#c78aff", "#7affb0", "#ffd86a"][r.integers(4)])
        tilt = r.uniform(-1.2, 1.2)
        for off, k in ((-0.7, 0.6), (0.0, 1.0), (0.6, 0.75)):
            a, ln = tilt + off, r.uniform(8, 14) * k
            ux, uy = math.sin(a), -math.cos(a)
            sx, sy = -uy * 2.0, ux * 2.0
            mx, my = x + ux * ln * 0.75, y + uy * ln * 0.75
            poly(img, [(x - sx, y - sy), (mx - sx, my - sy), (x + ux * ln, y + uy * ln),
                       (mx + sx, my + sy), (x + sx, y + sy)], col * 0.6)
            line(img, [(x, y), (x + ux * ln, y + uy * ln)], col, 1)
        glow(img, x, y - 4, 14, col, 0.18)
    return img, cavity, np.clip(d, 0, 1.2)


def magma_colors(x, y, t, depth, flow=1.0):
    """Churning molten rock: domain-warped noise mapped to the lava palette."""
    a = fbm(61, 8, 4)
    b = fbm(63, 8, 4)
    n1 = sample(a, x * 1.1 + t * 13 * flow, y * 1.1 + t * 5 * flow)
    n2 = sample(b, x * 1.3 + n1 * 90, y * 1.3 - t * 19 * flow + n1 * 70)
    veins = 1 - np.abs(n2 - 0.5) * 4
    v = 0.28 + n2 * 0.45 + np.clip(veins, 0, 1) * 0.3 - depth * 0.22
    return apply_palette(LAVA, v)


def bubble(img, x, y, r, rim="#ffe680", inner="#8a1c0a"):
    if r < 1.5:
        disk(img, x, y, 1.5, c(rim))
        return
    disk(img, x, y, r + 1, c(rim))
    disk(img, x + r * 0.08, y + r * 0.1, r - 1, c(inner))
    disk(img, x, y - r * 0.05, r * 0.7, c(inner) * 1.45)
    disk(img, x - r * 0.36, y - r * 0.38, max(1, r * 0.2), c("#fff8d8"))


def scene_2(t):
    base, cavity, depth = world_inside()
    cam_y = lerp(320, 846, smooth(-0.1, 2.7, t))
    zoom = 1.0 + 0.18 * smooth(2.8, 7.2, t)
    y0 = int(max(0, min(WORLD2_H - H, cam_y - H / 2)))
    view = base[y0:y0 + H].copy()
    xx, yy = grid()
    mask = cavity[y0:y0 + H]
    view[mask] = magma_colors(xx[mask], yy[mask] + y0, t, depth[y0:y0 + H][mask])
    cx, cy, rx, ry = CHAMBER
    glow(view, cx, cy - y0, 250, c("#ff6a10"), 0.16 + 0.05 * math.sin(t * 4))
    r = rand(71, 34, 4)
    for i in range(34):
        age = (t * (0.16 + r[i, 2] * 0.14) + r[i, 3]) % 1.0
        x = cx + (r[i, 0] - 0.5) * rx * 1.45 + math.sin(t * 2 + i) * 4
        y = cy + ry * 0.72 - age * ry * 1.38
        rad = (2 + r[i, 1] * 6) * (0.45 + age * 1.15) * smooth(0, 0.12, age)
        if ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 < 0.8:
            bubble(view, x, y - y0, rad)
    # floating rock particles
    r = rand(73, 16, 4)
    for i in range(16):
        x = cx + (r[i, 0] - 0.5) * 290 + math.sin(t * 0.8 + i) * 9
        y = cy - 190 + r[i, 1] * 90 + math.sin(t * 1.7 + i * 2) * 7 - y0
        s = 2 + r[i, 2] * 5
        poly(view, [(x - s, y), (x - s * .3, y - s), (x + s, y - s * .4), (x + s * .5, y + s * .8)],
             c("#160a12"))
        line(view, [(x - s * .5, y + s * .7), (x + s * .6, y + s * .8)], c("#ff8a2a"), 1)
    embers(view, t, 75, 80, 40, 320, cy - 240 - y0, cy - 60 - y0, 34)
    if t > 4.5:  # pressure makes the roof drop pebbles
        r = rand(77, 14, 3)
        for i in range(14):
            age = t - 4.5 - r[i, 0] * 2.5
            if 0 < age < 1.3:
                disk(view, 60 + r[i, 1] * 240, cy - ry + 14 + 90 * age * age - y0, 2.5, c("#24121c"))
    full = np.zeros((WORLD2_H, W, 3), np.float32)
    full[y0:y0 + H] = view
    img = camera(full, zoom, cx + math.sin(t * 0.5) * 6, y0 + H / 2)
    img = shake(img, t, smooth(3.5, 7.0, t) * 1.8)
    if 2.9 < t < 6.6:
        label(img, "MAGMA CHAMBER", 110, 96, 130, 260, t - 2.9)
    if 4.3 < t < 6.6:
        label(img, "DISSOLVED GAS", 246, 148, 218, 300, t - 4.3)
    return img.copy()


# ================================================= 3. pressure builds
def scene_3(t):
    xx, yy = grid()
    scroll = t * 105 + t * t * 5
    wy = yy - scroll
    n = fbm(81, 8, 5)
    mid = W / 2 + np.sin(wy / 130.0) * 38 + (sample(n, wy * 0.5, wy * 0.9) - 0.5) * 26
    half = 52 + (sample(n, wy * 0.8 + 200, xx * 0 + 40) - 0.5) * 36 + smooth(0, 7, t) * 9
    jag = (sample(n, xx * 4, wy * 4) - 0.5) * 17
    dist = np.abs(xx - mid) + jag - half
    img = np.empty((H, W, 3), np.float32)
    strata = sample(n, xx * 0.35, wy * 1.6)
    shade = np.clip((strata * 4.2 + bayer() * 0.5).astype(int), 0, 4)
    for k, col in enumerate(("#140a16", "#22111f", "#321a28", "#452430", "#5c3036")):
        img[shade == k] = c(col)
    speck = sample(fbm(83, 128, 2), xx * 2, wy * 2)
    img[speck > 0.72] *= 1.3
    heat = np.clip(1 - dist / 70, 0, 1) * (dist > 0)
    img += heat[..., None] ** 2 * c("#ff4208") * (0.8 + 0.15 * math.sin(t * 5))
    cracks = np.abs(sample(fbm(85, 16, 3), xx * 1.5, wy * 1.5) - 0.5) < 0.016
    reach = smooth(0.8, 6.5, t) * 115
    crack = cracks & (dist > 0) & (dist < reach)
    img[crack] = c("#ff9a24") * (0.75 + 0.25 * math.sin(t * 9))
    mouth = dist <= 0
    img[mouth] = magma_colors(xx[mouth], yy[mouth] + t * 290, t,
                              np.clip(1 + dist[mouth] / half[mouth], 0, 1) * 0.9, flow=0.4)
    img[(dist > 0) & (dist < 3)] = c("#ffcf4a")
    r = rand(87, 42, 4)
    for i in range(42):
        speed = 80 + r[i, 2] * 105
        y = H + 30 - ((t * speed + r[i, 1] * 700) % (H + 60))
        k = max(0.0, min(1.0, (H - y) / H))
        rad = 1.5 + (4 + r[i, 3] * 17) * k ** 1.6
        iy = int(min(H - 1, max(0, y)))
        room = max(2.0, float(half[iy, 0]) - rad - 7)
        x = float(mid[iy, 0]) + (r[i, 0] * 2 - 1) * room + math.sin(t * 4 + i) * 2
        bubble(img, x, y, rad)
    embers(img, t, 89, 90, 110, 250, 0, H, 260, "#fff0a0")

    # gas volume gauge
    img[196:420, 14:30] *= 0.3
    lvl = smooth(0.2, 6.8, t)
    top = int(416 - lvl * 214)
    img[top:416, 18:26] = apply_palette(LAVA, np.linspace(1, .42, 416 - top))[:, None, :]
    for y in range(206, 416, 21):
        img[y, 16:28] = c("#c9a890")
    text(img, "GAS", 24, 170, 2)
    # magnified inset: bubbles growing inside the melt
    a = smooth(1.0, 1.5, t) * (1 - smooth(5.9, 6.4, t))
    if a > 0:
        ix, iy, ir = 274, 128, int(66 * a)
        inset = np.zeros((ir * 2 + 1, ir * 2 + 1, 3), np.float32)
        gx, gy = np.meshgrid(np.arange(ir * 2 + 1), np.arange(ir * 2 + 1))
        inset[:] = magma_colors(gx * 0.45, gy * 0.45, t * 0.5, 0.35)
        ri = rand(91, 9, 3)
        for i in range(9):
            grow = (t * 0.23 + ri[i, 2]) % 1.0
            bubble(inset, ri[i, 0] * ir * 2, ri[i, 1] * ir * 2 - grow * 18, 2 + grow * 17 * a)
        for i in range(7):  # tiny crystals
            x, y = ri[i, 1] * ir * 2, ri[(i + 3) % 9, 0] * ir * 2 - t * 3
            poly(inset, [(x, y - 5), (x + 4, y), (x, y + 5), (x - 4, y)], c("#b8ffd8") * 0.9)
        inside = (gx - ir) ** 2 + (gy - ir) ** 2 <= ir * ir
        region = img[iy - ir:iy + ir + 1, ix - ir:ix + ir + 1]
        region[inside] = inset[inside]
        ring = (np.abs(np.sqrt((gx - ir) ** 2 + (gy - ir) ** 2) - ir) < 2.2)
        region[ring] = c("#fff2c4")
        line(img, [(ix - ir * 0.7, iy + ir * 0.7), (196, 268)], c("#fff2c4"), 1)
        if a > 0.95:
            text(img, "UP CLOSE", ix, iy + ir + 9, 2, c("#ffe9a8"))
    if 2.2 < t < 5.8:
        label(img, "BUBBLES EXPAND", 254, 422, 196, 372, t - 2.2)
    img = shake(img, t, 0.6 + smooth(2.0, 7.0, t) * 3.0)
    burst = smooth(5.9, 7.0, t)
    if burst > 0:
        glow(img, 180, -30, 200 + 520 * burst, c("#ffd880"), burst * 1.5)
    return img.copy()


# ================================================= 4. the eruption
def ash_column(img, t, x=PX, y=PY + 6, power=1.0):
    """Rising puffs that spread out into an umbrella cloud."""
    dark, lit = c("#1a1118"), c("#8a5a52")
    hot_lit = c("#ff8a30")
    n = 150
    r = rand(101, n, 4)
    items = []
    for i in range(n):
        birth = i * 0.062 - 0.1
        age = t - birth
        if age <= 0:
            continue
        life = 3.4 + r[i, 3]
        if age > life:  # column keeps feeding itself
            age = 1.0 + (age - 1.0) % (life - 1.0)
        rise = 1 - math.exp(-age * 1.25)
        px = x + (r[i, 0] - 0.5) * (18 + 56 * rise) + math.sin(age * 3 + i) * 5
        py = y - rise * (172 + 34 * r[i, 1]) * power
        spread = max(0.0, age - 1.4)
        px += (r[i, 0] - 0.45) * spread * 120
        py -= spread * 6 * (r[i, 1] - 0.3)
        rad = 6 + 22 * min(1.0, age * 0.8) * (0.6 + r[i, 2] * 0.7) + spread * 6
        items.append((age, i, px, py, rad))
    for age, i, px, py, rad in sorted(items, key=lambda a: -a[0]):
        heat = max(0.0, 1 - age * 0.9)
        puff(img, px, py, rad, dark + c("#c2480c") * heat, lit + (hot_lit - lit) * heat,
             (0.1, 1.0), 0.96, i)


def fountain(img, t, x=PX + 2, y=PY + 6, n=420, seed=103, power=1.0):
    r = rand(seed, n, 4)
    life = 1.5 + r[:, 2] * 1.1
    phase = r[:, 3] * life
    age = (t + phase) % life
    born = t - age
    ok = born > 0
    vx = (r[:, 0] - 0.5) * 135 * power
    vy = -(95 + r[:, 1] * 150) * power
    for trail, col in ((0.09, "#8a1a08"), (0.05, "#e8480c"), (0.0, "#ffd24a")):
        a = np.clip(age - trail, 0, None)
        dots(img, x + vx[ok] * a[ok], y + vy[ok] * a[ok] + 95 * a[ok] ** 2, c(col), 2)
    glow(img, x, y - 24, 85, c("#ff6a10"), 0.75 + 0.2 * math.sin(t * 17))


def lava_bombs(img, t):
    r = rand(105, 22, 4)
    for i in range(22):
        start = 0.1 + i * 0.36 + r[i, 0] * 0.3
        age = t - start
        if not 0 < age < 2.6:
            continue
        side = -1 if i % 2 else 1
        vx = side * (30 + r[i, 1] * 70)
        vy = -(130 + r[i, 2] * 130)

        def pos(a):
            return PX + vx * a, PY + vy * a + 105 * a * a
        for k in range(8, 0, -1):
            if age - k * 0.06 < 0.18:
                continue
            px, py = pos(age - k * 0.06)
            puff(img, px, py, 2.5 + k * 0.6, c("#1c1016"), c("#7a3a2c"), alpha=0.55, seed=i + k)
        px, py = pos(age)
        if py < 438:
            glow(img, px, py, 15, c("#ff6a10"), 0.8)
            disk(img, px, py, 2.5 + r[i, 3] * 2, c("#3a0e08"))
            disk(img, px, py, 1.6, c("#ffc040"))


def scene_4(t, boat=True):
    t = max(t, -0.05)

    def extras(img):
        isl.crater_glow(img, t, 1.0)
        ash_column(img, t)
        for start, x0, y0, x1, y1 in ((2.6, 120, 60, 165, 160), (4.9, 250, 50, 208, 150),
                                      (7.1, 140, 80, 110, 190)):
            if 0 <= t - start < 0.28:
                bolt(img, x0, y0, x1, y1, int(start * 10), 1 - (t - start) / 0.4)
        fountain(img, t)
        lava_bombs(img, t)
        isl.lava_streams(img, t, smooth(2.0, 9.0, t) * 0.85)
        if 0.05 < t < 1.3:  # shock wave
            k = (t - 0.05) / 1.25
            xx, yy = grid()
            d = np.sqrt((xx - PX) ** 2 + ((yy - PY) * 1.6) ** 2)
            img[np.abs(d - k * 420) < 6 * (1 - k) + 1] += 190 * (1 - k)

    img = isl.base_scene(t, "eruption", extras=extras)
    img = isl.reflect_sea(img, t, "eruption")
    if boat:
        isl.boat(img, 118 + t * 2, 505, t * 2.5)
    isl.shore(img, t, "eruption")
    isl.village(img, t)
    for i in range(11):
        r = rand(107, 11, 3)[i]
        x = PX - 20 - r[0] * 90 - t * (26 + r[1] * 22)
        y = 300 + r[2] * 90 - t * 6
        if i % 2:
            x = 2 * PX - x
        isl.bird(img, x, y, t * 2, i, 4, "#0d0710")
    isl.foreground(img, t, "eruption")
    embers(img, t, 109, 150, 0, W, 180, H, 30)
    zoom = lerp(1.75, 1.0, smooth(0.2, 3.4, t))
    img = camera(img, zoom, W / 2 + (PX - W / 2) * (1 - smooth(0.2, 3.4, t)),
                 lerp(225, H / 2, smooth(0.2, 3.4, t)) - math.sin(t * 0.3) * 8)
    img = shake(img, t, 9 * math.exp(-max(0, t) * 1.1) + 1.2)
    return img.copy()


# ================================================= 5. the lava flow
WORLD5_H = 1240
SHORE5 = 1010


def channel_x(y):
    k = np.clip((y - 100.0) / 330.0, 0, 1)
    wander = 84 * np.sin(y / 190.0 + 0.5) + 26 * np.sin(y / 67.0)
    return 182 + (wander - 2) * k * k * (3 - 2 * k)


def _tree(img, x, y, s, col):
    img[int(y - s):int(y + 3), max(0, int(x - 1)):max(0, int(x + 2))] = col
    for k, (dy, w) in enumerate(((0.35, 0.55), (0.7, 0.44), (1.05, 0.33), (1.38, 0.21))):
        top = y - s * (dy + 0.5)
        poly(img, [(x - s * w, y - s * dy), (x, top), (x + s * w, y - s * dy)], col * (1 + k * 0.08))


@lru_cache(maxsize=1)
def world_slope():
    img = np.zeros((WORLD5_H, W, 3), np.float32)
    img[:330] = vgrad(((0, "#0a0610"), (.55, "#361018"), (1, "#a03a1a")), W, 330)
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(WORLD5_H, dtype=np.float32))
    peak = poly_mask([[(0, 300), (90, 190), (158, 92), (182, 104), (206, 90), (270, 180),
                       (360, 262), (360, 340), (0, 340)]], W, WORLD5_H)
    n = fbm(111, 8, 5)
    ang = np.arctan2(xx - 182, yy - 60)
    gully = sample(n, ang * 190 + sample(n, xx, yy) * 30, yy * 0.2)
    face = np.clip(((gully - 0.25) * 6.5 + bayer(W, WORLD5_H) * 0.7).astype(int), 0, 3)
    for k, col in enumerate(("#150b1a", "#241228", "#3a1a30", "#582532")):
        img[peak & (face == k)] = c(col)
    img[peak] += np.clip(1 - np.hypot(xx[peak] - 182, yy[peak] - 96) / 120, 0, 1)[:, None] ** 2 * c("#ff4a10")
    ridge = (sample(n, xx, yy * 0.3) - 0.5) * 34
    ground = yy + ridge > 292
    rough = sample(n, xx * 2.2, yy * 3.4)
    shade = np.clip(((rough - 0.25) * 6 + bayer(W, WORLD5_H) * 0.6).astype(int), 0, 3)
    for k, col in enumerate(("#130c18", "#22141f", "#34202a", "#4a2c30")):
        img[ground & (shade == k)] = c(col)
    moss = sample(fbm(113, 32, 3), xx, yy)
    img[ground & (moss > 0.6) & (yy > 420) & (yy < SHORE5 - 40)] = c("#173a2c")
    sea = yy + ridge * 0.5 > SHORE5
    img[sea] = c("#14223c")
    img[sea & (sample(n, xx * 0.8, yy * 9) > 0.66)] = c("#27486a")
    img[sea & (yy + ridge * 0.5 < SHORE5 + 6)] = c("#c8d8e0")
    return img


@lru_cache(maxsize=1)
def forest():
    r = np.random.default_rng(17)
    out = []
    while len(out) < 190:
        x, y = r.uniform(0, 360), r.uniform(400, SHORE5 - 14)
        if abs(x - channel_x(y)) > 46:
            out.append((x, y, r.uniform(13, 30), r.random()))
    return sorted(out, key=lambda a: a[1])


def flames(img, x, y, t, s, seed):
    for i in range(6):
        ph = (t * 2.1 + i / 6 + seed) % 1.0
        px = x + math.sin(t * 9 + i * 2 + seed * 7) * s * 0.18
        py = y - ph * s * 1.3
        disk(img, px, py, s * 0.26 * (1 - ph) + 1, c("#ff5a10") if ph > 0.45 else c("#ffb428"))
    disk(img, x, y - s * 0.2, s * 0.14, c("#fff2a0"))
    glow(img, x, y - s * 0.4, s * 1.5, c("#ff5a10"), 0.4)


def steam(img, t, x, y, strength, seed, rise=130, spread=70):
    for i in range(18):
        age = (t * 0.42 + i / 18 + seed) % 1.0
        px = x + math.sin(i * 12.9) * spread * age + math.sin(age * 6 + i) * 8
        py = y - age * rise
        puff(img, px, py, 5 + age * 30, c("#8f8aa0"), c("#fff2ea"), (-0.2, 0.9),
             strength * (1 - age) * 0.85, i + int(seed * 100))


def scene_5(t):
    img = world_slope().copy()
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(WORLD5_H, dtype=np.float32))
    cam_y = lerp(330, 960, smooth(0.3, 8.6, t))
    y0 = int(max(0, min(WORLD5_H - H, cam_y - H / 2)))
    front = min(SHORE5 + 16, 420 + t * 92 + 60)
    band = slice(max(0, y0 - 40), min(WORLD5_H, y0 + H + 40))
    bx, by, view = xx[band], yy[band], img[band]
    n = fbm(115, 8, 4)
    width = 20 + (sample(n, by * 0.9, by * 0.4) - 0.5) * 26 + np.clip((by - 300) / 34, 0, 24)
    width *= np.clip((by - 90) / 270, 0.18, 1) * np.clip((front - by) / 46, 0, 1) ** 0.5
    d = np.abs(bx - channel_x(by) + (sample(n, bx * 3, by * 3) - 0.5) * 13)
    lava = (d < width) & (by > 100)
    near = np.clip(1 - (d - width) / 60, 0, 1) * (~lava) * np.clip((front + 20 - by) / 70, 0, 1) * (by > 100)
    view += near[..., None] ** 2.2 * c("#ff4006") * 0.75
    lx, ly = bx[lava], by[lava]
    depth = d[lava] / np.maximum(width[lava], 1)
    melt = magma_colors(lx * 1.2, ly * 0.8 - t * 58, t, depth * 0.55, flow=0.25)
    plates = sample(fbm(117, 16, 3), lx * 1.6, ly * 1.6 - t * 74)
    crust = (plates > 0.56 - depth * 0.2 + 0.1) & (ly > 380)
    melt[crust] = c("#2a0d0e")
    melt[crust & (plates < 0.63 - depth * 0.2 + 0.1)] = c("#8a2408")
    view[lava] = melt
    for x, y, s, seed in forest():
        if not y0 - 40 < y < y0 + H + 60:
            continue
        burning = y < front - 20 and abs(x - channel_x(y)) < 88
        _tree(img, x, y, s, c("#1a0a0c") if burning else c("#0d241f") * (0.85 + seed * 0.5))
        if burning:
            flames(img, x, y - s * 0.8, t, s * 0.9, seed)
    fx = float(channel_x(min(front, SHORE5)))
    glow(img, fx, min(front, SHORE5) - 8, 90, c("#ff7a18"), 0.45)
    if front >= SHORE5 - 6:
        k = smooth(5.3, 6.4, t)
        steam(img, t, fx - 26, SHORE5 + 6, k, 0.13, 190, 90)
        steam(img, t, fx + 24, SHORE5 + 10, k, 0.57, 160, 80)
        embers(img, t, 119, 60, fx - 60, fx + 60, SHORE5 - 90, SHORE5 + 8, 90, "#ffe08a", 2)
    steam(img, t * 0.7, float(channel_x(560)) + 40, 566, 0.3, 0.33, 90, 30)
    glow(img, 182, 100, 70, c("#ff6a10"), 1.0)
    for i in range(14):
        age = (t * 0.3 + i / 14) % 1.0
        puff(img, 182 + math.sin(i * 7.1) * 50 * age + 40 * age, 96 - age * 130, 9 + age * 30,
             c("#1a1016"), c("#9a4a30"), alpha=0.9 * (1 - age * 0.6), seed=i)
    out = img[y0:y0 + H].copy()
    embers(out, t, 121, 130, 0, W, 0, H, 55)
    for i in range(12):  # low drifting smoke
        x = (i * 61 + t * (9 + i % 4 * 3)) % (W + 120) - 60
        puff(out, x, 40 + (i * 137) % 560, 17 + i % 3 * 8, c("#160e18"), c("#4a2a2c"),
             alpha=0.22, seed=200 + i)
    out = camera(out, 1.0 + 0.12 * smooth(5.0, 9.0, t),
                 lerp(W / 2, float(channel_x(SHORE5)), smooth(5.0, 9.0, t)), lerp(H / 2, 370, smooth(5.0, 9.0, t)))
    return shake(out, t, 0.7).copy()


# ================================================= 6. the ash cloud
def sky_ash(img, t, cover):
    """A front of ash rolling across the sky from the volcano."""
    r = rand(131, 110, 4)
    for i in range(110):
        reach = r[i, 0]
        if reach > cover:
            continue
        side = -1 if i % 2 else 1
        x = PX + side * reach * 250 + math.sin(t * 0.7 + i) * 7
        y = 15 + r[i, 1] * 150 + reach * 50 * r[i, 2]
        rad = (20 + r[i, 3] * 30) * smooth(0, 0.18, cover - reach)
        puff(img, x, y, rad, c("#222026"), c("#776a6a"), (0.0, 1.0), 0.94, i)


def falling_ash(img, t, n, seed, speed=34.0, size=1, wind=16.0, color="#c9c4c2"):
    r = rand(seed, n, 4)
    ys = (r[:, 1] * H + t * speed * (0.6 + r[:, 2])) % H
    xs = (r[:, 0] * W + t * wind + np.sin(t * 1.5 + r[:, 3] * 9) * 7) % W
    dots(img, xs, ys, c(color), size)


def scene_6_wide(t):
    cover = smooth(-0.4, 4.6, t) * 1.05
    dim = smooth(0.4, 3.8, t)

    def extras(img):
        sky_ash(img, t, cover)
        isl.crater_glow(img, t, 0.7)
        ash_column(img, t + 6.0, power=0.95)
        isl.lava_streams(img, t, 0.9)

    a = isl.base_scene(t, "sunset", sun_shift=t * 9, extras=extras)
    b = isl.base_scene(t, "ashen", extras=extras)
    img = a * (1 - dim) + b * dim
    mood = "sunset" if dim < 0.5 else "ashen"
    img = isl.reflect_sea(img, t, mood)
    isl.shore(img, t, "ashen", ash=dim * 0.7)
    isl.village(img, t, ash=dim)
    isl.foreground(img, t, "ashen", ash=dim * 0.35)
    falling_ash(img, t, int(420 * dim), 133)
    return camera(img, 1.0 + 0.1 * smooth(0, 4.6, t), W / 2, H / 2 - 20 * smooth(0, 4.6, t))


def _house(img, x, y, w, h, wall, roof, layer, t):
    img[y - h:y, x:x + w] = c(wall)
    for yy in range(y - h + 5, y, 6):
        img[yy, x:x + w] = c(wall) * 0.82
    ridge = y - h - int(w * 0.34)
    poly(img, [(x - 9, y - h), (x + w * 0.5, ridge), (x + w + 9, y - h)], c(roof))
    for k in range(3):
        yk = y - h - 4 - k * 6
        inset = (y - h - yk) * (w * 0.5 + 9) / max(1, y - h - ridge)
        line(img, [(x - 9 + inset, yk), (x + w + 9 - inset, yk)], c(roof) * 0.75, 1)
    if layer > 0.3:  # ash piling up on the roof
        line(img, [(x - 9, y - h), (x + w * 0.5, ridge), (x + w + 9, y - h)], c("#b6b1b1"), int(layer))
    for wx in (x + 10, x + w - 24):
        flick = 0.9 + 0.1 * math.sin(t * 6 + wx)
        img[y - h + 14:y - h + 30, wx:wx + 14] = c("#ffcf66") * flick
        img[y - h + 14:y - h + 30, wx + 6:wx + 8] = c(wall) * 0.6
        img[y - h + 21:y - h + 23, wx:wx + 14] = c(wall) * 0.6
        glow(img, wx + 7, y - h + 22, 34, c("#ff9a30"), 0.25)
        img[y - h + 30:y - h + 30 + int(layer), wx - 2:wx + 16] = c("#b6b1b1")
    img[y - 30:y, x + w // 2 - 8:x + w // 2 + 8] = c("#2a1a20")


def scene_6_close(t):
    """Rooftops, road and plants under falling ash."""
    dark = smooth(4.0, 9.0, t)
    img = vgrad(((0, "#1b1a20"), (.55, "#4a4248"), (1, "#7c6258")), W, H)
    for i in range(16):
        x = (i * 83 + t * 7) % (W + 160) - 80
        puff(img, x, 30 + (i * 47) % 190, 36 + i % 4 * 9, c("#24222a"), c("#6a5e60"),
             alpha=0.8, seed=300 + i)
    poly(img, [(-10, 392), (70, 320), (150, 236), (168, 244), (184, 232), (252, 318), (370, 402),
               (370, 430), (-10, 430)], c("#352e3a"))
    glow(img, 168, 236, 46, c("#ff5a18"), 0.5)
    img[410:H] = c("#3d383b")
    poly(img, [(146, 448), (214, 448), (360, 640), (0, 640)], c("#2a272c"))
    for k in range(6):
        u = ((k / 6 + t * 0.012) % 1.0) ** 1.6
        y = 452 + u * 188
        poly(img, [(179 - u * 3, y), (181 + u * 3, y), (181 + u * 5, y + 5 + u * 18),
                   (179 - u * 5, y + 5 + u * 18)], c("#b9a46a"))
    layer = 1 + smooth(3.5, 9.0, t) * 6
    _house(img, 16, 470, 92, 72, "#5a3a4a", "#7a352f", layer, t)
    _house(img, 250, 462, 86, 66, "#3f4a5a", "#6a3a42", layer, t)
    _house(img, 104, 446, 50, 40, "#564636", "#5a2e2c", layer * 0.6, t)
    for x in (128, 232):  # street lamps
        img[388:470, x:x + 3] = c("#17141a")
        disk(img, x + 1, 386, 5, c("#ffe29a"))
        glow(img, x + 1, 388, 44, c("#ffc45a"), 0.55)
        poly(img, [(x + 1, 390), (x - 24, 478), (x + 27, 478)], c("#ffd98a"), 0.09)
    cx = 196 - smooth(3.8, 9.0, t) * 10
    cy = 484 + smooth(3.8, 9.0, t) * 22
    for dx in (-19, 19):
        poly(img, [(cx + dx, cy + 8), (cx + dx * 4.5 - 30, 640), (cx + dx * 4.5 + 30, 640)],
             c("#ffeeb0"), 0.13)
    poly(img, [(cx - 30, cy - 6), (cx - 20, cy - 26), (cx + 20, cy - 26), (cx + 30, cy - 6)],
         c("#22303f"))
    img[int(cy - 6):int(cy + 14), int(cx - 32):int(cx + 32)] = c("#7a2a30")
    for dx in (-22, 22):
        disk(img, cx + dx, cy + 4, 4, c("#fff6c8"))
        glow(img, cx + dx, cy + 4, 24, c("#ffe8a0"), 0.7)
        disk(img, cx + dx, cy + 16, 6, c("#101014"))
    ellipse(img, cx, cy - 26, 21, 2 + layer * 0.5, c("#b6b1b1"))
    isl.palm(img, 34, 640, 178, t, 0.7, 3, "#121014", "#4e4a50")
    isl.palm(img, 336, 640, 150, t, -0.8, 6, "#121014", "#4e4a50")
    for i in range(46):  # ash-dusted shrubs
        x = (i * 23) % 130 if i % 2 else 230 + (i * 31) % 130
        y = 590 + (i * 13) % 56
        disk(img, x, y, 9 + i % 5, c("#1e2a26"))
        ellipse(img, x - 1, y - 6 - i % 4, 7, 1 + layer * 0.35, c("#918d8d"))
    haze = 0.1 + dark * 0.3
    img = img * (1 - haze) + c("#5d5557") * haze
    falling_ash(img, t, 520, 135, 40, 1)
    falling_ash(img, t, 120, 137, 66, 2, 24)
    falling_ash(img, t, 26, 139, 105, 3, 34, "#a8a2a2")
    return camera(img, 1.0 + 0.08 * smooth(4.0, 9.2, t), W / 2, 400)


def scene_6(t):
    k = smooth(3.7, 4.5, t)
    if k <= 0:
        return scene_6_wide(t)
    if k >= 1:
        return scene_6_close(t)
    off = int(k * H)
    return np.concatenate([scene_6_wide(t), scene_6_close(t)], 0)[off:off + H].copy()


# ================================================= 7. after the eruption
AW, AH = 520, 900


@lru_cache(maxsize=1)
def aerial():
    xx, yy = np.meshgrid(np.arange(AW, dtype=np.float32), np.arange(AH, dtype=np.float32))
    n = fbm(141, 8, 5)
    warp = sample(n, xx * 1.2, yy * 1.2) * 70
    ripple = sample(fbm(143, 16, 3), xx * 0.7 + warp, yy * 2.6 + warp)
    shade = np.clip(((ripple - 0.2) * 7 + bayer(AW, AH) * 0.6).astype(int), 0, 4)
    img = np.zeros((AH, AW, 3), np.float32)
    for k, col in enumerate(("#121016", "#1d1a22", "#2a2630", "#3a353e", "#55505a")):
        img[shade == k] = c(col)
    veg = sample(fbm(145, 8, 4), xx * 0.9, yy * 0.9)
    green = veg > 0.64
    canopy = sample(fbm(147, 64, 2), xx * 1.5, yy * 1.5)
    img[green] = c("#243a2c")
    img[green & (canopy > 0.55)] = c("#3a5838")
    img[(veg > 0.6) & ~green & (canopy > 0.5)] = c("#5a4630")
    coast = 84 + 40 * np.sin(yy / 170 + 1.0) + (sample(n, xx * 2, yy * 2) - 0.5) * 34
    sea = xx < coast
    img[sea] = c("#163a5a")
    img[sea & (sample(n, xx * 0.7, yy * 8) > 0.66)] = c("#2a6488")
    img[sea & (xx > coast - 6)] = c("#d8ecec")
    channels = []
    for x_start, amp, ph, w in ((160, 34, 0.4, 13), (318, 30, 2.4, 9), (438, 26, 4.1, 6)):
        d = np.abs(xx - (x_start + amp * np.sin(yy / 140 + ph) + 22 * np.sin(yy / 47 + ph))
                   + (sample(n, xx * 3, yy * 3) - 0.5) * 12)
        channels.append((d, w))
    r = np.random.default_rng(23)
    for _ in range(110):  # burnt trunks
        x, y = r.uniform(0, AW), r.uniform(0, AH)
        line(img, [(x, y), (x + r.uniform(-3, 3), y - r.uniform(7, 15))], c("#06040a"), 2)
        line(img, [(x + 1, y), (x + 14, y + 3)], c("#0b0910"), 1)
    return img, channels


def scene_7_air(t):
    base, channels = aerial()
    img = base.copy()
    cool = smooth(0.0, 5.0, t)
    crawl = sample(fbm(149, 32, 3), *np.meshgrid(np.arange(AW), np.arange(AH) - t * 16))
    for d, w in channels:
        near = np.clip(1 - (d - w) / 34, 0, 1) * (d >= w)
        img += near[..., None] ** 2 * c("#ff3a08") * (0.55 - cool * 0.3)
        core = d < w
        col = apply_palette(LAVA, 0.82 - d[core] / w * 0.4 - (crawl[core] - 0.4) * 0.8 - cool * 0.16)
        col[crawl[core] > 0.62] = c("#2a0e10")
        img[core] = col
    for i, (x, y) in enumerate(((110, 640), (300, 520), (420, 700), (200, 330), (380, 260))):
        steam(img, t * 0.8, x, y, 0.55, i * 0.19, 110, 40)
    cam_y = lerp(590, 360, smooth(-0.3, 4.6, t))
    cam_x = lerp(215, 300, smooth(-0.3, 4.6, t))
    out = camera(img, 1.05, cam_x, cam_y)
    # thinning smoke overhead, parallax
    for i in range(9):
        x = (i * 97 - t * (24 + i % 3 * 10)) % (W + 200) - 100
        y = (i * 151 + t * 30) % (H + 100) - 50
        puff(out, x, y, 24 + i % 3 * 12, c("#4a444e"), c("#b09a94"), alpha=0.25, seed=400 + i)
    falling_ash(out, t, 90, 151, 18, 1)
    glow(out, 340, 0, 260, c("#ff9a5a"), 0.18 + 0.25 * cool)
    return out


@lru_cache(maxsize=1)
def rock_cells():
    """Voronoi plates for the close-up of new rock."""
    r = np.random.default_rng(29)
    xx, yy = grid()
    jx = xx + (sample(fbm(153, 16, 3), xx * 2, yy * 2) - 0.5) * 20
    jy = yy + (sample(fbm(155, 16, 3), xx * 2, yy * 2) - 0.5) * 20
    pts = [((i + r.uniform(0.1, 0.9)) * 76 - 20, (j + r.uniform(0.1, 0.9)) * 72 - 20)
           for i in range(6) for j in range(10)]
    d1 = np.full((H, W), 1e9, np.float32)
    d2 = d1.copy()
    owner = np.zeros((H, W), np.int32)
    for k, (px, py) in enumerate(pts):
        d = np.hypot(jx - px, jy - py)
        closer = d < d1
        d2 = np.where(closer, d1, np.minimum(d2, d))
        owner[closer] = k
        d1 = np.where(closer, d, d1)
    cx = np.array([p[0] for p in pts])[owner]
    cy = np.array([p[1] for p in pts])[owner]
    bump = np.clip(0.55 - ((xx - cx) + (yy - cy)) / 90, 0, 1)
    grain = sample(fbm(157, 128, 2), xx * 2, yy * 2)
    shade = np.clip((bump * 3.4 + (grain - 0.5) * 2.2).astype(int), 0, 4)
    img = np.zeros((H, W, 3), np.float32)
    for k, col in enumerate(("#110e14", "#1c1820", "#2a242e", "#3c343e", "#5a4e56")):
        img[shade == k] = c(col)
    return img, d2 - d1


def scene_7_close(t):
    base, edge = rock_cells()
    img = base.copy()
    cool = smooth(3.6, 7.2, t)
    xx, yy = grid()
    flick = sample(fbm(159, 16, 3), xx + t * 9, yy - t * 6)
    heat = 1.05 - cool * 0.78 + (flick - 0.5) * 0.7 - (1 - yy / H) * 0.22
    crack = edge < 5.5 * (1 - cool * 0.5)
    img[crack] = apply_palette(LAVA, heat[crack])
    soft = np.clip(1 - edge / 22, 0, 1) * ~crack
    img += soft[..., None] ** 2 * c("#ff4208") * (0.7 * (1 - cool))
    for i, (x, y) in enumerate(((80, 420), (262, 300), (196, 540))):
        steam(img, t * 0.6, x, y, 0.42, i * 0.31, 190, 36)
    embers(img, t, 161, int(70 * (1 - cool)) + 6, 0, W, 100, H, 24)
    out = camera(img, 1.0 + 0.22 * smooth(3.5, 7.2, t), W / 2, H / 2)
    if 4.6 < t < 6.8:
        label(out, "NEW ROCK", 180, 112, 180, 250, t - 4.6)
    return out


def scene_7(t):
    k = smooth(3.55, 4.25, t)
    if k <= 0:
        return scene_7_air(t)
    if k >= 1:
        return scene_7_close(t)
    a, b = scene_7_air(t), scene_7_close(t)
    xx, yy = grid()
    d = np.hypot(xx - W / 2, yy - H / 2)
    return np.where((d < k * 390 + bayer() * 40)[..., None], b, a)


# ================================================= 8. a new landscape
def _sprout(img, x, y, g, t, seed, flower):
    if g <= 0:
        return
    hgt = 18 + 74 * (seed % 0.37) / 0.37
    top_y = y - hgt * g
    bend = math.sin(t * 2.3 + seed * 20) * 4 * g
    mid = (x + bend * 0.4, (y + top_y) / 2)
    line(img, [(x, y), mid, (x + bend, top_y)], c("#3f8a3a"), 3)
    for k, (frac, side) in enumerate(((0.35, -1), (0.55, 1), (0.8, -1), (0.95, 1))):
        if g < frac * 0.8:
            continue
        ly = y - hgt * frac * g
        lx = x + bend * frac
        length = 16 * min(1.0, (g - frac * 0.8) * 3) * (1.1 - frac * 0.4)
        leaf = [(lx, ly), (lx + side * length * 0.5, ly - length * 0.55),
                (lx + side * length, ly - length * 0.3), (lx + side * length * 0.5, ly + length * 0.1)]
        poly(img, leaf, c("#6ec24a") if k % 2 else c("#4ea642"))
        line(img, [(lx, ly), (lx + side * length * 0.9, ly - length * 0.3)], c("#c8f08a"), 1)
    if flower and g > 0.82:
        s = (g - 0.82) / 0.18 * 5
        col = c(["#ff7aa8", "#ffd84a", "#ffffff", "#c79aff"][int(seed * 97) % 4])
        for a in range(5):
            ang = a * 1.2566 + t * 0.4
            disk(img, x + bend + math.cos(ang) * s, top_y + math.sin(ang) * s, s * 0.65, col)
        disk(img, x + bend, top_y, s * 0.5, c("#ffb020"))


def scene_8_growth(t):
    light = smooth(-0.3, 2.6, t)
    img = vgrad(((0, "#2c3a58"), (.6, "#6a7f9c"), (1, "#b8c0c4")), W, H)
    img = img * (1 - light * 0.8) + vgrad(((0, "#3f6cc0"), (.55, "#ffc4a8"), (1, "#ffe8a0")), W, H) * light * 0.8
    glow(img, 280, 360 - light * 160, 180, c("#ffd070"), light)
    disk(img, 280, 360 - light * 160, 22, c("#fff6c0"), light)
    for i in range(12):
        x = (i * 71 + t * 70) % (W + 160) - 80
        puff(img, x, 30 + (i * 29) % 130, 30 + i % 3 * 8, c("#46506a"), c("#c8d0dc"),
             alpha=0.95 - light * 0.55, seed=500 + i)
    poly(img, [(-10, 440), (60, 390), (150, 292), (170, 300), (188, 290), (262, 376), (370, 444)],
         c("#3c4668") * (1 - light) + c("#5a6a86") * light)
    ground = [(-10, 452), (60, 430), (140, 446), (230, 424), (300, 442), (370, 428), (370, 650), (-10, 650)]
    mask = poly_mask([ground])
    xx, yy = grid()
    soil = sample(fbm(163, 32, 4), xx * 2, yy * 2)
    for lo, col in ((0.0, "#1a1218"), (0.42, "#2a1c20"), (0.55, "#3e2a28"), (0.68, "#5a4034")):
        img[mask & (soil >= lo)] = c(col)
    rg = rand(175, 520, 3)
    for i in range(520):  # grass spreading first
        x, y = rg[i, 0] * W, 450 + rg[i, 1] * 190
        g = smooth(rg[i, 2] * 1.6, rg[i, 2] * 1.6 + 0.8, t)
        if g > 0:
            sway = math.sin(t * 2 + i) * 2
            col = c("#5aa83e") if i % 3 else c("#8ad052")
            line(img, [(x - 3, y - 7 * g), (x, y), (x + sway, y - 11 * g)], col, 1)
    r = rand(165, 80, 4)
    order = np.argsort(r[:, 1])
    for i in order:
        x = 8 + r[i, 0] * 344
        y = 452 + r[i, 1] * 180
        g = smooth(r[i, 2] * 1.1 - 0.2, r[i, 2] * 1.1 + 1.2, t)
        _sprout(img, x, y, g, t, float(r[i, 3]), i % 3 == 0)
    rain = 1 - smooth(1.6, 2.9, t)
    if rain > 0:
        rr = rand(167, 260, 3)
        for i in range(int(260 * rain)):
            x = (rr[i, 0] * (W + 80) - t * 60) % (W + 80) - 20
            y = (rr[i, 1] * H + t * (430 + rr[i, 2] * 150)) % H
            line(img, [(x, y), (x - 2, y + 11)], c("#cfe4ff"), 1, 0.65)
            if i % 4 == 0:
                gy = 450 + rr[i, 2] * 180
                ph = (t * 3 + rr[i, 0]) % 1.0
                line(img, [(x - 5 * ph, gy - 2 * ph), (x, gy), (x + 5 * ph, gy - 2 * ph)],
                     c("#dcecff"), 1, 1 - ph)
    return camera(img, 1.12 - 0.12 * smooth(0, 2.6, t), W / 2, H / 2 + 20)


def rainbow(img, alpha):
    xx, yy = grid()
    d = np.hypot(xx - 170, yy - 470)
    for k, col in enumerate(("#ff5a6a", "#ff9a3a", "#ffe23a", "#5ad86a", "#4aa8ff", "#8a6aff")):
        m = (np.abs(d - (318 - k * 5)) < 2.6) & (yy < isl.HORIZON)
        img[m] = img[m] * (1 - alpha) + c(col) * alpha


def scene_8_reveal(t):
    rise = smooth(2.1, 4.6, t)

    def extras(img):
        rainbow(img, 0.4 * smooth(2.4, 3.6, t))
        isl.smoke_column(img, t, 0.28, glow_col="#ffd0a0", height=130)
        for i, (x, y) in enumerate(((132, 330), (228, 352))):
            steam(img, t * 0.5, x, y, 0.22, i * 0.4, 70, 20)

    img = isl.base_scene(t, "sunrise", extras=extras)
    img = isl.reflect_sea(img, t, "sunrise")
    isl.boat(img, 80 + t * 9, 502, t)
    isl.shore(img, t, "sunrise")
    isl.village(img, t, lit=False)
    for i in range(12):
        r = rand(169, 12, 3)[i]
        x = -40 + t * 36 + i * 15 + r[0] * 30
        y = 150 + r[1] * 90 + math.sin(t * 2 + i) * 5
        isl.bird(img, x, y, t, i, 3 + r[2] * 3, "#22305a")
    isl.foreground(img, t, "sunrise")
    return camera(img, lerp(1.45, 1.0, rise), lerp(150, W / 2, rise), lerp(440, H / 2, rise))


def scene_8(t):
    k = smooth(1.95, 2.6, t)
    if k <= 0:
        img = scene_8_growth(t)
    elif k >= 1:
        img = scene_8_reveal(t)
    else:
        img = push(scene_8_reveal(t), scene_8_growth(t), 1 - k)  # the camera rises
    img = img.copy()
    a = smooth(2.6, 3.2, t)
    if a > 0:
        for s, y, sc, col in (("THE EARTH IS", 66, 4, "#fff6e0"), ("ALWAYS", 106, 6, "#ffe06a"),
                              ("CHANGING.", 156, 5, "#fff6e0")):
            text(img, s, W / 2, y, sc, c(col), alpha=a)
    return img


SCENES = [(0.0, scene_1), (7.0, scene_2), (14.0, scene_3), (21.0, scene_4),
          (30.0, scene_5), (39.0, scene_6), (48.0, scene_7), (55.0, scene_8)]
DURATION = 60.0
