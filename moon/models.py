"""Voxel models: planets, the city, the coast and the animals."""
import math
from functools import lru_cache

import numpy as np
from global_land_mask import globe
from scipy import ndimage

from engine import M


# ------------------------------------------------------------------ helpers
@lru_cache(maxsize=16)
def noise3(seed, size=64):
    """Tileable 3D value noise in 0..1 with a few octaves."""
    rng = np.random.default_rng(seed)
    out = np.zeros((size,) * 3, np.float32)
    for cells, amp in ((4, 1.0), (8, 0.55), (16, 0.3), (32, 0.16)):
        base = rng.random((cells,) * 3).astype(np.float32)
        out += amp * ndimage.zoom(base, size / cells, order=1, mode="grid-wrap", grid_mode=True)
    out -= out.min()
    return out / out.max()


def sample3(seed, x, y, z):
    n = noise3(seed)
    s = n.shape[0]
    return n[np.floor(x).astype(int) % s, np.floor(y).astype(int) % s, np.floor(z).astype(int) % s]


def box(g, x0, y0, z0, x1, y1, z1, mat):
    nx, ny, nz = g.shape
    g[max(0, int(x0)):min(nx, int(x1)), max(0, int(y0)):min(ny, int(y1)),
      max(0, int(z0)):min(nz, int(z1))] = mat


def ball(g, cx, cy, cz, rx, ry, rz, mat):
    nx, ny, nz = g.shape
    x0, x1 = max(0, int(cx - rx)), min(nx, int(cx + rx) + 2)
    y0, y1 = max(0, int(cy - ry)), min(ny, int(cy + ry) + 2)
    z0, z1 = max(0, int(cz - rz)), min(nz, int(cz + rz) + 2)
    if x0 >= x1 or y0 >= y1 or z0 >= z1:
        return
    x, y, z = np.ogrid[x0:x1, y0:y1, z0:z1]
    m = ((x + .5 - cx) / rx) ** 2 + ((y + .5 - cy) / ry) ** 2 + ((z + .5 - cz) / rz) ** 2 <= 1
    g[x0:x1, y0:y1, z0:z1][m] = mat


def empty(x, y, z):
    return np.zeros((x, y, z), np.uint8)


def _centres(n):
    c = np.arange(n, dtype=np.float32) + 0.5 - n / 2
    return np.meshgrid(c, c, c, indexing="ij")


# ------------------------------------------------------------------ Earth
TW, TH = 720, 360


@lru_cache(maxsize=1)
def earth_texture():
    """Equirectangular land mask and distance to the coast (real geography)."""
    lat = 90 - (np.arange(TH) + 0.5) * 180 / TH
    lon = -180 + (np.arange(TW) + 0.5) * 360 / TW
    LON, LAT = np.meshgrid(lon, lat)
    land = globe.is_land(LAT, LON)
    off = ndimage.distance_transform_edt(~land)
    return land, off


def _in(lat, lon, a, b, c, d):
    return (lat >= a) & (lat <= b) & (lon >= c) & (lon <= d)


@lru_cache(maxsize=4)
def earth(R=44, cut=False):
    n = 2 * R + 6
    x, y, z = _centres(n)
    r = np.sqrt(x * x + y * y + z * z)
    lat = np.degrees(np.arcsin(np.clip(y / np.maximum(r, 1e-6), -1, 1)))
    lon = np.degrees(np.arctan2(x, z))
    land_t, off_t = earth_texture()
    ty = np.clip(((90 - lat) / 180 * TH).astype(int), 0, TH - 1)
    tx = ((lon + 180) / 360 * TW).astype(int) % TW
    land, off = land_t[ty, tx], off_t[ty, tx]
    var = sample3(3, x * 1.3 + 9, y * 1.3, z * 1.3)
    var2 = sample3(4, x * 2.6, y * 2.6 + 5, z * 2.6)

    g = empty(n, n, n)
    sea = r <= R
    g[sea] = M("#0a3f8f")
    g[sea & (off < 9)] = M("#1258ae")
    g[sea & (off < 2.6)] = M("#1f86c8")
    g[sea & (var > 0.66) & (off > 9)] = M("#0c4aa0")

    lm = land & (r <= R + 0.9)
    g[lm] = M("#3f8f3a")
    g[lm & (var > 0.52)] = M("#59a243")
    g[lm & (var < 0.38)] = M("#2f7634")
    g[lm & (np.abs(lat) < 16) & (var < 0.6)] = M("#1f7a37")
    desert = (_in(lat, lon, 14, 32, -16, 35) | _in(lat, lon, 15, 31, 36, 58) |
              _in(lat, lon, -30, -19, 117, 144) | _in(lat, lon, 36, 46, 55, 110) |
              _in(lat, lon, -28, -18, 14, 25) | _in(lat, lon, 25, 38, -116, -102))
    g[lm & desert] = M("#d2b06a")
    g[lm & desert & (var2 > 0.55)] = M("#c29a55")
    g[lm & (np.abs(lat) > 55)] = M("#6f8466")
    ice = (np.abs(lat) > 68) | _in(lat, lon, 60, 90, -60, -18)
    g[lm & ice] = M("#e8f2ff")
    g[sea & (np.abs(lat) > 79)] = M("#d5e8fb")

    high = (_in(lat, lon, 27, 38, 72, 100) | _in(lat, lon, -45, 5, -76, -66) |
            _in(lat, lon, 35, 55, -122, -106))
    peak = land & high & (r > R) & (r <= R + 2.2) & (var2 > 0.56)
    g[peak] = M("#8c7a63")
    g[peak & (r > R + 1.5)] = M("#eef4ff")

    city = lm & (off == 0) & (np.abs(lat) < 58) & (var2 > 0.64) & ~desert & (r > R - 0.6)
    g[city] = M("#4d8a46", night=3.0)

    if cut:
        k = r / R
        inner = r <= R - 1.6
        g[inner] = M("#a8381e", emit=0.35)
        g[inner & (var > 0.55)] = M("#c24a22", emit=0.45)
        g[k < 0.56] = M("#ff8c1a", emit=1.3)
        g[(k < 0.56) & (var2 > 0.55)] = M("#ffab2e", emit=1.5)
        g[k < 0.23] = M("#fff3b0", emit=2.6)
        g[(x > 0) & (y > 0) & (z > 0)] = 0
    return g


@lru_cache(maxsize=4)
def clouds(R=44):
    n = 2 * R + 14
    x, y, z = _centres(n)
    r = np.sqrt(x * x + y * y + z * z)
    shell = (r > R + 2.4) & (r <= R + 3.6)
    v = sample3(11, x * 0.9, y * 2.0, z * 0.9)
    g = empty(n, n, n)
    g[shell & (v > 0.66)] = M("#f4f8ff", emit=0.04, jitter=0.04)
    return g


# ------------------------------------------------------------------ Moon, Sun
@lru_cache(maxsize=4)
def moon(R=24):
    n = 2 * R + 6
    x, y, z = _centres(n)
    r = np.sqrt(x * x + y * y + z * z)
    d = np.stack([x, y, z], -1) / np.maximum(r, 1e-6)[..., None]
    var = sample3(21, x * 1.1, y * 1.1, z * 1.1)
    mare = sample3(22, x * 0.75 + 30, y * 0.75, z * 0.75)
    g = empty(n, n, n)
    body = r <= R
    g[body] = M("#b9bcc6")
    g[body & (var > 0.55)] = M("#cfd2da")
    g[body & (var < 0.36)] = M("#9da0ab")
    g[body & (mare > 0.6)] = M("#72758a")
    rng = np.random.default_rng(5)
    for i in range(46):
        c = rng.normal(size=3)
        c /= np.linalg.norm(c)
        size = 0.05 + 0.22 * rng.random() ** 2.5
        ang = np.arccos(np.clip(d @ c, -1, 1))
        floor = ang < size
        rim = (ang >= size) & (ang < size * 1.35)
        g[floor & (r > R - max(1.0, size * R * 0.3))] = 0
        g[floor & (g > 0) & (r > R - 3.5)] = M("#868995")
        g[rim & (r <= R + 0.8) & (r > R - 2) & (size > 0.09)] = M("#e1e3ea")
    return g


@lru_cache(maxsize=2)
def sun(R=30):
    n = 2 * R + 4
    x, y, z = _centres(n)
    r = np.sqrt(x * x + y * y + z * z)
    v = sample3(31, x * 1.6, y * 1.6, z * 1.6)
    g = empty(n, n, n)
    g[r <= R] = M("#ffb21f", emit=1.15)
    g[(r <= R) & (v > 0.55)] = M("#ffd85a", emit=1.45)
    g[(r <= R) & (v < 0.4)] = M("#f2600c", emit=0.95)
    return g


@lru_cache(maxsize=16)
def planet(base, band, R=9):
    n = 2 * R + 2
    x, y, z = _centres(n)
    r = np.sqrt(x * x + y * y + z * z)
    v = sample3(41, x * 0.8, y * 4.0, z * 0.8)
    g = empty(n, n, n)
    g[r <= R] = M(base)
    g[(r <= R) & (v > 0.55)] = M(band)
    return g


# ------------------------------------------------------------------ people, vehicles, plants
def person(shirt, pointing=False, skin="#c98e62"):
    g = empty(9, 17, 5)
    pants, hair = M("#2a3350"), M("#241a18")
    s, k = M(shirt), M(skin)
    box(g, 2, 0, 1, 4, 5, 3, pants)
    box(g, 5, 0, 1, 7, 5, 3, pants)
    box(g, 2, 5, 1, 7, 11, 4, s)
    box(g, 2, 11, 0, 7, 15, 4, k)
    box(g, 2, 14, 0, 7, 16, 3, hair)
    box(g, 3, 12, 3, 4, 13, 4, M("#1c1416"))
    box(g, 5, 12, 3, 6, 13, 4, M("#1c1416"))
    box(g, 0, 5, 1, 2, 11, 3, s)
    box(g, 0, 4, 1, 2, 5, 3, k)
    if pointing:
        box(g, 7, 9, 1, 9, 11, 3, s)
        box(g, 7, 11, 1, 9, 16, 3, k)
    else:
        box(g, 7, 5, 1, 9, 11, 3, s)
        box(g, 7, 4, 1, 9, 5, 3, k)
    return g


def jeepney(body, trim):
    g = empty(11, 12, 24)
    steel, glass, dark = M("#c9ced8"), M("#243a55", emit=0.25), M("#15141a")
    box(g, 0, 2, 0, 11, 6, 18, M(body))
    box(g, 0, 4, 0, 11, 5, 18, M(trim))
    box(g, 0, 6, 0, 11, 9, 17, glass)
    for z in (0, 4, 8, 12, 16):
        box(g, 0, 6, z, 11, 9, z + 1, M(body))
    box(g, 0, 9, 0, 11, 11, 18, steel)
    box(g, 1, 11, 2, 10, 12, 15, M(trim))
    box(g, 1, 2, 18, 10, 6, 23, steel)
    box(g, 2, 3, 23, 9, 5, 24, M("#8a909c"))
    box(g, 1, 4, 23, 3, 6, 24, M("#fff2b0", emit=3.0))
    box(g, 8, 4, 23, 10, 6, 24, M("#fff2b0", emit=3.0))
    box(g, 0, 3, 0, 1, 5, 1, M("#ff3b30", emit=2.0))
    box(g, 10, 3, 0, 11, 5, 1, M("#ff3b30", emit=2.0))
    for z in (3, 17):
        box(g, 0, 0, z, 2, 3, z + 4, dark)
        box(g, 9, 0, z, 11, 3, z + 4, dark)
    return g


def palm(g, x, y, z, h, lean=(1, 0), seed=0):
    rng = np.random.default_rng(seed)
    trunk, ring = M("#8a6038"), M("#6f4a2c")
    px, pz = float(x), float(z)
    for i in range(h):
        px += lean[0] * (i / h) * 0.45
        pz += lean[1] * (i / h) * 0.45
        box(g, px - 1, y + i, pz - 1, px + 1, y + i + 1, pz + 1, ring if i % 3 == 0 else trunk)
    top = y + h
    greens = [M("#2f8f46"), M("#3fae52"), M("#247a3d")]
    for k in range(7):
        a = k * 2 * math.pi / 7 + rng.random() * 0.5
        length = 9 + rng.random() * 4
        for s in np.arange(0, length, 0.6):
            lx, lz = px + math.cos(a) * s, pz + math.sin(a) * s
            ly = top + 2.6 * math.sin(s / length * 2.4) - 1.6 * (s / length) ** 2 * 3
            box(g, lx - 1, ly, lz - 1, lx + 1, ly + 1, lz + 1, greens[k % 3])
    for dx, dz in ((1, 0), (-2, 0), (0, 1)):
        box(g, px + dx, top - 2, pz + dz, px + dx + 2, top, pz + dz + 2, M("#6b4a22"))


# ------------------------------------------------------------------ city
CITY_N = 176
PLAZA = (64, 128)  # open park in the middle, in x and z


@lru_cache(maxsize=1)
def city():
    """Returns (grid, lamp light map). One voxel is one world unit; ground top at y=2."""
    n = CITY_N
    g = empty(n, 74, n)
    rng = np.random.default_rng(2026)
    asphalt, line, walk = M("#23252f"), M("#d9c25a", emit=0.15), M("#4a4d5e")
    box(g, 0, 0, 0, n, 1, n, asphalt)
    step = 32
    for bx in range(0, n, step):
        for bz in range(0, n, step):
            x0, z0, x1, z1 = bx + 9, bz + 9, bx + step, bz + step
            box(g, x0, 1, z0, x1, 2, z1, walk)
    for s in range(0, n, step):
        for k in range(0, n, 6):
            box(g, s + 4, 0, k, s + 5, 1, k + 3, line)
            box(g, k, 0, s + 4, k + 3, 1, s + 5, line)

    walls = ["#6d6f8c", "#8a6f7e", "#5f7590", "#8f846c", "#575a72", "#7a5d55"]
    warm = M("#ffcf72", emit=2.0, jitter=0.02)
    cool = M("#9fd6ff", emit=1.3, jitter=0.02)
    glass = M("#1b2642", emit=0.1)
    roof, tank, red = M("#3b3d4d"), M("#9aa4b5"), M("#ff3b30", emit=3.5)

    def tower(x0, z0, x1, z1, h, wall):
        box(g, x0, 2, z0, x1, 2 + h, z1, wall)
        for y in range(5, h, 4):
            for x in range(x0 + 1, x1 - 1, 3):
                for z in (z0, z1 - 1):
                    r = rng.random()
                    box(g, x, y, z, x + 2, y + 2, z + 1, warm if r < 0.3 else cool if r < 0.38 else glass)
            for z in range(z0 + 1, z1 - 1, 3):
                for x in (x0, x1 - 1):
                    r = rng.random()
                    box(g, x, y, z, x + 1, y + 2, z + 2, warm if r < 0.3 else cool if r < 0.38 else glass)
        box(g, x0, 2 + h, z0, x1, 3 + h, z1, roof)
        box(g, x0 + 1, 2 + h, z0 + 1, x1 - 1, 3 + h, z1 - 1, 0)
        if rng.random() < 0.55:
            box(g, x0 + 2, 2 + h, z0 + 2, x0 + 6, 7 + h, z0 + 6, tank)
        if rng.random() < 0.4:
            box(g, x1 - 3, 2 + h, z1 - 3, x1 - 2, 11 + h, z1 - 2, roof)
            box(g, x1 - 3, 11 + h, z1 - 3, x1 - 2, 12 + h, z1 - 2, red)

    def house(x0, z0, wall, roofc):
        box(g, x0, 2, z0, x0 + 9, 8, z0 + 9, wall)
        for i in range(5):
            box(g, x0 - 1 + i, 8 + i, z0 - 1, x0 + 10 - i, 9 + i, z0 + 10, roofc)
        box(g, x0 + 2, 4, z0 + 8, x0 + 4, 6, z0 + 9, warm)
        box(g, x0 + 6, 2, z0 + 8, x0 + 8, 6, z0 + 9, M("#4a2f22"))
        box(g, x0 + 8, 4, z0 + 2, x0 + 9, 6, z0 + 5, warm)

    for bx in range(0, n, step):
        for bz in range(0, n, step):
            x0, z0 = bx + 11, bz + 11
            if PLAZA[0] <= bx + 16 < PLAZA[1] and PLAZA[0] <= bz + 16 < PLAZA[1]:
                continue
            centre = math.hypot(bx + 16 - n / 2, bz + 16 - n / 2)
            in_view = bz < 64 and bx in (64, 96)  # keep these low: the park looks over them at the sky
            if in_view or centre < 60 and rng.random() < 0.6 or rng.random() < 0.25:
                for dx in (0, 11):
                    for dz in (0, 11):
                        house(x0 + dx, z0 + dz, M(walls[rng.integers(len(walls))]),
                              M(["#a8433a", "#2f7d8c", "#3f7a4a"][rng.integers(3)]))
                continue
            tall = int(min(64, 12 + rng.random() * 22 + max(0, centre - 40) * 0.42))
            if rng.random() < 0.5:
                tower(x0, z0, x0 + 19, z0 + 19, tall, M(walls[rng.integers(len(walls))]))
            else:
                tower(x0, z0, x0 + 9, z0 + 19, tall, M(walls[rng.integers(len(walls))]))
                tower(x0 + 11, z0, x0 + 19, z0 + 19, int(tall * 0.6), M(walls[rng.integers(len(walls))]))

    # plaza with grass, path and trees
    p0, p1 = PLAZA
    box(g, p0 + 9, 1, p0 + 9, p1, 2, p1, M("#2e6b41"))
    box(g, p0 + 9, 1, 84, p1, 2, 92, M("#8d8578"))
    box(g, 84, 1, p0 + 9, 92, 2, p1, M("#8d8578"))
    for tx, tz in ((76, 76), (104, 76), (76, 106), (108, 100), (99, 107)):
        box(g, tx, 2, tz, tx + 2, 8, tz + 2, M("#5c4030"))
        ball(g, tx + 1, 11, tz + 1, 5, 4.5, 5, M("#2f7a44"))
        ball(g, tx + 2, 13, tz, 3.4, 3, 3.4, M("#3d9452"))

    lamp = M("#ffd896", emit=2.6, jitter=0.0)
    pole = M("#2d2f3a")
    lmap = np.zeros((n, n), np.float32)
    spots = [(s + 8, k) for s in range(0, n, step) for k in range(16, n, 24)]
    spots += [(k, s + 8) for s in range(0, n, step) for k in range(28, n, 24)]
    spots += [(82, 82), (94, 94), (82, 100), (100, 82)]
    for x, z in spots:
        if x >= n or z >= n:
            continue
        box(g, x, 2, z, x + 1, 10, z + 1, pole)
        box(g, x - 1, 10, z, x + 2, 11, z + 1, lamp)
        lmap[x, z] = 1.0
    lmap = ndimage.gaussian_filter(lmap, 4.2)
    lmap /= lmap.max()
    return g, lmap


# ------------------------------------------------------------------ coast and beach
def _terrain(n, height, seed):
    """Height function h(x, z) -> voxel terrain with rock below and sand on top."""
    x, z = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    h = height(x.astype(float), z.astype(float))
    hy = h[:, None, :]
    y = np.arange(64)[None, :, None]
    var = sample3(seed, x * 1.7, z * 1.7, x * 0 + 3)[:, None, :]
    g = empty(n, 64, n)
    g[y < hy - 3] = M("#5a5063")
    top = (y < hy) & (y >= hy - 3)
    g[top] = M("#d9b77e")
    g[top & (var > 0.58)] = M("#e8ca93")
    g[top & (var < 0.36)] = M("#c29f6c")
    return g, h


def coral_reef(g, h, zmin, zmax, count, seed):
    rng = np.random.default_rng(seed)
    cols = ["#ff5d8f", "#ff8a3d", "#b45cff", "#2fd6c3", "#ffd23f"]
    n = g.shape[0]
    for _ in range(count):
        x, z = rng.integers(4, n - 4), rng.integers(zmin, zmax)
        y = int(h[x, z])
        c = M(cols[rng.integers(len(cols))], emit=0.22)
        kind = rng.integers(3)
        if kind == 0:  # branching coral
            for _b in range(5):
                bx, bz = x, z
                for i in range(rng.integers(3, 8)):
                    bx += rng.integers(-1, 2) * (i % 2)
                    bz += rng.integers(-1, 2) * (i % 2)
                    box(g, bx, y + i - 1, bz, bx + 1, y + i, bz + 1, c)
        elif kind == 1:  # dome coral
            ball(g, x, y, z, 3, 2.4, 3, c)
        else:  # seaweed
            for i in range(rng.integers(5, 12)):
                box(g, x + (i // 2) % 2, y + i - 1, z, x + (i // 2) % 2 + 1, y + i, z + 1, M("#2c9e5a"))


def rock(g, x, y, z, r, seed=0):
    ball(g, x, y, z, r, r * 0.7, r * 0.9, M("#4d4a5c"))
    ball(g, x + r * 0.3, y + r * 0.25, z - r * 0.2, r * 0.7, r * 0.55, r * 0.6, M("#625e72"))


@lru_cache(maxsize=1)
def coast():
    """Tide scene: shore at high z, sea bed falling away towards low z."""
    n = 160

    def height(x, z):
        base = 3 + np.clip(z - 40, 0, None) * 0.21 + np.clip(z - 112, 0, None) * 0.12
        ripple = 1.6 * np.sin(x * 0.11 + z * 0.05) * np.sin(z * 0.09) + sample3(51, x, z, x * 0 + 9) * 3
        return np.clip(base + ripple, 2, 40)

    g, h = _terrain(n, height, 52)
    coral_reef(g, h, 34, 92, 130, 53)
    for x, z, r in ((22, 104, 7), (34, 112, 4), (142, 96, 8), (130, 116, 5), (60, 70, 5), (108, 58, 6)):
        rock(g, x, int(h[x, z]), z, r)
    for i, (x, z, t) in enumerate(((24, 138, 20), (40, 146, 15), (130, 134, 22), (146, 146, 16), (112, 152, 18))):
        palm(g, x, int(h[x, z]), z, t, (0.6 if x < 80 else -0.6, -0.5), i)
    box(g, 76, 11, 30, 112, 40, 68, 0)  # clear water for the camera dive
    # tide pole with red and white marks
    px, pz = 96, 92
    for i in range(int(h[px, pz]), 32):
        box(g, px, i, pz, px + 2, i + 1, pz + 2, M("#ff4136", emit=0.5) if (i // 2) % 2 else M("#f2f2f2", emit=0.3))
    return g, h


def bangka():
    """Filipino outrigger boat."""
    g = empty(26, 16, 38)
    hull, trim, wood = M("#2b79c2"), M("#ffffff"), M("#9a6b3f")
    for z in range(38):
        w = 4.6 * math.sin(math.pi * (z + 1.5) / 41) ** 0.6
        box(g, 13 - w, 1, z, 13 + w, 4, z + 1, hull)
        box(g, 13 - w, 4, z, 13 + w, 5, z + 1, trim)
        box(g, 13 - w + 1, 4, z, 13 + w - 1, 5, z + 1, wood)
    for x in (1, 23):
        box(g, x, 1, 5, x + 2, 2, 33, wood)
    for z in (10, 26):
        box(g, 1, 4, z, 25, 5, z + 1, wood)
        box(g, 1, 2, z, 2, 5, z + 1, wood)
        box(g, 24, 2, z, 25, 5, z + 1, wood)
    box(g, 12, 5, 18, 14, 16, 20, wood)
    box(g, 14, 10, 18, 20, 15, 19, M("#ff5a3c", emit=0.3))
    return g


@lru_cache(maxsize=1)
def beach():
    """Night beach: sea at low z, sand rising towards high z."""
    n = 176

    def height(x, z):
        base = 4 + np.clip(z - 52, 0, None) * 0.11 + np.clip(z - 130, 0, None) * 0.16
        dunes = np.clip(z - 90, 0, 30) / 30 * 2.4 * np.sin(x * 0.09) * np.sin(z * 0.07 + 1)
        return np.clip(base + dunes + sample3(61, x, z, x * 0 + 4) * 1.2, 2, 40)

    g, h = _terrain(n, height, 62)
    coral_reef(g, h, 8, 46, 60, 63)
    for i, (x, z, t) in enumerate(((22, 130, 26), (40, 152, 20), (150, 124, 28), (164, 100, 18),
                                   (158, 168, 22), (46, 168, 24), (12, 100, 17))):
        palm(g, x, int(h[x, z]), z, t, (0.7 if x < 88 else -0.7, -0.6), 20 + i)
    for x, z, r in ((30, 76, 8), (44, 68, 5), (146, 66, 10), (132, 74, 5), (120, 120, 3)):
        rock(g, x, int(h[x, z]), z, r)
    # fallen branch for the owl
    y = int(h[62, 90])
    box(g, 61, y, 89, 64, y + 10, 92, M("#5a3d28"))
    box(g, 60, y + 9, 89, 77, y + 11, 92, M("#6b4a30"))
    # a resort lamp far up the beach: artificial light that can mislead hatchlings
    y = int(h[56, 140])
    box(g, 56, y, 140, 57, y + 12, 141, M("#2d2f3a"))
    box(g, 54, y + 12, 139, 59, y + 15, 142, M("#ffb955", emit=5.0))
    return g, h


# ------------------------------------------------------------------ animals
def turtle_body():
    g = empty(17, 9, 24)
    skin, shell, plate, belly = M("#6f9e5c"), M("#4f6b35"), M("#8aa04a"), M("#cdbb7a")
    ball(g, 8.5, 2.5, 11, 8, 2.2, 10, belly)
    ball(g, 8.5, 3.5, 11, 8.2, 4.8, 10.2, shell)
    for px, pz in ((8.5, 11), (5, 7), (12, 7), (5, 15), (12, 15), (8.5, 4.5), (8.5, 18)):
        top = 3.5 + 4.8 * math.sqrt(max(0, 1 - ((px - 8.5) / 8.2) ** 2 - ((pz - 11) / 10.2) ** 2))
        ball(g, px, top - 0.7, pz, 2.1, 1.2, 2.4, plate)
    ball(g, 8.5, 4, 22, 3, 2.6, 3, skin)
    box(g, 5, 4, 22, 6, 6, 24, M("#101418"))
    box(g, 11, 4, 22, 12, 6, 24, M("#101418"))
    box(g, 8, 2, 0, 10, 4, 2, skin)
    return g


def flipper(front=True):
    g = empty(14 if front else 8, 2, 8 if front else 7)
    skin, spot = M("#6f9e5c"), M("#4d7a45")
    nx, _, nz = g.shape
    for i in range(nx):
        w = nz * (0.85 - 0.5 * i / nx)
        z0 = (nz - w) * (i / nx)
        box(g, i, 0, z0, i + 1, 2, z0 + w, skin)
        if i % 3 == 1:
            box(g, i, 1, z0 + 1, i + 1, 2, z0 + 3, spot)
    return g


def hatchling(phase):
    g = empty(9, 4, 10)
    skin, shell = M("#8fae86", emit=0.3), M("#4d6b52", emit=0.3)
    ball(g, 4.5, 1.6, 4.5, 2.6, 2, 3.4, shell)
    box(g, 3, 1, 7, 6, 3, 10, skin)
    a, b = (6, 1) if phase else (3, 3)
    box(g, 0, 0, a, 2, 1, a + 2, skin)
    box(g, 7, 0, a, 9, 1, a + 2, skin)
    box(g, 1, 0, b, 2, 1, b + 2, skin)
    box(g, 7, 0, b, 8, 1, b + 2, skin)
    return g


def crab(phase):
    g = empty(15, 8, 9)
    red, dark = M("#e8503a", emit=0.1), M("#a8301f")
    ball(g, 7.5, 3, 4.5, 4.5, 2.2, 3.4, red)
    for x in (5, 9):
        box(g, x, 4, 6, x + 1, 7, 7, red)
        box(g, x, 7, 6, x + 1, 8, 7, M("#111114"))
    for i, z in enumerate((2, 4, 6)):
        up = 1 if (i + phase) % 2 else 0
        box(g, 1, up, z, 4, up + 1, z + 1, dark)
        box(g, 11, 1 - up, z, 14, 2 - up, z + 1, dark)
    ball(g, 1.8, 3.8 + phase, 7, 1.8, 1.8, 1.8, red)
    ball(g, 13.2, 4.8 - phase, 7, 1.8, 1.8, 1.8, red)
    return g


def owl():
    g = empty(11, 15, 9)
    brown, tan, eye = M("#7a5434"), M("#c9a06a"), M("#ffd21f", emit=2.2)
    ball(g, 5.5, 6, 4.5, 4.6, 6, 4, brown)
    ball(g, 5.5, 5, 6.2, 3, 4.2, 2.6, tan)
    ball(g, 5.5, 11, 4.5, 4.6, 3.8, 3.8, brown)
    for x in (2, 6):
        box(g, x, 10, 7, x + 3, 13, 9, tan)
        box(g, x + 1, 10, 8, x + 3, 12, 9, eye)
        box(g, x + 1, 10, 8, x + 2, 11, 9, M("#14100c"))
    box(g, 5, 9, 8, 6, 11, 9, M("#e8892b"))
    box(g, 1, 13, 4, 3, 15, 6, brown)
    box(g, 8, 13, 4, 10, 15, 6, brown)
    return g


def fish(color):
    g = empty(3, 7, 13)
    c = M(color, emit=0.35)
    ball(g, 1.5, 3.5, 8, 1.5, 3, 4.6, c)
    for i in range(4):
        box(g, 1, 3 - (3 - i), 3 - i, 2, 4 + (3 - i), 4 - i, c)
    box(g, 0, 4, 10, 3, 5, 11, M("#0c0e12"))
    return g
