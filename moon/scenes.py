"""The seven scenes. Each takes the film time in seconds and returns a 360x640 frame.

Every frame is a pure function of `t`, so frames can be rendered on several
processes and in any order.
"""
import json
import math
import pathlib
from functools import lru_cache

import numpy as np

import engine as E
import models as m
import overlay as O
from engine import H, W

HERE = pathlib.Path(__file__).resolve().parent
TIMING = json.loads((HERE / "voice" / "words.json").read_text(encoding="utf-8"))

DURATION = 75.0
STARTS = [0.0, 2.5, 10.4, 21.4, 32.0, 44.2, 55.0]
VOICE_AT = {1: 0.2, 2: 2.8, 3: 10.6, 4: 21.7, 5: 32.3, 6: 44.6, 7: 55.6}
QUESTION_AT, BLACK_AT, FINAL_AT = 68.0, 71.4, 71.8

PX = (np.arange(W * H) % W).astype(np.float32) + 0.5
PY = (np.arange(W * H) // W).astype(np.float32) + 0.5


def said(line, word, nth=0):
    """Film time at which the narrator says `word`."""
    hits = [w for w in TIMING[str(line)]["words"] if w["word"].lower() == word.lower()]
    if len(hits) <= nth:
        raise KeyError(f"'{word}' is not in narration line {line}")
    return VOICE_AT[line] + hits[nth]["start"]


# ------------------------------------------------------------------ helpers
def ease(a, b, t):
    x = min(1.0, max(0.0, (t - a) / (b - a)))
    return x * x * (3 - 2 * x)


def mix(a, b, k):
    return np.asarray(a, np.float64) * (1 - k) + np.asarray(b, np.float64) * k


def path(t, keys):
    """Smooth camera path through [(time, pos, target, fov), ...]."""
    if t <= keys[0][0]:
        return keys[0][1:]
    for a, b in zip(keys, keys[1:]):
        if t <= b[0]:
            k = ease(a[0], b[0], t)
            return mix(a[1], b[1], k), mix(a[2], b[2], k), a[3] + (b[3] - a[3]) * k
    return keys[-1][1:]


def shake(t, amp):
    return np.array((math.sin(t * 83) + math.sin(t * 47 + 1), math.sin(t * 71 + 2) + math.sin(t * 39), 0)) * amp / 2


def stars(D, t, density=0.0042, gain=1.0, cells=520):
    """A fixed star field on the sky sphere, about two pixels per star."""
    n = len(D)
    i = np.arange(n)
    ad = np.abs(D)
    ax = np.argmax(ad, 1)
    major = D[i, ax]
    u = D[i, (ax + 1) % 3] / np.abs(major)
    v = D[i, (ax + 2) % 3] / np.abs(major)
    cu = ((u + 1) * cells / 2).astype(np.int64)
    cv = ((v + 1) * cells / 2).astype(np.int64)
    face = ax * 2 + (major > 0)
    h = (cu * 73856093) ^ (cv * 19349663) ^ (face * 83492791 + 12345)
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFF
    r = h / 0x100000
    out = np.zeros((n, 3), np.float32)
    on = r < density
    k = r[on] / density
    glow = (0.12 + 2.4 * k ** 4) * (0.75 + 0.25 * np.sin(t * 3 + k * 90)) * gain
    warm = ((h[on] >> 3) % 7) / 6
    tint = np.stack([0.72 + 0.28 * warm, 0.82 + 0.08 * warm, 1.0 - 0.35 * warm], 1)
    out[on] = tint * glow[:, None]
    return out


def space(t, gain=1.0, nebula=1.0):
    def bg(D):
        col = np.tile(np.array((0.0016, 0.0022, 0.0085), np.float32), (len(D), 1))
        if nebula:
            a = m.sample3(71, D[:, 0] * 34, D[:, 1] * 34, D[:, 2] * 34)
            b = m.sample3(72, D[:, 0] * 60 + 7, D[:, 1] * 60, D[:, 2] * 60)
            cloud = np.clip(a * 0.7 + b * 0.3 - 0.45, 0, 1)[:, None] * nebula
            hue = m.sample3(73, D[:, 0] * 20, D[:, 1] * 20, D[:, 2] * 20)[:, None]
            col += cloud * (np.array((0.055, 0.008, 0.085)) * hue + np.array((0.004, 0.035, 0.085)) * (1 - hue))
        return col + stars(D, t, gain=gain)
    return bg


def gradient(D, stops):
    """Sky colour by elevation: stops are [(y component, rgb), ...]."""
    y = D[:, 1]
    pos = [p for p, _ in stops]
    return np.stack([np.interp(y, pos, [c[k] for _, c in stops]) for k in range(3)], 1).astype(np.float32)


def atmosphere(fr, centre, R, sun_dir, strength=1.0, color=(0.12, 0.38, 1.0)):
    """Blue limb and halo around a planet."""
    D, pos = fr.D, fr.cam.pos
    oc = np.asarray(centre, np.float64) - pos
    tc = D @ oc
    b = np.sqrt(np.maximum(oc @ oc - tc * tc, 0))
    front = tc > 0
    halo = front & (b > R * 0.985) & (b < R * 1.5) & (fr.depth > tc - R)
    rim = front & (b <= R * 1.03) & (fr.depth < tc) & (fr.depth > tc - R * 1.6)
    L = np.asarray(sun_dir) / np.linalg.norm(sun_dir)
    col = np.array(color, np.float32)
    for mask, amount in ((halo, lambda x: np.exp(-np.maximum(x - R, 0) / (R * 0.06)) * 0.85),
                         (rim, lambda x: np.clip((x / R - 0.7) / 0.3, 0, 1) ** 2 * 0.6)):
        if not mask.any():
            continue
        p = pos + D[mask] * tc[mask, None] - centre
        p /= np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-6)
        day = np.clip(p @ L + 0.65, 0.12, 1)
        fr.color[mask] += col * (amount(b[mask]) * day * strength).astype(np.float32)[:, None]


@lru_cache(maxsize=1)
def _ocean_ids():
    m.earth()
    m.earth(cut=True)
    return np.array(sorted({E.M(c) for c in ("#0a3f8f", "#1258ae", "#1f86c8", "#0c4aa0")}), np.uint8)


def glint(fr, centre, sun_dir):
    """Sun glint on the oceans of the Earth."""
    sel = np.flatnonzero((fr.ids >= 0) & np.isin(fr.mat, _ocean_ids()))
    if not len(sel):
        return
    n = fr.P[sel] - centre
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    d = fr.D[sel]
    refl = d - 2 * np.sum(d * n, 1)[:, None] * n
    L = np.asarray(sun_dir) / np.linalg.norm(sun_dir)
    s = np.clip(refl @ L, 0, 1) ** 24
    fr.color[sel] += np.array((0.9, 0.78, 0.55), np.float32) * s.astype(np.float32)[:, None]


def earth_objs(t, pos=(0, 0, 0), face=121.0, tilt=0.3, spin=0.0, scale=1.0, cloud=True):
    """The Earth and its cloud layer. `face` is the longitude turned to +z (Philippines)."""
    base = E.rot_x(tilt) @ E.rot_y(spin - math.radians(face))
    objs = [E.Obj(m.earth(), pos=pos, rot=base, scale=scale, ao=0.3)]
    if cloud:
        objs.append(E.Obj(m.clouds(), pos=pos, rot=base @ E.rot_y(t * 0.035), scale=scale, ao=0.25))
    return objs


def circle(centre, radius, a, b, n=90, start=0.0, end=2 * math.pi):
    th = np.linspace(start, end, n)
    return np.asarray(centre) + radius * (np.cos(th)[:, None] * np.asarray(a) + np.sin(th)[:, None] * np.asarray(b))


def dashed(layer, fr, pts, color, on=3, off=2, phase=0.0, radius=0.6):
    step = on + off
    start = int(phase) % step
    for i in range(start - step, len(pts) - 1, step):
        seg = pts[max(i, 0):max(i + on + 1, 0)]
        if len(seg) > 1:
            E.glow_line(layer, fr.cam, fr.depth, seg, color, radius)


def ghost_moon(layer, fr, centre, radius, t, level=1.0):
    """Dashed outline where the Moon used to be."""
    cam = fr.cam
    pts = circle(centre, radius, cam.r, cam.u, 96)
    dashed(layer, fr, pts, np.array((0.45, 0.6, 1.0)) * level * (0.75 + 0.25 * math.sin(t * 4)), 4, 3, t * 8)


def glow_layer():
    return np.zeros((H, W, 3), np.float32)


@lru_cache(maxsize=8)
def surface_points(which):
    """Surface voxels of a model: offsets from the pivot and their colours."""
    g = {"moon": m.moon, "earth": m.earth}[which]()
    solid = g > 0
    inner = solid.copy()
    for axis in range(3):
        inner &= np.roll(solid, 1, axis) & np.roll(solid, -1, axis)
    idx = np.argwhere(solid & ~inner)
    cols = E.ALBEDO[g[tuple(idx.T)]]
    return idx + 0.5 - np.array(g.shape) / 2, cols


@lru_cache(maxsize=1)
def moon_noise():
    return np.random.default_rng(99).random(m.moon().shape)


def frame_of(fr, glow=None, **kw):
    return E.post(fr.color.reshape(H, W, 3), glow, **kw)


# ------------------------------------------------------------------ 1: hook
def scene1(t):
    if t < 1.2:
        return _hook_moon(t)
    return _hook_earth(t)


def _hook_moon(t):
    dist = 104 - 39 * min(1.0, t / 0.8) ** 0.6
    cam = E.Camera(np.array((0, 0, dist)) + shake(t, 3.2 * ease(0.3, 1.1, t)), (0, 0, 0), 50)
    vortex = ease(0.3, 1.0, t)
    collapse = ease(0.78, 1.16, t)

    def bg(D):
        px, py, _, _ = cam.project(cam.pos + D)  # D holds only the sky pixels
        dx, dy = px - W / 2, py - H / 2
        r = np.hypot(dx, dy) + 1
        ang = np.arctan2(dy, dx)
        Rv = 60 + 250 * vortex
        twist = (2.6 * vortex * np.exp(-r / (Rv * 0.9))).astype(np.float64)
        c, s = np.cos(twist)[:, None], np.sin(twist)[:, None]
        f = cam.f
        bent = D * c + np.cross(f, D) * s + f * (D @ f)[:, None] * (1 - c)
        col = space(t)(bent)
        if vortex > 0:
            spiral = (0.5 + 0.5 * np.sin(5 * ang + 15 * np.log(r) - 26 * t)) ** 3
            ring = np.exp(-((r - Rv * 0.72) / (Rv * 0.36)) ** 2)
            hole = np.clip((r - Rv * 0.34) / (Rv * 0.22), 0, 1)
            col *= (1 - vortex * (1 - hole))[:, None]
            col += (spiral * ring * vortex * 1.5)[:, None] * np.array((0.55, 0.08, 1.0))
            edge = np.exp(-((r - Rv * 0.54) / 5) ** 2) * vortex
            col += edge[:, None] * np.array((1.4, 0.55, 2.2))
        return col.astype(np.float32)

    g = m.moon()
    scale = 1 - 0.985 * collapse
    rot = E.rot_z(collapse * collapse * 7) @ E.rot_y(0.4 + t * 0.25)
    moon = E.Obj(g, scale=scale, rot=rot)
    fr = E.render(cam, [moon], bg, sun_dir=(-0.75, 0.35, 0.55), sun=(1.75, 1.7, 1.65),
                  sky=(0.05, 0.05, 0.11), ground=(0.02, 0.01, 0.05))
    layer = glow_layer()
    if vortex > 0:
        rng = np.random.default_rng(int(t * 20))
        for _ in range(7):
            a = rng.uniform(0, 2 * math.pi)
            steps = np.linspace(14, 62, 9)
            angs = a + np.cumsum(rng.normal(0, 0.13, 9))
            pts = np.stack([np.cos(angs) * steps, np.sin(angs) * steps, np.full(9, -26.0)], 1)
            E.glow_line(layer, cam, fr.depth, pts, np.array((0.9, 0.35, 1.5)) * vortex)
    if collapse > 0:
        off, cols = surface_points("moon")
        rng = np.random.default_rng(3)
        sel = rng.choice(len(off), 900, replace=False)
        lag = rng.random(900)
        p = np.clip(collapse * 1.6 - lag * 0.6, 0, 1)
        pts = off[sel] @ rot.T * (1 - p * p)[:, None] * (1 + np.sin(p * math.pi) * 0.5)[:, None]
        E.particles(layer, cam, fr.depth, pts, cols[sel] * 1.3 + (0.25, 0.05, 0.5), 1.1, max_px=3)
    img = frame_of(fr, layer, bloom=0.9)
    flash = ease(1.04, 1.19, t)
    if flash > 0:
        img = (img * (1 - flash) + np.array((235, 225, 255)) * flash).astype(np.uint8)
    _hook_title(img, t, t)
    return img


def _face(t):
    """Cartoon eyes and mouth for the shocked Earth (hook only)."""
    k = ease(1.26, 1.42, t)
    if k <= 0:
        return []
    eye = m.empty(15, 19, 6)
    m.ball(eye, 7.5, 9.5, 2, 7, 9, 3, E.M("#aab2c2", jitter=0.0))
    pupil = m.empty(9, 11, 4)
    m.ball(pupil, 4.5, 5.5, 2, 4.2, 5.2, 2.4, E.M("#05050a", jitter=0.0))
    mouth = m.empty(17, 19, 5)
    m.ball(mouth, 8.5, 9.5, 2, 8, 9, 2.6, E.M("#2a0d18", jitter=0.0))
    objs = []
    jit = shake(t * 1.7, 0.9)
    for side in (-1, 1):
        objs.append(E.Obj(eye, pos=(side * 14, 11, 48), scale=k, shadows=False, ao=0.4))
        objs.append(E.Obj(pupil, pos=(side * 13 + jit[0], 11 + jit[1], 54), scale=k, shadows=False))
    objs.append(E.Obj(mouth, pos=(0, -15, 47), scale=k * (1 + 0.08 * math.sin(t * 30)), shadows=False, ao=0.4))
    return objs


def _hook_earth(t):
    u = t - 1.2
    cam = E.Camera(np.array((0, 6, 232 - 30 * ease(0, 1.3, u))) + shake(t, 6 * math.exp(-u * 3.2)), (0, 6, 0), 52)
    sun = (-0.45, 0.4, 0.8)
    fr = E.render(cam, earth_objs(t, spin=0.04 * u, tilt=0.22) + _face(t), space(t), sun_dir=sun,
                  sun=(1.7, 1.6, 1.45), sky=(0.12, 0.17, 0.34))
    atmosphere(fr, (0, 0, 0), 44.5, sun, 1.15)
    layer = glow_layer()
    for delay, col in ((0.0, (0.9, 0.5, 1.6)), (0.16, (0.3, 0.6, 1.4))):
        r = (u - delay) * 130
        if 0 < r < 150:
            E.glow_line(layer, cam, fr.depth, circle((0, 0, 0), 44 + r, (1, 0, 0), (0, 1, 0)),
                        np.array(col) * max(0, 1 - r / 150), 0.9, bias=-60)
    img = frame_of(fr, layer)
    flash = max(0.0, 1 - u / 0.22)
    if flash > 0:
        img = (img * (1 - flash) + np.array((235, 225, 255)) * flash).astype(np.uint8)
    _hook_title(img, t, u)
    if u > 0.25:
        O.big_mark(img, "?!", 296, 224, u - 0.25, O.YELLOW, 46)
    return img


def _hook_title(img, t, age):
    shake_px = 3 * max(0.0, 1 - age * 2.5)
    # fully readable from the very first frame (it is often used as the thumbnail); only the shake moves it
    O.title(img, ["WHAT IF BIGLANG", "NAWALA ANG"], 100, age + 0.5, 36, shake=shake_px)
    O.text(img, "BUWAN?!", W / 2, 164, 62, O.YELLOW, stroke=4)


# ------------------------------------------------------------------ 2: dark sky
MOON_AT = np.array((46.0, 196.0, -262.0))


def _city_extra(lmap, gain):
    n = lmap.shape[0]

    def extra(P, nrm):
        x = np.clip(P[:, 0].astype(int), 0, n - 1)
        z = np.clip(P[:, 2].astype(int), 0, n - 1)
        v = lmap[x, z] * np.exp(-np.clip(P[:, 1] - 2, 0, None) / 9)
        return (v[:, None] * np.array((2.3, 1.35, 0.55)) * gain).astype(np.float32)
    return extra


def scene2(t):
    u = t - STARTS[1]
    vanish = said(2, "mawawala") - 0.1
    gone = ease(vanish, vanish + 0.75, t)
    light = 1 - ease(vanish + 0.1, vanish + 1.1, t)

    to_moon = MOON_AT - np.array((90, 14, 122))
    zoom_target = np.array((90, 14, 122)) + to_moon * 0.3
    pos, target, fov = path(u, [
        (-0.3, (-6, 92, 288), (50, 58, 40), 55),
        (2.9, (44, 82, 252), (64, 62, 20), 54),
        (5.3, (92, 15, 135), (84, 48, 40), 62),
        (6.4, (91, 15, 131), (80, 54, 20), 58),
        (8.2, (90, 14, 122), zoom_target, 25),
    ])
    cam = E.Camera(pos, target, fov)
    horizon = mix((0.028, 0.016, 0.028), (0.035, 0.05, 0.12), light)
    zenith = mix((0.0012, 0.0018, 0.008), (0.012, 0.022, 0.075), light)

    def bg(D):
        col = gradient(D, [(-0.2, horizon), (0.04, horizon), (0.45, mix(horizon, zenith, 0.8)), (1, zenith)])
        return col + stars(D, t, 0.0035 + 0.0045 * (1 - light), 0.45 + 1.35 * (1 - light))

    g, lmap = m.city()
    objs = [E.Obj(g, pivot=(0, 0, 0))]
    shirts = ("#d9453b", "#2f9ad6", "#f2b134", "#7ac74f", "#b15bd6", "#eeeeee", "#ff7aa8")
    spots = ((86, 107), (93, 109), (80, 104), (99, 105), (90, 102), (75, 110), (103, 111))
    for i, ((x, z), col) in enumerate(zip(spots, shirts)):
        look = math.atan2(MOON_AT[0] - x, MOON_AT[2] - z)
        sway = 0.12 * math.sin(t * 2 + i * 2)
        pointing = i % 3 == 0 and t > vanish + 0.5
        objs.append(E.Obj(m.person(col, pointing), pos=(x, 2, z), pivot=(4.5, 0, 2.5), scale=0.42,
                          rot=E.rot_y(look + sway)))
    moon_dir = MOON_AT - cam.pos
    moon_dir /= np.linalg.norm(moon_dir)
    if gone < 1:
        grid = np.where(moon_noise() < gone, 0, m.moon())
        objs.append(E.Obj(grid, pos=MOON_AT, scale=1.35, rot=E.rot_y(0.5), shadows=False, ao=0.5))

    base_sky = mix((0.028, 0.032, 0.062), (0.115, 0.16, 0.33), light)
    fr = E.render(cam, objs, bg, sun_dir=(-0.2, 0.62, -0.35), sun=mix((0, 0, 0), (0.5, 0.66, 1.2), light),
                  sky=base_sky, ground=mix((0.012, 0.012, 0.022), (0.04, 0.052, 0.1), light),
                  extra=_city_extra(lmap, 1.0))
    moon_pix = fr.ids == len(objs) - 1
    if gone < 1 and moon_pix.any():
        fr.color[moon_pix] = E.ALBEDO[fr.mat[moon_pix]] * np.array((1.55, 1.6, 1.75), np.float32)
    # moonlight halo, which fades with the Moon
    cos = fr.D @ moon_dir
    sky_px = fr.ids < 0
    halo = np.exp(-(1 - cos[sky_px]) * 420) * 0.5 * light
    fr.color[sky_px] += (halo[:, None] * np.array((0.45, 0.6, 1.0))).astype(np.float32)

    layer = glow_layer()
    if 0 < gone:
        off, cols = surface_points("moon")
        rng = np.random.default_rng(4)
        sel = rng.choice(len(off), 700, replace=False)
        lag = moon_noise().flat[rng.choice(moon_noise().size, 700, replace=False)]
        p = np.clip((ease(vanish, vanish + 1.6, t) * 1.8 - lag) / 0.8, 0, 1)
        alive = (p > 0) & (p < 1)
        pts = MOON_AT + off[sel] @ E.rot_y(0.5).T * 1.35 * (1 + p * 1.3)[:, None]
        pts[:, 1] += p * p * 22
        E.particles(layer, cam, fr.depth, pts[alive], (cols[sel] * (1.6 * (1 - p))[:, None])[alive], 1.9, max_px=4)
        ring = (t - vanish - 0.45) * 90
        if 0 < ring < 110:
            E.glow_line(layer, cam, fr.depth, circle(MOON_AT, 30 + ring, cam.r, cam.u),
                        np.array((0.6, 0.45, 1.2)) * (1 - ring / 110), 0.8)
        ghost_moon(layer, fr, MOON_AT, 32.4, t, ease(vanish + 0.8, vanish + 1.4, t))
    img = frame_of(fr, layer, exposure=1.05)

    sx, sy, _, ok = cam.project(MOON_AT)
    if ok[0] and t > vanish + 1.0:
        O.big_mark(img, "?", sx[0], sy[0], t - vanish - 1.0, O.CYAN, 44 if u > 6.4 else 30)
    if 3.6 < u < 6.6:
        for i, (x, z) in enumerate(spots[:4]):
            px, py, _, ok = cam.project(np.array((x, 10.6, z)))
            if ok[0]:
                O.big_mark(img, "?", px[0], py[0], u - 3.8 - i * 0.22, O.YELLOW, 26)
    if t > vanish + 1.0:
        O.panel(img, W / 2, 84, "MAS MADILIM NA GABI", t - vanish - 1.0, size=21)
    return img


# ------------------------------------------------------------------ 3: tides
# seconds into scene 3 when space gives way to the coast: after the pull has visibly broken
TIDE_DIVE = 5.6


def scene3(t):
    u = t - STARTS[2]
    if u < TIDE_DIVE:
        return _tide_space(t, u)
    return _tide_coast(t, u)


def _tide_space(t, u):
    cut = said(3, "Mawawala", 1)  # the second one: the sentence about gravity
    lose = ease(cut, cut + 1.4, t)
    dive = ease(4.6, TIDE_DIVE + 0.05, u)
    pos, target, fov = path(u, [(-0.3, (18, 62, 318), (-4, 14, 0), 52), (4.6, (0, 34, 238), (-4, 14, 0), 52),
                                (5.7, (0, 10, 76), (0, 4, 0), 40)])
    cam = E.Camera(pos, target, fov)
    sun = (0.55, 0.35, 0.75)
    fr = E.render(cam, earth_objs(t, spin=0.05 * u, tilt=0.18, cloud=False), space(t), sun_dir=sun,
                  sun=(1.6, 1.5, 1.35), sky=(0.14, 0.2, 0.4))
    atmosphere(fr, (0, 0, 0), 45, sun, 0.8)
    glint(fr, (0, 0, 0), sun)
    moon_at = np.array((-52.0, 86.0, 4.0))
    axis = moon_at / np.linalg.norm(moon_at)
    side = np.cross(axis, (0, 0, 1.0))
    side /= np.linalg.norm(side)
    third = np.cross(axis, side)
    stretch = 0.34 - 0.23 * lose

    layer = glow_layer()
    rng = np.random.default_rng(8)
    v = rng.normal(size=(1700, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    along = v @ axis
    wob = 1 + 0.015 * np.sin(t * 5 + along * 9 + rng.random(1700) * 6)
    shell = v * (46 * (1 + stretch * along ** 2) * wob)[:, None]
    E.particles(layer, cam, fr.depth, shell, np.array((0.08, 0.55, 1.0)) * 0.6, 1.0, additive=False, max_px=2)
    for a in (side, third):
        th = np.linspace(0, 2 * math.pi, 120)
        d = np.cos(th)[:, None] * axis + np.sin(th)[:, None] * a
        ring = d * (46.5 * (1 + stretch * (d @ axis) ** 2))[:, None]
        E.glow_line(layer, cam, fr.depth, ring, (0.15, 0.75, 1.4), 0.7)
    reach = 1 - lose
    if reach > 0.02:
        for i, off in enumerate((-0.75, -0.35, 0.0, 0.35, 0.75)):
            end = (axis + side * off)
            end = end / np.linalg.norm(end) * 48
            s = np.linspace(0, reach, 40)[:, None]
            mid = (moon_at + end) / 2 + side * off * 26
            pts = (1 - s) ** 2 * moon_at + 2 * (1 - s) * s * mid + s ** 2 * end
            dashed(layer, fr, pts, np.array((0.25, 0.8, 1.6)) * (0.4 + 0.6 * reach), 4, 2, -t * 22 + i, 0.8)
    ghost_moon(layer, fr, moon_at, 12, t)
    img = frame_of(fr, layer)

    if u < 4.6:
        sx, sy, _, _ = cam.project(moon_at)
        if lose < 0.3:
            O.panel(img, 232, 112, "HILA NG BUWAN", u - 0.35, anchor=(sx[0] + 16, sy[0]))
        else:
            O.panel(img, 232, 112, "NAWALA ANG HILA", t - cut - 0.45, O.RED, anchor=(sx[0] + 16, sy[0]))
    if dive > 0.55:
        w = ease(0.55, 1.0, dive)
        img = (img * (1 - w) + np.array((200, 244, 255)) * w).astype(np.uint8)
    return img


DUSK_SUN = np.array((-0.45, 0.2, 0.87))


def _dusk_sky(t):
    L = DUSK_SUN / np.linalg.norm(DUSK_SUN)

    def bg(D):
        col = gradient(D, [(-1, (0.3, 0.09, 0.08)), (0.0, (0.75, 0.26, 0.1)), (0.09, (0.45, 0.12, 0.17)),
                           (0.25, (0.09, 0.07, 0.22)), (0.6, (0.012, 0.03, 0.12)), (1, (0.004, 0.012, 0.06))])
        cos = D @ L
        col += (np.exp(-(1 - cos) * 90) * 0.55)[:, None] * np.array((1.0, 0.45, 0.2), np.float32)
        col[cos > 0.9988] = (2.4, 1.5, 0.75)
        high = D[:, 1] > 0.2
        col[high] += stars(D[high], t, 0.002, 0.35)
        return col
    return bg


def water(fr, level, t, sky, sun_dir, sun_col, deep=(0.004, 0.04, 0.085), body=0.0, sparkle=0.8, froth=0.7):
    """A flat sea at height `level`, seen from above or below, over voxel terrain."""
    D, pos, depth, col = fr.D, fr.cam.pos, fr.depth, fr.color
    deep = np.array(deep, np.float32)
    absorb = np.array((0.085, 0.032, 0.02))
    L = np.asarray(sun_dir) / np.linalg.norm(sun_dir)
    sub = (fr.ids >= 0) & (fr.P[:, 1] < level)
    if sub.any():
        x, y, z = fr.P[sub].T
        v = np.sin(x * 0.55 + t * 1.7 + np.sin(z * 0.4 + t)) + np.sin(z * 0.6 - t * 1.3 + np.sin(x * 0.35 - t * 0.8))
        c = np.clip(1 - np.abs(v) * 1.7, 0, 1) ** 2
        col[sub] *= (1 + c * 1.6 * np.exp(-(level - y) / 14))[:, None].astype(np.float32)
    dy = np.where(np.abs(D[:, 1]) < 1e-5, 1e-5, D[:, 1])
    tw = (level - pos[1]) / dy
    if pos[1] > level:
        sel = np.flatnonzero((dy < 0) & (tw > 0) & (tw < depth))
        under = np.minimum(depth[sel] - tw[sel], 70)
        trans = (np.exp(-under[:, None] * absorb) * (1 - body)).astype(np.float32)
        col[sel] = col[sel] * trans + deep * (1 - trans)
        hit = pos + D[sel] * tw[sel, None]
        qx, qz = np.floor(hit[:, 0]), np.floor(hit[:, 2])
        nx = 0.13 * np.cos(qx * 0.34 + qz * 0.13 + t * 2.1) + 0.08 * np.cos(qx * 0.11 - qz * 0.47 - t * 1.7)
        nz = 0.13 * np.cos(qz * 0.31 - qx * 0.09 + t * 1.8) + 0.08 * np.cos(qz * 0.19 + qx * 0.53 + t * 2.6)
        n = np.stack([-nx, np.ones_like(nx), -nz], 1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        dn = np.sum(D[sel] * n, 1)
        refl = D[sel] - 2 * dn[:, None] * n
        refl[:, 1] = np.abs(refl[:, 1])
        fres = np.clip(0.05 + 0.8 * (1 - np.clip(-dn, 0, 1)) ** 3, 0, 0.85)[:, None].astype(np.float32)
        col[sel] = col[sel] * (1 - fres) + sky(refl) * fres
        col[sel] += (np.clip(refl @ L, 0, 1) ** 260)[:, None].astype(np.float32) * np.array(sun_col, np.float32) * sparkle
        foam = under < 0.35 + 0.3 * np.sin(qx * 0.9 + t * 3) * np.sin(qz * 0.7 - t * 2.2)
        col[sel[foam]] = col[sel[foam]] * 0.6 + np.array((0.55, 0.62, 0.7), np.float32) * froth
    else:
        surf = (dy > 0) & (tw < depth)
        s = np.flatnonzero(surf)
        if len(s):
            hit = pos + D[s] * tw[s, None]
            qx, qz = np.floor(hit[:, 0] * 0.7) / 0.7, np.floor(hit[:, 2] * 0.7) / 0.7
            r = np.sin(qx * 0.45 + t * 2.0) + np.sin(qz * 0.38 - t * 1.6) + np.sin((qx + qz) * 0.23 + t * 1.1)
            bright = np.clip(0.45 + 0.24 * r, 0, 1) ** 3
            win = np.clip((D[s, 1] - 0.42) / 0.3, 0, 1)
            base = np.array((0.008, 0.1, 0.17)) * (1 - win)[:, None] + np.array((0.16, 0.45, 0.6)) * win[:, None]
            col[s] = (base + bright[:, None] * np.array((0.25, 0.6, 0.7))).astype(np.float32)
        length = np.where(surf, tw, np.minimum(depth, 170))
        trans = np.exp(-length[:, None] * absorb * 0.55).astype(np.float32)
        col[:] = col * trans + np.array((0.004, 0.065, 0.12), np.float32) * (1 - trans)


def god_rays(fr, t, strength=1.0):
    ang = np.arctan2(PX - W * 0.3, PY + 230)
    r = np.clip(np.sin(ang * 34 + t * 0.9), 0, 1) * np.clip(np.sin(ang * 67 - t * 0.6 + 2), 0, 1)
    r += 0.5 * np.clip(np.sin(ang * 19 - t * 0.4), 0, 1) ** 3
    fr.color += (r * np.exp(-PY / 300) * 0.17 * strength)[:, None] * np.array((0.3, 0.8, 0.9), np.float32)


def tide_level(t):
    """Water height on the coast; the swing shrinks to about a third."""
    weak = said(3, "Hihina")
    amp = 4.6 - 3.1 * ease(weak - 0.5, weak + 0.5, t)
    start = STARTS[2] + 3.9
    return 17.6 + amp * math.sin((t - start) * 2 * math.pi / 2.3)


def _tide_graph(img, t, age):
    if age <= 0:
        return
    k = min(1.0, age / 0.3)
    x0, y0, x1, y1 = 40, 72, 320, 158
    cx = (x0 + x1) / 2
    O.fill_rect(img, cx - 140 * k, y0, cx + 140 * k, y1, (6, 30, 52), 0.7 * k)
    for y in (y0, y1 - 1):
        O.fill_rect(img, cx - 140 * k, y, cx + 140 * k, y + 1, O.CYAN, k)
    if k < 1:
        return
    O.text(img, "TAAS-BABA NG TUBIG (pinabilis)", cx, y0 + 13, 15, O.CYAN, stroke=1)
    xs = np.linspace(x0 + 10, x1 - 10, 90)
    past = t - (x1 - 10 - xs) / 55
    ys = [130 - (tide_level(p) - 13) / 9.2 * 38 for p in past]
    O.line(img, [(x0 + 10, 130), (x1 - 10, 130)], (70, 120, 150), 1, 0.6)
    O.line(img, list(zip(xs, ys)), O.WHITE, 2)
    O.fill_rect(img, xs[-1] - 2, ys[-1] - 2, xs[-1] + 3, ys[-1] + 3, O.YELLOW, 1)


def _tide_coast(t, u):
    level = tide_level(t)
    pos, target, fov = path(u, [(5.3, (150, 58, 6), (76, 12, 106), 56), (7.1, (136, 40, 26), (76, 15, 110), 56),
                                (8.1, (130, 36, 32), (76, 16, 110), 56),
                                (9.5, (106, 14.5, 36), (78, 12.5, 98), 62), (11.3, (95, 14.5, 52), (66, 12, 106), 62)])
    cam = E.Camera(pos, target, fov)
    g, h = m.coast()
    objs = [E.Obj(g, pivot=(0, 0, 0), ao=0.55)]
    boat_level = tide_level(t)
    for x, z, a in ((66, 84, 0.7), (122, 66, -0.5)):
        objs.append(E.Obj(m.bangka(), pos=(x, boat_level - 0.8 + 0.25 * math.sin(t * 2 + x), z), pivot=(13, 1, 19),
                          scale=0.55, rot=E.rot_y(a) @ E.rot_z(0.05 * math.sin(t * 1.7 + z))))
    rng = np.random.default_rng(12)
    fish_cols = ("#ffb02e", "#4fe0ff", "#ff6b8a", "#c7ff5e")
    for i in range(12):
        x0, z0, y0 = rng.uniform(52, 108), rng.uniform(58, 96), rng.uniform(6, 13)
        speed, phase = rng.uniform(5, 9), rng.uniform(0, 6)
        x = x0 + math.sin(t * speed * 0.11 + phase) * 16
        going = math.cos(t * speed * 0.11 + phase)
        y = max(y0, h[int(min(max(x, 0), 159)), int(z0)] + 2.2) + math.sin(t * 2 + phase) * 0.6
        objs.append(E.Obj(m.fish(fish_cols[i % 4]), pos=(x, y, z0), scale=0.3, shadows=False,
                          rot=E.rot_y(math.pi / 2 if going > 0 else -math.pi / 2)))
    sky = _dusk_sky(t)
    fr = E.render(cam, objs, sky, sun_dir=DUSK_SUN * (1, 2.2, -0.35), sun=(1.0, 0.64, 0.42),
                  sky=(0.13, 0.19, 0.38), ground=(0.07, 0.055, 0.075))
    water(fr, level, t, sky, DUSK_SUN, (1.0, 0.55, 0.25), deep=(0.003, 0.085, 0.13), body=0.52)
    layer = glow_layer()
    below = cam.pos[1] < level
    if below:
        god_rays(fr, t)
        rng = np.random.default_rng(13)
        n = 130
        base = np.stack([rng.uniform(55, 115, n), rng.uniform(0, 1, n), rng.uniform(45, 105, n)], 1)
        base[:, 1] = 4 + (base[:, 1] * 30 + t * rng.uniform(2, 5, n)) % max(level - 5, 1)
        E.particles(layer, cam, fr.depth, base, (0.25, 0.65, 0.8), 0.32, max_px=2.2)
    img = frame_of(fr, layer)
    if u < TIDE_DIVE + 0.45:
        w = 1 - ease(TIDE_DIVE, TIDE_DIVE + 0.45, u)
        img = (img * (1 - w) + np.array((200, 244, 255)) * w).astype(np.uint8)
    weak = said(3, "Hihina")
    if not below:
        _tide_graph(img, t, u - TIDE_DIVE - 0.4)
        if t > weak:
            O.panel(img, W / 2, 182, "HUMIHINA ANG TIDES", t - weak - 0.2, O.YELLOW)
    else:
        O.panel(img, W / 2, 88, "MAY TIDES PA RIN", u - 9.0, size=21)
        O.panel(img, W / 2, 122, "dahil sa Araw (~46% ng hila ng Buwan)", u - 9.3, size=15)
    return img


# ------------------------------------------------------------------ 4: animals
BEACH_SEA = 5.3
NIGHT_SUN = np.array((-0.3, 0.55, -0.75))


def _night_sky(t):
    def bg(D):
        col = gradient(D, [(-1, (0.02, 0.04, 0.085)), (0.0, (0.035, 0.075, 0.15)), (0.12, (0.012, 0.028, 0.08)),
                           (0.5, (0.003, 0.008, 0.03)), (1, (0.001, 0.003, 0.012))])
        up = D[:, 1] > 0.02
        col[up] += stars(D[up], t, 0.0075, 1.15)
        return col
    return bg


def _ground(h, x, z):
    return float(h[int(min(max(x, 0), h.shape[0] - 1)), int(min(max(z, 0), h.shape[1] - 1))])


def _turtle(h, x, z, heading, t, scale):
    """Adult sea turtle built from moving parts, crawling towards `heading` (yaw)."""
    R = E.rot_y(heading)
    stroke = math.sin(t * 4.6)
    y = max(_ground(h, x, z), BEACH_SEA - 2.6) + 0.35 + 0.25 * abs(stroke)
    at = np.array((x, y, z))
    body = E.Obj(m.turtle_body(), pos=at, pivot=(8.5, 0, 12), scale=scale, rot=R @ E.rot_z(0.04 * stroke))
    objs = [body]
    for side in (-1, 1):
        for front in (True, False):
            g = m.flipper(front)[:, :, ::-1]
            if side < 0:
                g = g[::-1]
            g = np.ascontiguousarray(g)
            nx, _, nz = g.shape
            offset = np.array((side * (6.2 if front else 5.0), 2.2, 6.0 if front else -7.0))
            sweep = side * (stroke * (0.5 if front else 0.32) + (0.1 if front else 0.55))
            lift = side * -0.12 * math.cos(t * 4.6)
            objs.append(E.Obj(g, pos=at + R @ offset * scale, pivot=(0 if side > 0 else nx, 1, nz * 0.55),
                              scale=scale, rot=R @ E.rot_y(sweep) @ E.rot_z(lift)))
    return objs, y


def _lamp_light(h):
    lamp = np.array((56.5, _ground(h, 56, 140) + 13, 140.5))

    def extra(P, n):
        d = lamp - P
        dist = np.linalg.norm(d, axis=1)
        facing = np.clip(np.sum(d * n, 1) / np.maximum(dist, 1e-3), 0, 1) * 0.7 + 0.3
        return ((facing * 2.4 * np.exp(-dist / 17))[:, None] * np.array((1.0, 0.62, 0.25))).astype(np.float32)
    return extra


def scene4(t):
    u = t - STARTS[3]
    g, h = m.beach()
    wide = u >= 5.2
    tz = 101 - 7.2 * min(u, 6.2) if u < 6.2 else 56.4 - (u - 6.2) * 3
    tx = 88 + 1.2 * math.sin(u * 1.3)
    turtle, ty = _turtle(h, tx, tz, math.pi, t, 0.72)
    objs = [E.Obj(g, pivot=(0, 0, 0), ao=0.55)] + turtle

    rng = np.random.default_rng(17)
    hatch = []
    for i in range(11):
        x, z = rng.uniform(66, 112), rng.uniform(78, 118)
        confused = i % 3 == 0
        if confused:  # pulled towards the artificial lamp
            dx, dz = 56 - x, 140 - z
        else:
            dx, dz = rng.uniform(-6, 6), -30
        yaw = math.atan2(dx, dz) + 0.25 * math.sin(t * 2.3 + i)
        step = (u + 1.5) * (1.0 if confused else 1.9)
        x += math.sin(yaw) * step
        z += math.cos(yaw) * step
        y = max(_ground(h, x, z), BEACH_SEA - 1.0)
        objs.append(E.Obj(m.hatchling(int(t * 7 + i) % 2), pos=(x, y, z), pivot=(4.5, 0, 5), scale=0.55,
                          rot=E.rot_y(yaw), shadows=False))
        hatch.append((x, y, z, confused))
    for i, (cx, cz) in enumerate(((104, 86), (70, 78), (122, 96))):
        x = cx + 7 * math.sin(t * 0.9 + i * 2)
        objs.append(E.Obj(m.crab(int(t * 8 + i) % 2), pos=(x, _ground(h, x, cz), cz), pivot=(7.5, 0, 4.5),
                          scale=0.55, rot=E.rot_y(0.3 - i * 0.3), shadows=False))
    owl_y = _ground(h, 62, 90) + 11
    objs.append(E.Obj(m.owl(), pos=(72, owl_y, 90.5), pivot=(5.5, 0, 4.5), scale=1.0,
                      rot=E.rot_y(0.1 + 0.45 * math.sin(t * 1.4))))
    for i, (fx, fz, col) in enumerate(((72, 46, "#4fe0ff"), (106, 40, "#ffb02e"), (90, 30, "#c7ff5e"))):
        k = ((t * 0.55 + i * 0.37) % 1.0)
        y = BEACH_SEA - 2 + math.sin(k * math.pi) * 9
        objs.append(E.Obj(m.fish(col), pos=(fx + k * 9, y, fz), scale=0.45, shadows=False,
                          rot=E.rot_y(math.pi / 2) @ E.rot_x((k - 0.5) * 2.2)))

    track = (np.array((tx + 25, ty + 33, tz + 45)), np.array((tx, ty, tz - 1)), 52)
    far = path(u, [(5.2, (110, 54, 168), (94, 8, 78), 54), (10.8, (96, 68, 190), (90, 4, 72), 54)])
    k = ease(4.5, 6.2, u)
    cam = E.Camera(mix(track[0], far[0], k), mix(track[1], far[1], k), track[2] + (far[2] - track[2]) * k)
    sky = _night_sky(t)
    fr = E.render(cam, objs, sky, sun_dir=NIGHT_SUN * (1, 1.3, -0.5), sun=(0.13, 0.2, 0.42),
                  sky=(0.045, 0.072, 0.17), ground=(0.022, 0.025, 0.048), extra=_lamp_light(h))
    water(fr, BEACH_SEA, t, sky, NIGHT_SUN, (0.25, 0.4, 0.8), deep=(0.003, 0.028, 0.065), sparkle=0.4,
          froth=0.22)

    layer = glow_layer()
    rng = np.random.default_rng(23)
    n = 46
    flies = np.stack([rng.uniform(20, 156, n), rng.uniform(9, 26, n), rng.uniform(78, 165, n)], 1)
    flies[:, 0] += np.sin(t * 0.8 + rng.random(n) * 6) * 3
    flies[:, 1] += np.sin(t * 1.3 + rng.random(n) * 6) * 1.6
    blink = np.clip(np.sin(t * 2.4 + rng.random(n) * 6), 0, 1)
    E.particles(layer, cam, fr.depth, flies, np.array((1.3, 1.6, 0.35)) * blink[:, None], 0.45, max_px=2.2)
    img = frame_of(fr, layer, exposure=1.12)

    if not wide or u < 5.8:
        for i, (x, y, z, confused) in enumerate(hatch):
            if confused:
                px, py, _, ok = cam.project(np.array((x, y + 4.5, z)))
                if ok[0]:
                    O.big_mark(img, "?", px[0], py[0], u - 1.5 - i * 0.08, O.YELLOW, 22)
        px, py, _, _ = cam.project(np.array((tx, ty + 7, tz)))
        O.panel(img, 196, 112, "PAWIKAN", u - 0.6, anchor=(px[0], py[0]))
        if u > 2.4:
            sx, sy, _, ok = cam.project(np.array((56.5, _ground(h, 56, 140) + 13, 140)))
            target = (sx[0], sy[0]) if ok[0] and 0 < sx[0] < W and 0 < sy[0] < H else None
            O.panel(img, 118, 152, "nalilito sa ibang ilaw", u - 2.4, O.YELLOW, 16, anchor=target)
    else:
        items = (("paghahanap", "PAGHAHANAP NG PAGKAIN", (72, owl_y + 15, 90), 118, 98),
                 ("paglalakbay", "PAGLALAKBAY", (tx, ty + 6, tz), 268, 146),
                 ("pagpaparami", "PAGPAPARAMI (coral)", (112, BEACH_SEA, 34), 226, 194))
        for word, label, at, x, y in items:
            when = said(4, word)
            if t > when - 0.15:
                px, py, _, _ = cam.project(np.array(at, np.float64))
                O.panel(img, x, y, label, t - when + 0.15, size=17, anchor=(px[0], py[0]))
    return img


# ------------------------------------------------------------------ 5 and 6: the axis, the Sun
SUN_AT = np.array((0.0, 0.0, -900.0))
TO_SUN = np.array((0.0, 0.0, -1.0))


def _planets(t, layer_needed=True):
    """Sun and neighbour planets (sizes and distances are not to scale)."""
    objs = [E.Obj(m.sun(), pos=SUN_AT, scale=3.6, rot=E.rot_y(t * 0.15), shadows=False, ao=0.0)]
    spec = ((300, "#a9a29a", "#8d867f", 2.0, 2.3, 0.55), (560, "#e8c47a", "#d8a85c", 3.0, 4.3, 0.32),
            (1180, "#d65a35", "#a8401f", 2.4, 1.05, 0.2), (1520, "#d9b08c", "#a96f4e", 7.0, 1.9, 0.11))
    for r, a, b, scale, phase, speed in spec:
        ang = phase + t * speed * 0.12
        pos = SUN_AT + np.array((math.sin(ang) * r, 0, math.cos(ang) * r))
        objs.append(E.Obj(m.planet(a, b), pos=pos, scale=scale, shadows=False, ao=0.2))
    return objs


def _orbits(layer, fr, level=1.0):
    for r, col in ((300, 0.2), (560, 0.22), (900, 0.75), (1180, 0.2), (1520, 0.18)):
        color = np.array((0.25, 0.65, 1.4) if r == 900 else (0.45, 0.5, 0.75)) * col * level
        E.glow_line(layer, fr.cam, fr.depth, circle(SUN_AT, r, (1, 0, 0), (0, 0, 1), 220), color, 0.6)


def _sun_glow(fr, amount=1.0):
    oc = SUN_AT - fr.cam.pos
    dist = np.linalg.norm(oc)
    cos = fr.D @ (oc / dist)
    ang = np.arccos(np.clip(cos, -1, 1))
    size = 110 / dist
    glow = np.exp(-np.maximum(ang - size, 0) / (size * 0.8)) * 0.3 * amount
    sel = fr.depth > dist - 130
    fr.color[sel] += (glow[sel, None] * np.array((1.0, 0.55, 0.14))).astype(np.float32)


def axis_tilt(t):
    """Tilt in degrees; after 'Posibleng' it wanders (an illustration, not a forecast)."""
    start = said(5, "Posibleng")
    k = ease(start, start + 1.6, t)
    x = max(0.0, t - start)
    return 23.4 + k * (12.5 * math.sin(x * 1.55) + 4.5 * math.sin(x * 3.1 + 1.0) - 3.8 * math.sin(1.0))


def scene5(t):
    u = t - STARTS[4]
    tilt = math.radians(axis_tilt(t))
    far = ease(8.3, 11.6, u)
    ang = -0.3 + 0.55 * ease(0, 8.5, u)
    near_pos = np.array((math.sin(ang) * 262, 62, math.cos(ang) * 262))
    cam = E.Camera(mix(near_pos, (170, 640, 620), far), mix((0, 6, 0), (0, 0, -330), far), 52)
    lean = E.rot_z(-tilt)
    cut = E.Obj(m.earth(cut=True), rot=lean @ E.rot_y(ang - math.radians(42)), ao=0.45)
    sun = (0.55, 0.45, 0.7) if far < 0.5 else (0.45, 0.6, -0.1)
    fr = E.render(cam, [cut] + _planets(t), space(t), sun_dir=sun, sun=(1.55, 1.45, 1.3),
                  sky=(0.16, 0.2, 0.4), ground=(0.11, 0.09, 0.13), shadows=far < 0.4)
    atmosphere(fr, (0, 0, 0), 45, sun, 0.75)
    if far > 0:
        _sun_glow(fr, far)
    layer = glow_layer()
    axis = lean @ np.array((0.0, 1.0, 0.0))
    E.glow_line(layer, cam, fr.depth, np.stack([axis * -78, axis * 78]), (0.75, 1.25, 1.6), 1.0)
    side = lean @ np.array((1.0, 0.0, 0.0))
    third = lean @ np.array((0.0, 0.0, 1.0))
    head = t * 2.4
    arrow = circle(axis * 63, 15, side, third, 50, head, head + 4.6)
    E.glow_line(layer, cam, fr.depth, arrow, (1.5, 1.05, 0.2), 0.9)
    tip, prev = arrow[-1], arrow[-4]
    fwd = (tip - prev) / np.linalg.norm(tip - prev)
    out = (tip - axis * 63) / 15
    for s in (-1, 1):
        E.glow_line(layer, cam, fr.depth, np.stack([tip, tip - fwd * 6 + out * 3.5 * s]), (1.5, 1.05, 0.2), 0.9)
    if far < 0.6:
        dashed(layer, fr, np.linspace((0, 0, 0), (0, 80, 0), 40), (0.5, 0.55, 0.7), 2, 2)
        arc = np.array([(math.sin(a) * 58, math.cos(a) * 58, 0) for a in np.linspace(0, tilt, 30)])
        E.glow_line(layer, cam, fr.depth, arc, (1.5, 1.2, 0.3), 0.8)
        # where the top of the axis has been during the last moments
        past = [E.rot_z(-math.radians(axis_tilt(t - i * 0.05))) @ (0, 78 + 0.05 * i, 0) for i in range(40)]
        if t > said(5, "Posibleng"):
            E.glow_line(layer, cam, fr.depth, np.array(past), (0.8, 0.3, 1.2), 0.8)
    # the Moon's old orbit and its steadying pull, fading away
    hold = 1 - ease(said(5, "katatagan") + 0.5, said(5, "katatagan") + 1.8, t)
    plane = E.rot_z(math.radians(5)) @ E.rot_x(math.radians(14))
    a, b = plane @ (1, 0, 0), plane @ (0, 0, 1)
    orbit = circle((0, 0, 0), 66, a, b, 160)
    dashed(layer, fr, orbit, np.array((0.35, 0.5, 0.9)) * (0.35 + 0.65 * hold), 3, 3, t * 6)
    if hold > 0.02:
        th = -0.2 + u * 0.33
        moon_at = 66 * (math.cos(th) * a + math.sin(th) * b)
        ghost_moon(layer, fr, moon_at, 12, t, hold)
        for off in (-0.25, 0.0, 0.25):
            d = moon_at / np.linalg.norm(moon_at) + np.cross(axis, moon_at / np.linalg.norm(moon_at)) * off
            d /= np.linalg.norm(d)
            pts = np.linspace(moon_at * 0.86, d * 47, 30)
            dashed(layer, fr, pts, np.array((0.25, 0.8, 1.6)) * hold, 3, 2, -t * 20, 0.7)
    if far > 0:
        _orbits(layer, fr, far)
    img = frame_of(fr, layer)

    wobble = said(5, "Posibleng")
    if far < 0.3:
        px, py, _, _ = cam.project(axis * 76)
        O.panel(img, 100, 104, "AXIS ng Earth", u - 0.5, anchor=(px[0], py[0]))
        if t < wobble:
            O.panel(img, 254, 148, f"TILT: {axis_tilt(t):.1f}°", u - 1.3, O.YELLOW)
        else:
            O.panel(img, 252, 148, f"TILT: {axis_tilt(t):.0f}°", t - wobble + 1.0, O.YELLOW)
            O.text(img, "(halimbawa lang)", 252, 171, 15, O.WHITE)
            O.text(img, f"+{(t - wobble) * 1.4:.1f} MILYONG TAON", W / 2, 436, 22, O.CYAN,
                   scale=O.pop(t - wobble))
    else:
        O.panel(img, W / 2, 92, "SA LOOB NG MILYUN-MILYONG TAON", u - 10.0, size=17)
        O.text(img, "hindi ayon sa totoong laki", W / 2, 122, 14, (170, 180, 210), stroke=1)
    return img


def scene6(t):
    u = t - STARTS[5]
    pos, target, fov = path(u, [(-0.3, (-10, 22, 112), (0, 4, 0), 50), (1.5, (30, 70, 300), (0, 8, -20), 52),
                                (4.2, (90, 190, 420), (0, 0, -130), 52), (6.6, (-150, 660, 700), (0, 0, -360), 52),
                                (11.2, (-60, 720, 780), (0, 0, -360), 52)])
    cam = E.Camera(np.array(pos) + shake(t, 2.5 * max(0, 1 - abs(u - 0.3) * 2)), target, fov)
    sun = (0.6, 0.45, 0.2)
    spin = t * 1.15
    objs = earth_objs(t, spin=spin, tilt=0.41) + _planets(t)
    fr = E.render(cam, objs, space(t), sun_dir=sun, sun=(1.65, 1.55, 1.4), sky=(0.14, 0.19, 0.38),
                  ground=(0.09, 0.08, 0.12), shadows=u < 4)
    atmosphere(fr, (0, 0, 0), 45, sun, 0.9)
    glint(fr, (0, 0, 0), sun)
    _sun_glow(fr)
    layer = glow_layer()
    _orbits(layer, fr)
    dashed(layer, fr, circle((0, 0, 0), 96, (1, 0, 0), (0, 0, 1), 160), (0.45, 0.6, 1.0), 3, 3, t * 5)
    th = math.pi * 1.12
    ghost_moon(layer, fr, np.array((math.cos(th) * 96, 0, math.sin(th) * 96)), 12, t)
    spin_word = said(6, "titigil")
    grav = said(6, "gravity")
    orbit_word = said(6, "orbit")
    tilt = E.rot_x(0.41)
    if t > spin_word:
        head = t * 3
        ring = circle((0, 0, 0), 56, tilt @ (1, 0, 0), tilt @ (0, 0, -1), 60, head, head + 4.4)
        E.glow_line(layer, cam, fr.depth, ring, np.array((1.5, 1.05, 0.2)) * ease(spin_word, spin_word + 0.3, t), 0.8)
    if grav < t < orbit_word + 0.6:
        rng = np.random.default_rng(31)
        v = rng.normal(size=(70, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        k = (rng.random(70) + (t - grav) * 0.9) % 1
        for d, kk in zip(v, k):
            r = 92 - 42 * kk
            E.glow_line(layer, cam, fr.depth, np.stack([d * (r + 7), d * r]),
                        np.array((0.3, 1.5, 0.75)) * kk, 0.6)
    if t > orbit_word:
        k = ease(orbit_word, orbit_word + 1.4, t)
        E.glow_line(layer, cam, fr.depth, circle(SUN_AT, 900, (1, 0, 0), (0, 0, 1), 240, 0, -2 * math.pi * k * 0.8),
                    (0.5, 1.5, 1.8), 1.0)
    img = frame_of(fr, layer)

    O.title(img, ["PERO TEKA!"], 130, u - 0.05 if u < 1.9 else -1, 52, fills=[O.YELLOW],
            shake=3 * max(0, 1 - u * 1.5))
    O.panel(img, W / 2, 80, "UMIIKOT PA RIN", t - spin_word - 0.3, check=True, size=20)
    O.panel(img, W / 2, 118, "MAY GRAVITY PA RIN", t - grav, check=True, size=20)
    O.panel(img, W / 2, 156, "UMIIKOT PA SA ARAW", t - orbit_word, check=True, size=20)
    if 4.6 < u < 8.2:
        px, py, _, ok = cam.project(np.array((-96.0, 0, 0)))
        sx, sy, _, _ = cam.project(SUN_AT)
        if u > 7.0:
            O.text(img, "ARAW", sx[0], sy[0] + 52, 18, O.YELLOW, scale=O.pop(u - 7.0))
        if ok[0] and t < orbit_word:
            O.panel(img, 104, 440, "walang Buwan", u - 4.6, size=15, anchor=(px[0], py[0]))
    return img


# ------------------------------------------------------------------ 7: ending
MOON7 = np.array((-44.0, 80.0, 0.0))


def scene7(t):
    if t >= BLACK_AT:
        return _final_card(t)
    u = t - STARTS[6]
    question = QUESTION_AT
    pos, target, fov = path(u, [(-0.4, (0, 14, 196), (0, 4, 0), 50), (4.5, (-12, 34, 302), (-6, 22, 0), 52),
                                (9.0, (0, 40, 390), (0, 14, 0), 54), (13.0, (0, 30, 455), (0, 6, 0), 54),
                                (16.6, (0, 12, 700), (0, 4, 0), 54)])
    jolt = 4.5 * max(0.0, 1 - (t - question) / 0.6) if t >= question else 0.0
    cam = E.Camera(np.array(pos) + shake(t, jolt), target, fov)
    flare = ease(question - 0.6, question + 1.4, t)
    sun = tuple(mix((-0.55, 0.4, 0.7), (-0.35, 0.3, -0.85), flare))
    other = said(7, "iba")
    lost = said(7, "mawala")
    objs = earth_objs(t, spin=0.09 * u, tilt=0.38)
    others = []
    if t > other - 0.5:
        spec = (((-96, 150, -120), "#d65a35", "#a8401f", 1.7), ((104, 120, -160), "#d9b08c", "#a96f4e", 3.2),
                ((100, -96, -140), "#e8c47a", "#c99a4e", 2.3), ((-104, -112, -90), "#6fd2e8", "#4aa9d8", 1.9))
        grow = ease(other - 0.5, other + 0.7, t)
        for i, (at, a, b, scale) in enumerate(spec):
            flicker = i == 0 and t > lost and (int(t * 14) % 3 == 0 or t > lost + 0.8)
            if not flicker:
                objs.append(E.Obj(m.planet(a, b), pos=at, scale=scale * grow * 1.35, shadows=False, ao=0.2,
                                  rot=E.rot_y(t * 0.2 + i)))
            others.append((np.array(at, np.float64), scale))
    fr = E.render(cam, objs, space(t, 1.1, 0.8), sun_dir=sun, sun=(1.55, 1.5, 1.45), sky=(0.05, 0.1, 0.3),
                  ground=(0.02, 0.03, 0.1))
    atmosphere(fr, (0, 0, 0), 45, sun, 1.25 + 1.2 * flare)
    glint(fr, (0, 0, 0), sun)
    if flare > 0:
        sx, sy, dist, _ = cam.project(np.array((26.0, 30.0, -60.0)))
        dx, dy = PX - sx[0], PY - sy[0]
        r = np.hypot(dx, dy)
        burst = ease(question, question + 0.25, t)
        power = flare * (0.55 + 0.75 * burst)
        glow = np.exp(-r / 46) * 1.5 + np.exp(-(dy / 2.6) ** 2) * np.exp(-np.abs(dx) / 150) * 1.6
        ang = np.arctan2(dy, dx)
        glow += np.clip(np.sin(ang * 9 + t * 0.7), 0, 1) ** 8 * np.exp(-r / 130) * 0.55
        behind = fr.ids < 0
        fr.color[behind] += (glow[behind, None] * power * np.array((0.75, 0.8, 1.5))).astype(np.float32)
        fr.color += (np.exp(-r / 110) * 0.16 * power)[:, None] * np.array((0.6, 0.7, 1.4), np.float32)
    layer = glow_layer()
    ghost_moon(layer, fr, MOON7, 13, t, 0.75)
    small = said(7, "maliit")
    size_k = ease(small - 0.2, small + 0.5, t) * (1 - ease(other - 0.8, other - 0.2, t))
    if size_k > 0:
        off, _ = surface_points("moon")
        sel = np.arange(0, len(off), 7)
        pts = MOON7 + off[sel] @ E.rot_y(t * 0.3).T * 0.5
        front = (pts - MOON7) @ (cam.pos - MOON7) > 0
        shade = 0.35 + 0.65 * np.clip((pts[front] - MOON7) @ (-0.6, 0.4, 0.7) / 12, 0, 1)
        E.particles(layer, cam, fr.depth, pts[front], np.array((0.14, 0.5, 0.85)) * (shade * size_k)[:, None], 0.45,
                    additive=False, max_px=1.2)
        for tilt in (0.0, 1.05, -1.05):  # holographic latitude rings
            ring = circle(MOON7, 12.4, (1, 0, 0), (0, math.sin(tilt), math.cos(tilt)), 60)
            E.glow_line(layer, cam, fr.depth, ring, np.array((0.2, 0.7, 1.1)) * size_k, 0.5, bias=12)
    for i, (at, scale) in enumerate(others):
        if i == 0 and t > lost:
            ghost_moon(layer, fr, at, 10 * scale * 1.35, t, 1.0)
    img = frame_of(fr, layer, bloom=0.85)

    if size_k > 0.5:
        px, py, _, _ = cam.project(MOON7)
        O.panel(img, 126, 100, "BUWAN: 27% ng lapad ng Earth", t - small, size=16, anchor=(px[0] + 6, py[0] - 14))
    if others and t > lost + 0.2 and t < question - 0.1:
        px, py, _, _ = cam.project(others[0][0])
        O.big_mark(img, "?", px[0], py[0], t - lost - 0.2, O.YELLOW, 36)
    if t >= question:
        age = t - question
        O.title(img, ["PAANO KUNG", "HINDI NA ITO", "BUMALIK?"], 132, age, 46, gap=6,
                fills=[O.WHITE, O.WHITE, O.YELLOW], shake=4 * max(0, 1 - age * 1.6))
    return img


def _final_card(t):
    img = np.zeros((H, W, 3), np.uint8)
    if t < FINAL_AT:
        return img
    age = t - FINAL_AT
    O.title(img, ["ANONG WHAT IF", "ANG GUSTO MONG", "ALAMIN NEXT?"], 300, age, 36, gap=14,
            fills=[O.WHITE, O.WHITE, O.YELLOW], shake=5 * max(0, 1 - age * 2.2))
    ring = age * 520
    if ring < 420:
        dist = np.hypot(PX - W / 2, PY - 300)
        band = (np.abs(dist - ring) < 2).reshape(H, W) & (img.max(axis=2) == 0)
        img[band] = (int(90 * (1 - ring / 420)), int(120 * (1 - ring / 420)), int(255 * (1 - ring / 420)))
    return img


# ------------------------------------------------------------------ the whole film
SCENES = [scene1, scene2, scene3, scene4, scene5, scene6, scene7]
_BLOCK = 8
_DISSOLVE = np.random.default_rng(5).random((H // _BLOCK, W // _BLOCK))


def picture(t):
    """Scenes with pixel-block dissolves between them (no captions)."""
    for i in range(2, len(SCENES)):
        cut = STARTS[i]
        if abs(t - cut) < 0.28:
            k = ease(cut - 0.28, cut + 0.28, t)
            a, b = SCENES[i - 1](t), SCENES[i](t)
            yy = np.linspace(0, 1, H // _BLOCK)[:, None]
            edge = k * 1.25 - (_DISSOLVE * 0.55 + yy * 0.45) * 1.2
            edge = edge.repeat(_BLOCK, 0).repeat(_BLOCK, 1)
            out = np.where((edge > 0)[..., None], b, a)
            rim = (edge > 0) & (edge < 0.05)
            out[rim] = np.clip(out[rim] * 0.4 + np.array((120, 210, 255)), 0, 255).astype(np.uint8)
            return out
    i = max(k for k, s in enumerate(STARTS) if t >= s)
    img = SCENES[i](t)
    if i == 1 and t - STARTS[1] < 0.3:  # flash out of the hook
        w = 1 - (t - STARTS[1]) / 0.3
        img = (img * (1 - w) + np.array((235, 225, 255)) * w).astype(np.uint8)
    return img


@lru_cache(maxsize=1)
def _subtitles():
    return O.Subtitles(VOICE_AT)


def frame(t, captions=True):
    img = picture(t)
    if captions and t < BLACK_AT:
        _subtitles().draw(img, t)
    return img
