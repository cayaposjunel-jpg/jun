"""The storyboard: for every moment, what is on the set, where the camera is and how it is lit."""
import math, random
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw

from engine import T, S, Rx, Ry, Rz, norm, Engine
from rig import person, walk_feet, CH
import sets
from sets import font
from timeline import L, CUE, SC, LEVEL, FPS

def clamp(x, a=0.0, b=1.0): return max(a, min(b, x))
def ease(x): x = clamp(x); return x * x * (3 - 2 * x)
def lerp(a, b, u): return a + (b - a) * u
def mix(a, b, u): return tuple(lerp(i, j, u) for i, j in zip(a, b))
def win(a, b, t): return a <= t < b

def speaking(who, t):
    for k, l in L.items():
        if l["who"] == who and l["s"] <= t < l["e"]:
            return k

def mouth(who, t, rest):
    k = speaking(who, t)
    if k is None:
        return rest
    v = LEVEL[k][min(int((t - L[k]["s"]) * FPS), len(LEVEL[k]) - 1)]
    return "flat" if v < 0.025 else "open1" if v < 0.10 else "open2"

def blink(t, phase, eyes):
    return "closed" if eyes == "open" and (t + phase) % 3.7 < 0.13 else eyes

NAME = dict(pedro="P", rosa="R", mika="M")

def P(eng, who, pos, t, yaw=0.0, eyes="open", rest="smile", phase=None, **kw):
    """a character who blinks, lip-syncs and nods while speaking"""
    if phase is None:
        phase = dict(pedro=0.0, rosa=1.3, mika=2.4)[who]
    code = NAME[who]
    head = list(kw.pop("head", (0, 0, 0)))
    if speaking(code, t) is not None:
        head[1] += math.sin(t * 7.5) * 0.035
        head[2] += math.sin(t * 3.1) * 0.03
    shape = kw.pop("mouth", None) or mouth(code, t, rest)
    return person(eng, who, pos, yaw, t, eyes=blink(t, phase, eyes), mouth=shape, head=tuple(head), **kw)

def path(t, keys, dur=0.9, push=0.06):
    """keys = [(time, (eye, target, fov))]: glide to each new framing, then keep creeping in"""
    cur = keys[0][1]
    for tk, v in keys[1:]:
        if t < tk:
            break
        u = ease((t - tk) / dur)
        cur = (mix(cur[0], v[0], u), mix(cur[1], v[1], u), lerp(cur[2], v[2], u))
    base = max([tk for tk, _ in keys if tk <= t] or [keys[0][0]])
    k = push * ease(clamp((t - base) / 9))
    return (mix(cur[0], cur[1], k), cur[1], cur[2])

def face_cam(res, dist, fov=28, drop=0.08, side=0.0, up=0.0):
    """camera straight in front of a character's face"""
    M = res["head"]
    c = M[:3, 3]
    f = norm(M[:3, 2])
    right = norm(np.cross((0, 1, 0), f))
    eye = c + f * dist + right * side + np.array([0, up, 0])
    return (tuple(eye), tuple(c - np.array([0, drop, 0])), fov)

# ---------------- lighting presets ----------------
DAY = dict(fog_col=(0.82, 0.88, 0.95), fog_start=40, zen=(0.24, 0.55, 0.92), hor=(0.78, 0.89, 0.98), ground=(0.4, 0.55, 0.3),
           sun_dir=(0.45, 0.75, 0.55), disc_dir=(0.24, 0.3, -1), disc_col=(1.0, 0.93, 0.6), sat=1.1)
HOUSE = dict(DAY, sun_dir=(0.35, 0.65, 0.75), sun_col=(0.82, 0.72, 0.58), sky_amb=(0.5, 0.47, 0.48), gnd_amb=(0.28, 0.2, 0.14), shadow_half=14)
STORM = dict(sun_dir=(0.2, 0.9, 0.35), sun_col=(0.3, 0.34, 0.44), sky_amb=(0.42, 0.48, 0.62), gnd_amb=(0.16, 0.17, 0.22),
             zen=(0.12, 0.15, 0.24), hor=(0.4, 0.45, 0.56), ground=(0.2, 0.22, 0.28), disc_size=0.0, fog_col=(0.38, 0.43, 0.54),
             fog_den=0.014, fog_start=12, sat=0.82, vig=0.4)
RAINY_HOUSE = dict(HOUSE, sun_col=(0.22, 0.26, 0.38), sky_amb=(0.34, 0.33, 0.42), gnd_amb=(0.2, 0.14, 0.12), zen=(0.14, 0.18, 0.28),
                   hor=(0.34, 0.4, 0.52), disc_size=0.0, sat=0.95, vig=0.4, fog_start=60)
NIGHT = dict(sun_dir=(0.55, 0.6, 0.4), sun_col=(0.16, 0.22, 0.42), sky_amb=(0.15, 0.19, 0.36), gnd_amb=(0.09, 0.08, 0.14),
             zen=(0.03, 0.05, 0.16), hor=(0.12, 0.18, 0.36), ground=(0.05, 0.06, 0.1), disc_dir=(0.22, 0.24, -1), disc_col=(0.95, 0.95, 0.82),
             disc_size=0.035, crescent=1.0, stars=0.9, vig=0.42, bloom=0.7, shadow_half=14, fog_start=80)
ROAD = dict(NIGHT, sun_col=(0.2, 0.26, 0.46), sky_amb=(0.2, 0.26, 0.44), disc_size=0.0, stars=0.0, zen=(0.025, 0.035, 0.1),
            hor=(0.14, 0.18, 0.32), fog_col=(0.1, 0.13, 0.24), fog_den=0.018, fog_start=16, shadow_half=22, bloom=0.9)
HOSP = dict(sun_dir=(0.3, 0.75, 0.65), sun_col=(0.48, 0.52, 0.55), sky_amb=(0.58, 0.66, 0.72), gnd_amb=(0.3, 0.33, 0.36),
            sat=0.88, vig=0.36, disc_size=0.0, shadow_half=14, fog_start=80, bloom=0.25)
SUNSET = dict(sun_dir=(-0.62, 0.38, 0.55), sun_col=(1.15, 0.64, 0.3), sky_amb=(0.46, 0.34, 0.52), gnd_amb=(0.3, 0.18, 0.14),
              zen=(0.25, 0.2, 0.46), hor=(1.0, 0.66, 0.4), ground=(0.4, 0.28, 0.2), disc_dir=(-0.2, 0.11, -1), disc_col=(1.0, 0.86, 0.5),
              disc_size=0.055, fog_col=(0.95, 0.62, 0.45), fog_den=0.007, fog_start=30, sat=1.08, bloom=0.6, vig=0.36)

# ---------------- overlays ----------------
def text_layer(eng, key, draw):
    def make():
        im = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
        draw(ImageDraw.Draw(im))
        return im
    return eng.texture(key, make, mip=False)

def big(d, y, s, size, col, stroke=8):
    d.text((540, y), s, font=font(size), fill=col, anchor="mm", stroke_width=stroke, stroke_fill=(24, 10, 24, 255))

NAMES = {"N": ("", (255, 255, 255)), "P": ("TATAY: ", (150, 214, 255)), "R": ("NANAY: ", (255, 214, 110)), "M": ("MIKA: ", (255, 162, 190))}

def subtitle(eng, k):
    l = L[k]
    name, col = NAMES[l["who"]]
    def draw(d):
        f = font(47)
        rows, cur = [], ""
        for w in (name + l["text"]).split():
            nx = (cur + " " + w).strip()
            if f.getlength(nx) > 880 and cur:
                rows.append(cur); cur = w
            else:
                cur = nx
        rows.append(cur)
        y = 1600 - len(rows) * 62
        for j, r in enumerate(rows):
            d.text((540, y + j * 62), r, font=f, fill=col + (255,), anchor="ma", stroke_width=6, stroke_fill=(18, 8, 20, 255))
    return text_layer(eng, ("sub", k), draw)

# ---------------- scenes ----------------
def s1(eng, t):
    s0 = SC["s1"][0]
    if t < L[1]["s"] - 0.35:
        u = ease((t - s0) / min(4.5, L[1]["s"] - s0))
        sets.ground(eng)
        eng.box(T(0, 0.02, 7), (3.4, 0.08, 26), (255, 255, 255), r=0, tex=sets.tx(eng, "dirt"), uvmode=2, uvscale=0.2, cast=False)
        sets.mountains(eng)
        sets.clouds(eng, t)
        sets.hut(eng, -7.4, -11, 0.35)
        sets.hut(eng, 8.2, -14, -0.4, 0.95)
        for x, z, h, ln in ((-10, -6, 12, 1), (11, -9, 13, -1), (2.5, -22, 11, -0.6), (-15, -20, 12, 1), (16, -24, 12, -1)):
            sets.palm(eng, x, z, h, ln, math.sin(t * 1.3 + x) * 0.2)
        sets.fence(eng, -11, -3.4, -2.5); sets.fence(eng, 3.6, 11, -3.5)
        for x, z in ((-6, -3.6), (6.4, -5), (-12, -1), (10, 0)):
            sets.bush(eng, x, z)
        sets.tufts(eng, 2, 110, -11, 11, -6, 10)
        sets.flowers(eng, 3, 40, -8, 8, -3, 8)
        for x, z, f in ((-4.2 + (t * 0.35) % 2, 3.5, 1.4), (3.9, 4.2, -1.1), (5.6, -1, -2.2)):
            sets.chicken(eng, x, z, t, f)
        P(eng, "pedro", (-1.7, 0, 0), t, lh="wave" if t > 1.8 else "down")
        P(eng, "rosa", (0.7, 0, -0.4), t, rh="chest", head=(0, 0, -0.08))
        P(eng, "mika", (1.15, 0, 1.6), t, lh="wave", rest="laugh" if t > 3 else "smile")
        cam = (mix((6, 16, 36), (0.6, 5.2, 19.5), u), mix((0, 5.5, -10), (0, 1.4, 0), u), 42)
        a = clamp((t - 0.5) / 0.7) * clamp((5.6 - t) / 0.8)
        over = []
        if a > 0:
            def draw(d):
                big(d, 270, "ANG HULING", 106, (255, 232, 150))
                big(d, 405, "YAKAP NI NANAY", 100, (255, 232, 150))
            over.append((text_layer(eng, "title", draw), a))
        return dict(cam=cam, env=DAY, overlays=over)
    laugh = CUE["laugh"][0]
    lg = laugh - 0.2 < t < L[5]["s"]
    end = t > L[5]["e"]
    glad = "happy" if lg or end else "open"
    sets.home(eng, t, "day")
    sets.stool(eng, -2.75, -0.1, 1.2); sets.stool(eng, 0, -0.6, 1.2); sets.stool(eng, 2.6, 0.0, 1.5)
    bounce = abs(math.sin(t * 11)) * 0.08 if lg else 0
    sit = dict(hip=1.58, lf=np.array([-0.45, 0.2, 1.1]), rf=np.array([0.45, 0.2, 1.1]))
    pk, mk = speaking("P", t), speaking("M", t)
    P(eng, "rosa", (0, bounce, -0.6), t, eyes=glad, rest="laugh" if lg else "smile", lh="table", rh="mouth" if lg else "table",
      brows="neutral", head=(0.35 if pk is not None else -0.3 if mk is not None else 0, 0, 0), **sit)
    P(eng, "mika", (2.6, bounce, 0.0), t, yaw=-0.22, eyes=glad, brows="up" if mk == 3 else "neutral", rest="laugh" if lg or end else "smile",
      lh="belly" if mk == 3 else "table", rh="wave" if mk == 1 else "table", hip=2.75,
      lf=np.array([-0.45, 1.3, 1.0]), rf=np.array([0.45, 1.3, 1.0]), head=(-0.15, -0.05, 0.1 if mk is not None else 0))
    flex = pk == 2 and t > L[2]["e"] - 1.9
    P(eng, "pedro", (-2.75, bounce, -0.1), t, yaw=0.24, eyes=glad if pk is None else "open", brows="up" if pk in (2, 4) else "neutral",
      rest="laugh" if lg else "smile", rh="flex" if flex else "belly" if pk == 4 else "table", lh="head" if pk == 4 else "table", **sit)
    sets.dining(eng)
    wide = ((0, 6.3, 19.5), (0, 3.2, 0), 38)
    cam = path(t, [
        (L[1]["s"] - 0.35, wide),
        (L[1]["s"], ((1.0, 4.7, 11.5), (1.8, 3.15, 0), 34)),
        (L[2]["s"], ((-0.9, 5.1, 11.5), (-2.3, 3.8, 0), 34)),
        (L[3]["s"], ((1.5, 3.9, 8.6), (2.45, 3.0, 0), 34)),
        (L[4]["s"], ((-1.6, 4.7, 9.5), (-2.5, 3.9, 0), 34)),
        (laugh - 0.1, wide),
        (L[5]["s"], ((0.4, 5.0, 11.5), (0, 3.9, -0.4), 34)),
        (L[5]["e"] + 0.1, wide)], 0.7)
    lamp = [((-4, 6.5, 4), (0.5, 0.34, 0.18), 14)]
    return dict(cam=cam, env=dict(HOUSE, lights=lamp))

def s2(eng, t):
    s0 = SC["s2"][0]
    if t < L[7]["s"] - 0.5:
        u = clamp((t - s0) / (L[7]["s"] - 0.5 - s0))
        sets.factory(eng)
        z = lerp(-7.5, 1.0, ease((u - 0.22) / 0.78))
        walking = u > 0.22
        ph = t * 5.4
        ft = walk_feet(ph, 0.6, 0.4) if walking else [None, None]
        res = P(eng, "pedro", (0, 0, z), t, eyes="half" if u < 0.65 else "closed", brows="sad", rest="frown", soak=u > 0.35,
                lean=0.12, head=(0, 0.34, 0), hip=1.98 + (abs(math.sin(ph)) * 0.06 if walking else 0), lf=ft[0], rf=ft[1],
                lh="down", rh="down", tears=1.0 if u > 0.75 else 0.0, breathe=True)
        box = T(*res["hands"][0]) @ T(0, -0.55, 0)
        eng.box(box, (0.9, 0.6, 0.55), (122, 84, 60), r=0.1)
        eng.box(box @ T(0, 0.38, 0), (0.45, 0.12, 0.12), (60, 40, 30))
        cam = (mix((3.0, 4.0, 22), (0.6, 4.6, 12.5), ease(u)), mix((0, 5.6, -8), (0, 4.1, -0.5), ease(u)), 42)
        env = dict(STORM)
        post = {}
        th = CUE["thunder"][0]
        for tt in (th + 0.2, th + 4.4):
            d = t - tt
            if 0 < d < 0.5:
                k = (1 - d / 0.5) * (1 if d < 0.08 or d > 0.14 else 0.2)
                env["sun_col"] = (0.3 + 1.6 * k, 0.34 + 1.6 * k, 0.44 + 1.9 * k)
                post["flash"] = 0.45 * k
        return dict(cam=cam, env=env, post=post, rain=dict(count=int(500 + 1500 * clamp(u * 2)), center=(0, 8, 0), size=(34, 22, 34), t=t))
    sets.home(eng, t, "rain")
    close = L[9]["e"] + 0.25
    lantern = ((-4.4, 5.4, 2.6), (1.35, 0.8, 0.34), 15)
    eng.ball((-6.0, 5.6, -2.6), (0.28, 0.42, 0.28), (255, 196, 100), emis=2.5, unlit=True)
    env = dict(RAINY_HOUSE, lights=[lantern, ((3.5, 6.5, -2.0), (0.2, 0.28, 0.5), 9)])
    if t >= close:
        u = clamp((t - close) / 2.2)
        res = P(eng, "pedro", (-1.2, 0, 0), t, eyes="open" if u < 0.72 else "closed", brows="sad", rest="frown", soak=True,
                tears=clamp(u * 2), look=(0, 0.3), head=(0, 0.12 * u, 0.05))
        return dict(cam=face_cam(res, lerp(7.2, 5.4, ease(u)), 28), env=env)
    mk = t >= L[9]["s"] - 0.3
    sad_head = (0.0, 0.3 if t < L[8]["s"] else 0.16, 0.0)
    if t >= L[9]["s"]:
        sad_head = (0.12, 0.34, 0.06)
    res_p = P(eng, "pedro", (-1.2, 0, 0), t, eyes="closed" if speaking("P", t) is None and t < L[8]["s"] else "half", brows="sad",
              rest="frown", soak=True, head=sad_head, tears=1.0 if t > L[9]["s"] + 1 else 0.0)
    u = ease((t - L[8]["s"] + 0.2) / 1.3)
    rx = lerp(5.4, 1.55, u)
    walking = 0 < u < 1
    ft = walk_feet(t * 9, 0.55, 0.35) if walking else [None, None]
    P(eng, "rosa", (rx, 0, -0.3), t, yaw=lerp(-1.2, -0.45, ease((u - 0.7) / 0.3)), brows="sad", rest="flat" if t < L[8]["s"] else "smile",
      lh=(-1.65, 1.75, 0.75) if u > 0.85 else "down", rh="chest", lf=ft[0], rf=ft[1], head=(-0.15, 0.05, 0.1))
    if mk:
        um = ease((t - L[9]["s"] + 0.35) / 1.1)
        walking = um < 1
        ft = walk_feet(t * 10, 0.5, 0.4) if walking else [None, None]
        res = P(eng, "mika", (lerp(4.6, 0.25, um), 0, 2.1), t, yaw=lerp(-1.4, -0.55, ease((um - 0.6) / 0.4)), brows="sad", rest="flat",
                lh="hold", rh="hold", lf=ft[0], rf=ft[1], head=(0, -0.22, 0.08))
        c = (np.array(res["hands"][0]) + np.array(res["hands"][1])) / 2
        eng.ball(tuple(c + (0, 0.2, 0.05)), (0.42, 0.28, 0.32), (212, 146, 70))
        eng.ball(tuple(c + (-0.06, 0.36, 0.08)), (0.22, 0.12, 0.18), (242, 194, 116))
    cam = path(t, [
        (L[7]["s"] - 0.5, ((0.5, 5.2, 17), (-0.4, 3.2, 0), 38)),
        (L[7]["s"], ((0.2, 4.9, 10.5), (-1.2, 3.9, 0), 34)),
        (L[8]["s"], ((1.2, 5.0, 14), (0.1, 3.6, 0), 34)),
        (L[9]["s"] - 0.3, ((3.0, 4.3, 12.5), (0.0, 2.9, 0.8), 36))], 1.0)
    return dict(cam=cam, env=env)

def _sleeper(eng, t):
    base = T(0.7, 0.92, 0.7) @ Rz(math.pi / 2) @ S(CH["mika"]["s"])
    eng.box(T(-2.35, 0.34, 0.5), (1.5, 0.5, 1.9), (240, 236, 228), r=0.24)
    res = P(eng, "mika", (0, 0, 0), t, eyes="closed", rest="flat", brows="neutral", base=base, arms=False, legs=False, breathe=False)
    b = math.sin(t * 1.6) * 0.04
    eng.box(T(-0.55, 0.86 + b / 2, 0.75), (2.5, 1.72 + b, 1.35), (120, 100, 176), r=0.55)
    eng.box(T(-1.72, 0.95, 0.75), (0.32, 1.86, 1.4), (178, 162, 220), r=0.14)
    return res

def s3(eng, t):
    s0 = SC["s3"][0]
    c1, c2 = L[11]["s"], L[11]["e"] + 0.1
    cough = CUE["cough"][0]
    wet = cough - 0.1 < t < L[12]["s"]
    sets.home(eng, t, "night")
    sets.banig(eng, -0.9, 0.7)
    _sleeper(eng, t)
    flame = sets.candle(eng, 0.5, 0.6, 2.9, t)
    close = win(c1, c2, t) or win(L[12]["s"] + 1.9, L[12]["e"] + 0.4, t)
    head = (-0.12, 0.2, 0.0)
    eyes, look = "closed", (0, 0)
    if close:
        st = c1 if t < c2 else L[12]["s"] + 1.9
        eyes = "closed" if t > L[12]["e"] else "open"
        head, look = (0.0, -0.08, 0.06), (0, -0.55)
    if wet:
        head = (-0.1, 0.3 + (0.16 if int(t * 7) % 2 else 0), 0)
        eyes = "squeeze"
    res = P(eng, "rosa", (2.1, 0, 0.8), t, yaw=-0.16, hip=1.05, lf=np.array([-0.45, 0.2, -0.95]), rf=np.array([0.45, 0.2, -0.95]),
            eyes=eyes, look=look, brows="sad", rest="flat", tears=clamp((t - c1) / 1.5) if t >= c1 else 0.5, head=head,
            lh="pray" if not wet else "chest", rh="pray" if not wet else "mouth", lean=0.18 if wet else 0.05)
    if wet:
        eng.box(T(*res["hands"][1]) @ T(0, 0.12, 0.3), (0.62, 0.5, 0.14), (248, 248, 252), r=0.06)
    env = dict(NIGHT, lights=[flame, ((3.5, 5.5, -1.6), (0.12, 0.2, 0.5), 9)])
    if close:
        cam = face_cam(res, lerp(6.4, 5.5, ease((t - st) / 5)), 28)
    else:
        cam = path(t, [
            (s0, ((0.4, 5.8, 19), (0.2, 2.4, 0), 38)),
            (L[10]["s"] + 0.5, ((0.4, 5.2, 16), (0.1, 2.2, 0), 38)),
            (cough - 0.2, ((2.4, 4.2, 10), (2.0, 2.8, 0.8), 34)),
            (L[12]["s"], ((0.2, 5.0, 15.5), (0.1, 2.3, 0), 38)),
            (L[12]["e"] + 0.5, ((-1.4, 3.4, 9), (-2.0, 1.2, 0.7), 34))], 1.4)
    return dict(cam=cam, env=env)

def _runner(eng, t, moving=True):
    ph = t * 11.5
    if moving:
        ft = [np.array([s * 0.44, 0.35 + max(0, math.cos(ph + (0 if s < 0 else math.pi))) * 1.15, math.sin(ph + (0 if s < 0 else math.pi)) * 1.25])
              for s in (-1, 1)]
        lh = (-1.35, 0.75 + math.sin(ph) * 0.4, -math.sin(ph) * 1.15)
        hip = 1.9 + abs(math.cos(ph)) * 0.14
    else:
        ft = [np.array([-0.44, 0.2, 0.5]), np.array([0.44, 0.2, -0.6])]
        lh = (-1.7, 1.5, 0.9)
        hip = 1.9
    res = P(eng, "pedro", (0, 0, 0.6), t, yaw=math.pi / 2, lean=0.28 if moving else 0.05, hip=hip, lf=ft[0], rf=ft[1], lh=lh,
            rh=(1.3, 0.75, 1.25), eyes="open" if moving else "wide", brows="firm" if moving else "up", rest="flat" if moving else "open1",
            soak=True, head=(0, -0.12, 0))
    sets.grocery_bag(eng, T(*res["hands"][1]) @ T(0, -0.6, 0) @ Ry(0.7) @ Rz(math.sin(ph) * 0.12 if moving else 0))
    return res

def s4(eng, t):
    s0 = SC["s4"][0]
    horn, shout, crash = CUE["horn"][0], CUE["shout"][0], CUE["crash"][0]
    if t >= crash:
        u = t - crash
        if u < 1.1:
            sets.ground(eng, "asphalt", (0, 0, 0))
            return dict(cam=((0, 5, 10), (0, 0, 0), 40), env=dict(ROAD, zen=(0, 0, 0), hor=(0, 0, 0), vig=0), post=dict(flash=clamp(1 - u / 0.6), dim=0))
        sets.puddle_props(eng, u)
        k = ease((u - 1.1) / 4.0)
        cam = (mix((0.8, 13, 14), (0.3, 7.6, 8.2), k), mix((0, 0, 0.2), (0.2, 0.2, 0.2), k), 40)
        env = dict(ROAD, sun_col=(0.3, 0.38, 0.62), sky_amb=(0.3, 0.38, 0.6), fog_den=0.0, shadow_half=10,
                   lights=[((3.5, 2.6, -2.5), (0.8, 0.65, 0.4), 11), ((-4, 3, 3), (0.2, 0.34, 0.75), 10)])
        return dict(cam=cam, env=env, post=dict(dim=1 - clamp((u - 1.1) / 0.9)),
                    rain=dict(count=900, center=(0, 7, 0), size=(18, 14, 16), t=u * 0.3, len=0.9))
    scroll = (min(t, horn) - s0) * 9.5
    lights = sets.road(eng, t, scroll)
    rain = dict(count=2300, center=(2, 8, 0), size=(34, 20, 26), t=t, wind=(-8, 0, 0))
    post = {}
    th = CUE["thunder"][1]
    env = dict(ROAD)
    for tt in (th + 0.15, th + 5.2):
        d = t - tt
        if 0 < d < 0.5:
            k = (1 - d / 0.5) * (1 if d < 0.08 or d > 0.15 else 0.2)
            env["sun_col"] = (0.2 + 1.8 * k, 0.26 + 1.9 * k, 0.46 + 2.2 * k)
            env["zen"] = mix(ROAD["zen"], (0.45, 0.5, 0.7), k)
            post["flash"] = 0.3 * k
    if t < shout:
        res = _runner(eng, t, t < horn)
        shake = 0.0
        if t >= horn:
            u = clamp((t - horn) / (shout - horn))
            lights = sets.truck(eng, lerp(27, 8.5, u * u * 0.5 + u * 0.5), 0.6, 0.7 + u) + lights
            shake = 0.16 * ease((t - horn))
        key_light = ((4.5, 5.5, 5.0), (0.55, 0.6, 0.8), 12)
        env["lights"] = lights + [key_light]
        if t < L[14]["s"] - 0.2:
            u = ease((t - s0) / 7)
            cam = (mix((9, 6.5, 24), (6, 4.6, 16), u), mix((0, 3.8, 0), (0.6, 3.2, 0.4), u), 38)
        elif t < horn:
            cam = path(t, [(0, ((6, 4.6, 16), (0.6, 3.2, 0.4), 38)), (L[14]["s"] - 0.2, ((7.8, 4.6, 7.6), (0.5, 3.8, 0.6), 34)),
                           (L[14]["s"] + 3.6, ((9.5, 4.2, 4.2), (0.5, 4.0, 0.6), 32))], 1.4)
        else:
            u = ease((t - horn) / 0.6)
            cam = (mix((9.5, 4.2, 4.2), (-12, 6.0, 5.0), u), mix((0.5, 4.0, 0.6), (7, 3.2, 0.6), u), lerp(32, 40, u))
        if shake:
            r = random.Random(int(t * FPS))
            off = np.array([r.uniform(-1, 1), r.uniform(-1, 1), r.uniform(-1, 1)]) * shake
            cam = (tuple(np.add(cam[0], off)), tuple(np.add(cam[1], off)), cam[2])
        return dict(cam=cam, env=env, rain=rain, post=post)
    u = clamp((t - shout) / (crash - shout))
    res = P(eng, "pedro", (0, 0, 0.6), t, yaw=math.pi / 2, hip=1.9, lh=(-1.7, 1.7, 1.0), rh=(1.6, 1.6, 1.0), eyes="wide", brows="up",
            rest="open2", soak=True, legs=False, mouth="wail")
    env["lights"] = [((6.5, 4.6, 1.6), (0.9 + 2.2 * u, 0.85 + 2.0 * u, 0.65 + 1.5 * u), 13)]
    cam = face_cam(res, lerp(6.2, 4.2, u), 30)
    r = random.Random(int(t * FPS))
    off = np.array([r.uniform(-1, 1), r.uniform(-1, 1), r.uniform(-1, 1)]) * (0.03 + 0.12 * u)
    post["flash"] = clamp((u - 0.75) / 0.25)
    return dict(cam=(tuple(np.add(cam[0], off)), tuple(np.add(cam[1], off)), cam[2]), env=env, rain=dict(rain, count=1500), post=post)

def s5(eng, t):
    s0, s1_ = SC["s5"]
    flat = CUE["flat"][0]
    alive = t < flat
    after = t > L[21]["e"]
    scream = L[21]["s"] + 0.5 < t < L[21]["e"]
    post = dict(dim=max(1 - clamp((t - s0) / 1.2), clamp((t - (s1_ - 1.2)) / 1.1)))
    sets.hospital(eng, t)
    close_eyes = L[19]["e"] - 1.6
    # the father, propped up on the pillows
    if t < s0 + 2.6 or not alive:
        eyes, rest, tears, brows = "closed", "flat", 0.0, "neutral"
    elif t >= close_eyes:
        u = t - close_eyes
        eyes, rest, tears, brows = ("half" if u < 0.9 else "closed"), "smile", 1.0, "sad"
    else:
        eyes, rest, tears, brows = "half", "flat", 0.6, "sad"
    dad = P(eng, "pedro", (0, 0, -1.2), t, hip=2.35, lean=-0.52, eyes=eyes, rest=rest, tears=tears, brows=brows, band=True, legs=False,
            head=(-0.22 if alive else -0.1, 0.34, -0.06 if alive else -0.22), breathe=alive,
            lh=(-1.75, 0.72, 1.35), rh=(1.3, 0.5, 1.2))
    sets.blanket(eng, t, alive)
    # Mika on the left, Nanay on the right
    mk_ = speaking("M", t)
    mika = P(eng, "mika", (-2.9, 0, 1.0), t, yaw=0.66 if not scream else 0.3, brows="sad",
             eyes="squeeze" if after or (scream and t > L[21]["s"] + 1.0) else "open", rest="wail" if after else "frown", tears=1.0,
             lh="wipe" if after else "down", rh="wipe" if after else (1.05, 1.55, 1.7), head=(0, -0.12, 0.08 if mk_ else 0),
             mouth="wail" if scream and speaking("M", t) is not None and t > L[21]["s"] + 1.0 else None,
             hip=2.0 + (abs(math.sin(t * 9)) * 0.05 if after else 0))
    cry = speaking("R", t) is not None or not alive
    rosa = P(eng, "rosa", (2.85, 0, 0.3), t, yaw=-0.62, brows="sad", eyes="squeeze" if after else "open", rest="wail" if after else "frown",
             tears=1.0 if cry else 0.6, lh="wipe" if after else ((-0.75, 1.2, 1.6) if cry else "chest"), rh="face" if cry else "pray",
             head=(-0.1, 0.18, -0.08), lean=0.14 if cry else 0.0)
    sets.monitor(eng, 3.55, 6.3, -2.9, t, alive, max(0.0, t - flat))
    env = dict(HOSP, lights=[((-4, 7, 4), (0.24, 0.3, 0.38), 14), ((3.4, 6.2, -1.6), (0.06, 0.34, 0.18) if alive else (0.5, 0.05, 0.05), 5)])
    if after:
        env.update(sat=0.66, sun_col=(0.3, 0.34, 0.44), sky_amb=(0.42, 0.48, 0.62))
    if win(L[18]["s"] - 0.15, L[18]["e"] + 0.5, t):
        cam = face_cam(mika, lerp(5.2, 4.6, (t - L[18]["s"]) / 4), 28)
    elif win(close_eyes, L[20]["s"] - 0.05, t):
        cam = face_cam(dad, lerp(6.6, 5.6, (t - close_eyes) / 3), 28)
    elif win(flat, L[21]["s"] - 0.1, t):
        k = ease((t - flat) / 3)
        cam = (mix((3.3, 6.4, 8.5), (3.5, 6.35, 5.0), k), (3.55, 6.25, -2.9), 30)
        env.update(sun_col=(0.2, 0.24, 0.34), sky_amb=(0.3, 0.36, 0.46), sat=0.6)
    elif win(L[21]["s"] - 0.1, L[21]["e"] + 0.7, t):
        cam = face_cam(mika, lerp(6.0, 4.3, ease((t - L[21]["s"]) / 2)), 28)
        if scream:
            r = random.Random(int(t * FPS))
            off = np.array([r.uniform(-1, 1), r.uniform(-1, 1), 0]) * 0.04
            cam = (tuple(np.add(cam[0], off)), tuple(np.add(cam[1], off)), cam[2])
    else:
        wide = ((0.2, 9.0, 20.5), (0, 3.3, -0.6), 45)
        cam = path(t, [
            (s0, wide),
            (L[16]["s"], ((-0.8, 6.0, 13.5), (-1.5, 3.3, 0), 35)),
            (L[17]["s"], ((-0.4, 7.4, 12), (-0.1, 3.8, -0.8), 35)),
            (L[19]["s"], ((-1.2, 7.0, 13), (-0.7, 3.5, -0.4), 35)),
            (L[20]["s"], ((1.2, 6.2, 12.5), (1.3, 3.7, -0.4), 35)),
            (L[21]["e"] + 0.7, ((0.6, 7.5, 15), (0, 3.4, -0.6), 37)),
            (L[21]["e"] + 1.8, ((0.2, 11.5, 22), (0, 3.0, -0.6), 40))], 1.2)
    return dict(cam=cam, env=env, post=post)

def _yard(eng, t):
    sets.ground(eng, color=(240, 206, 150))
    eng.box(T(1.2, 0.02, 4), (3.2, 0.08, 14), (255, 220, 180), r=0, tex=sets.tx(eng, "dirt"), uvmode=2, uvscale=0.2, cast=False)
    sets.mountains(eng, (132, 82, 122))
    sets.clouds(eng, t * 0.6, (255, 168, 150), y=26, emis=0.35)
    sets.hut(eng, 5.4, -7.5, -0.34, 1.0, warm=True, door_open=True)
    for x, z, h, ln in ((-9, -8, 12, 1), (-14, -22, 11, 1), (13, -18, 12, -1)):
        sets.palm(eng, x, z, h, ln, math.sin(t * 0.9 + x) * 0.18)
    sets.fence(eng, -10, -2.5, -5)
    sets.bush(eng, -6.5, -5.8); sets.bush(eng, 9.4, -3)
    sets.tufts(eng, 8, 90, -10, 10, -6, 9, (188, 150, 72), 0.6)
    sets.flowers(eng, 9, 24, -7, 7, -3, 6)

def _leaves(eng, t):
    r = random.Random(21)
    for i in range(22):
        x0, y0, z0, k = r.uniform(-9, 9), r.uniform(0, 12), r.uniform(-4, 4), 0.6 + r.random()
        x = (x0 + t * 0.9 * k + math.sin(t * 1.5 + i) * 0.5 + 10) % 20 - 10
        y = (y0 - t * 0.55 * k) % 12
        eng.box(T(x, y, z0) @ Rz(t * 2 * k + i) @ Rx(t * 1.4 + i), (0.2, 0.03, 0.12), (255, 172, 118), r=0.01, emis=0.6, cast=False)

def s6(eng, t):
    s0, s1_ = SC["s6"]
    post = dict(dim=max(1 - clamp((t - s0) / 1.6), clamp((t - (s1_ - 2.0)) / 1.9)))
    cough = CUE["cough"][1]
    wet = cough - 0.1 < t < L[27]["s"]
    hug = t >= L[25]["s"] + 1.0
    d0, d1 = L[23]["s"] + 1.0, L[24]["s"] + 1.6
    close = t > cough + 1.8 and win(L[27]["s"] + 0.6, L[27]["e"] + 1.8, t)
    _yard(eng, t)
    _leaves(eng, t)
    mx, mz = -0.5, 1.0
    kneel = dict(hip=1.05, lf=np.array([-0.45, 0.2, -0.95]), rf=np.array([0.45, 0.2, -0.95]))
    mk_ = speaking("M", t) is not None
    rosa = None
    if hug:
        rosa = P(eng, "rosa", (mx + 0.22, 0, mz - 0.8), t, brows="sad", eyes="squeeze" if wet else "closed", rest="smile",
                 tears=1.0, lh=(-0.42, 0.66, 1.25), rh=(0.16, 0.76, 1.3),
                 head=((0.35, 0.34 + (0.14 if int(t * 7) % 2 else 0), 0) if wet else (-0.06, 0.16, -0.14)), lean=0.08, **kneel)
    elif t > L[25]["s"] - 0.2:
        u = ease((t - L[25]["s"] + 0.2) / 1.2)
        ft = walk_feet(t * 9, 0.5, 0.35) if u < 1 else [None, None]
        rosa = P(eng, "rosa", (lerp(3.4, mx + 0.22, u), 0, lerp(-2.4, mz - 0.8, u)), t, yaw=lerp(-0.8, 0, u), brows="sad", lh="open",
                 rh="open", lf=ft[0], rf=ft[1])
    head = (0.0, -0.16 if mk_ else 0.1, 0.06)
    mika = P(eng, "mika", (mx, 0, mz), t, brows="sad" if t < L[23]["s"] else "up" if mk_ else "neutral",
             eyes="happy" if t >= L[28]["s"] else "open", rest="flat" if t < L[23]["s"] else "smile",
             tears=1.0 if L[24]["s"] < t < L[25]["s"] else 0.0, head=head, lh="hold", rh="hold", **kneel)
    # her drawing, held in both hands
    c = (np.array(mika["hands"][0]) + np.array(mika["hands"][1])) / 2
    paper = T(c[0], c[1] - 0.05, c[2] + 0.34) @ Rx(-0.18) @ Rz(0.03)
    eng.box(paper @ T(0, 0, -0.02), (1.06, 1.38, 0.03), (252, 246, 228), r=0.01)
    eng.quad(paper @ S(1.06, 1.38, 1), sets.drawing_paper(eng), emis=0.28)
    if wet and rosa is not None:
        M = rosa["head"]
        eng.box(M @ T(0.35, -0.38, 0.72), (0.6, 0.44, 0.14), (250, 244, 244), r=0.06)
    env = dict(SUNSET, shadow_half=16, lights=[((3.8, 3.6, -3.4), (1.3, 0.72, 0.28), 11), ((-1.5, 4.5, 6.5), (0.34, 0.22, 0.2), 12)])
    if d0 <= t < d1:
        u = clamp((t - d0) / (d1 - d0))
        face = norm((paper @ [0, 0, 1, 0])[:3])
        centre = paper[:3, 3]
        for k, tt in enumerate((0.45, 0.7)):
            if u > tt:
                r = min(0.055, (u - tt) * 0.4)
                p = (paper @ [-0.2 + k * 0.42, 0.06 - k * 0.3, 0.015, 1])[:3]
                eng.ball(tuple(p), (r, r, 0.012), (170, 214, 255), emis=0.3, gloss=2.0, cast=False)
        cam = (tuple(centre + face * lerp(8.6, 7.6, u) + np.array([0, 0.6, 0])), tuple(centre + np.array([0, 0.3, 0])), 27)
        return dict(cam=cam, env=env, post=post)
    if close and rosa is not None:
        cam = face_cam(rosa, lerp(6.0, 5.2, (t - L[27]["s"]) / 4), 28)
        return dict(cam=cam, env=env, post=post)
    if t < d0:
        cam = path(t, [(s0, ((1.6, 6.0, 24), (0, 4.0, -2), 40)), (s0 + 1.0, ((-1.2, 3.8, 11.5), (-0.4, 2.3, 0.8), 34))], 4.8)
    elif t < L[28]["s"] - 0.2:
        cam = path(t, [(0, ((0.6, 3.7, 11), (-0.3, 2.3, 0.8), 34)), (L[25]["s"], ((1.4, 4.4, 14), (0.2, 2.6, 0.4), 36)),
                       (L[25]["s"] + 1.6, ((-0.8, 3.9, 10.5), (-0.35, 2.6, 0.8), 33)), (cough - 0.2, ((0.8, 3.9, 9.4), (-0.2, 2.8, 0.6), 33)),
                       (L[27]["s"], ((-0.5, 3.8, 10.5), (-0.35, 2.6, 0.8), 33))], 1.2)
    else:
        u = ease((t - L[28]["s"] + 0.2) / 7.5)
        cam = (mix((-0.5, 3.8, 10.5), (1.0, 12, 32), u), mix((-0.35, 2.6, 0.8), (0, 6.5, -6), u), lerp(33, 42, u))
    return dict(cam=cam, env=env, post=post)

def end(eng, t):
    u = t - SC["end"][0]
    split = ease((u - 1.0) / 1.1) * 0.42
    sets.voxel_heart(eng, (0, 3.0, 0), 0.27, math.sin(u * 0.9) * 0.35, split)
    env = dict(zen=(0, 0, 0), hor=(0, 0, 0), ground=(0, 0, 0), disc_size=0.0, sun_dir=(0.4, 0.6, 0.8), sun_col=(0.8, 0.7, 0.7),
               sky_amb=(0.5, 0.36, 0.42), gnd_amb=(0.2, 0.12, 0.16), fog_den=0.0, vig=0.0, bloom=0.8, shadow_half=8)
    over = []
    def layer(key, at, draw):
        a = clamp((u - at) / 0.8)
        if a > 0:
            over.append((text_layer(eng, key, draw), a))
    def tbc(d):
        big(d, 1010, "TO BE", 120, (255, 255, 255)); big(d, 1150, "CONTINUED...", 120, (255, 255, 255))
    layer("tbc", 1.4, tbc)
    layer("p2", 3.0, lambda d: big(d, 1330, "PART 2 COMING SOON", 68, (255, 214, 120)))
    def follow(d):
        big(d, 1530, "FOLLOW FOR PART 2!", 70, (255, 112, 142))
        for j, row in enumerate(sets.HEART):
            for i, ch in enumerate(row):
                if ch != ".":
                    d.rectangle([540 + (i - 6.5) * 9, 1418 + (j - 5.5) * 9, 540 + (i - 5.5) * 9, 1418 + (j - 4.5) * 9],
                                fill=(255, 190, 196) if ch == "W" else (238, 50, 84))
    layer("follow", 4.6, follow)
    return dict(cam=((0, 1.7, 19 - u * 0.15), (0, 1.5, 0), 36), env=env, overlays=over,
                rain=dict(count=160, center=(0, 5, 0), size=(14, 18, 8), t=t * 0.5, color=(0.5, 0.56, 0.7, 0.3)))

SCENES = dict(s1=s1, s2=s2, s3=s3, s4=s4, s5=s5, s6=s6, end=end)

def frame(eng, sc, t):
    shot = SCENES[sc](eng, t)
    env = dict(shot["env"], time=t)
    over = list(shot.get("overlays", []))
    for k, l in L.items():
        if l["s"] - 0.05 <= t < l["e"] + 0.22 and (k + 1 not in L or t < L[k + 1]["s"] - 0.05):
            over.append((subtitle(eng, k), 1.0))
    return eng.render(shot["cam"], env, shot.get("rain"), shot.get("post"), over)
