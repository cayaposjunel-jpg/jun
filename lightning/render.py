#!/usr/bin/env python3
"""60 s, 9:16 pixel-art explainer: what lightning does to the body.

  python lightning/render.py still 1 9 20   # preview frames -> out/
  python lightning/render.py all            # audio + video  -> out/lightning.mp4

Art is drawn at 270x480 and upscaled 4x (nearest), so every pixel stays crisp.
Needs numpy, pillow, ffmpeg.
"""
import math, pathlib, random, subprocess, sys, wave
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageChops, ImageFilter

W, H, SCALE, FPS, DUR = 270, 480, 4, 30, 60
OUT = pathlib.Path("out")
TAU = math.tau

SKIN, SKIN_D = (224, 164, 124), (168, 108, 84)
BONE, BONE_D = (232, 222, 190), (160, 146, 120)
MUS, MUS_D, MUS_L = (162, 50, 58), (104, 28, 44), (206, 84, 82)
NERVE, ZAP, ZAP_W = (255, 214, 72), (90, 200, 255), (232, 250, 255)
ART, VEIN = (214, 42, 54), (62, 98, 190)
INK = (14, 12, 26)


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def lerp(a, b, t):
    return a + (b - a) * t


def mix(c1, c2, t):
    return tuple(int(lerp(a, b, clamp(t))) for a, b in zip(c1, c2))


def gradient(top, bottom, h=H, w=W):
    t = np.linspace(0, 1, h)[:, None]
    a = np.array(top) * (1 - t) + np.array(bottom) * t
    # ordered dither for a hand-made pixel look
    bayer = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16 - .5
    img = np.repeat(a[:, None, :], w, 1) + np.tile(bayer, (h // 4 + 1, w // 4 + 1))[:h, :w, None] * 9
    return Image.fromarray((np.clip(img, 0, 255) // 6 * 6).astype(np.uint8))


def glow(img, paint, radius=4, strength=1.0):
    """paint(draw) on a black layer, then add it with a bloom halo."""
    layer = Image.new("RGB", img.size)
    paint(ImageDraw.Draw(layer))
    halo = layer.resize((img.width // 2, img.height // 2)).filter(ImageFilter.GaussianBlur(radius / 2)).resize(img.size, Image.BILINEAR)
    if strength != 1.0:
        halo = halo.point(lambda v: min(255, int(v * strength)))
    out = ImageChops.add(img, halo)
    return ImageChops.add(out, layer)


def jag(p0, p1, seed, disp=22, depth=6):
    r = random.Random(seed)
    pts = [p0, p1]
    for _ in range(depth):
        new = [pts[0]]
        for a, b in zip(pts, pts[1:]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            L = math.hypot(dx, dy) or 1
            o = r.uniform(-disp, disp)
            new += [((a[0] + b[0]) / 2 - dy / L * o, (a[1] + b[1]) / 2 + dx / L * o), b]
        pts, disp = new, disp * .55
    return pts


def along(path, u):
    seg = [math.dist(a, b) for a, b in zip(path, path[1:])]
    d = (u % 1.0) * sum(seg)
    for (a, b), s in zip(zip(path, path[1:]), seg):
        if d <= s and s:
            return (lerp(a[0], b[0], d / s), lerp(a[1], b[1], d / s))
        d -= s
    return path[-1]


def dot(d, p, r, c):
    d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=c)


def sparks(d, path, t, n=14, speed=.6, color=ZAP_W, r=1.5):
    for i in range(n):
        for k in range(4):
            p = along(path, t * speed + i / n - k * .012)
            dot(d, p, max(.5, r - k * .4), mix(color, (0, 30, 90), k / 4))


def limb(d, pts, w, c, edge=INK):
    for col, width in ((edge, w + 3), (c, w)):
        d.line(pts, fill=col, width=int(width), joint="curve")
        for p in (pts[0], pts[-1]):
            dot(d, p, width / 2 - .5, col)


def camera(img, zoom=1.0, cx=W / 2, cy=H / 2, shake=0.0, seed=0):
    r = random.Random(seed)
    cw, ch = W / zoom, H / zoom
    x = clamp(cx - cw / 2 + r.uniform(-shake, shake), 0, W - cw)
    y = clamp(cy - ch / 2 + r.uniform(-shake, shake), 0, H - ch)
    return img.resize((W, H), Image.NEAREST, box=(x, y, x + cw, y + ch))


# --------------------------------------------------------------- text
def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if pathlib.Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


def text(img, s, y, size=13, color=(255, 255, 255), width=W - 24, bg=True):
    d = ImageDraw.Draw(img)
    d.fontmode = "1"
    f = font(size)
    lines, cur = [], ""
    for word in s.split():
        t = (cur + " " + word).strip()
        if d.textlength(t, font=f) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = word
    lines.append(cur)
    lh = size + 4
    if bg:
        mw = max(d.textlength(l, font=f) for l in lines)
        d.rectangle([W / 2 - mw / 2 - 6, y - 4, W / 2 + mw / 2 + 6, y + lh * len(lines) + 1], fill=(8, 8, 20), outline=(90, 200, 255))
    for i, l in enumerate(lines):
        d.text((int(W / 2 - d.textlength(l, font=f) / 2), y + i * lh), l, font=f, fill=color, stroke_width=1, stroke_fill=INK)


# --------------------------------------------------------------- storm field
HORIZON = 285
_sky = None
_R = random.Random(5)
CLOUDS = [(_R.uniform(0, 420), _R.uniform(-10, 150), _R.uniform(22, 60), _R.random()) for _ in range(70)]
RAIN = [(_R.uniform(0, 340), _R.uniform(0, 500), _R.uniform(.5, 1.0)) for _ in range(520)]
GRASS = sorted([(_R.uniform(-5, 275), HORIZON + 4 + 195 * _R.random() ** .8, _R.random()) for _ in range(1500)], key=lambda g: g[1])


def sky(t, flash):
    global _sky
    if _sky is None:
        _sky = gradient((12, 14, 34), (66, 76, 104))
    img = _sky.copy()
    d = ImageDraw.Draw(img)
    for x, y, r, k in sorted(CLOUDS, key=lambda c: c[3]):
        px = (x + t * (6 + 14 * k)) % 420 - 75
        px += math.sin(t * .7 + y * .05) * 9
        py = y + math.cos(t * .5 + x * .03) * 6
        base = mix((22, 24, 46), (70, 72, 100), k)
        for j, (ox, oy, s) in enumerate(((0, 0, 1), (-.8, .2, .65), (.85, .15, .7), (.2, -.4, .6))):
            rr = r * s
            d.ellipse([px + ox * r - rr, py + oy * r - rr * .55, px + ox * r + rr, py + oy * r + rr * .55],
                      fill=mix(base, (205, 218, 255), flash * (.35 + .12 * j)))
    for layer, (amp, base, col) in enumerate(((22, 262, (30, 40, 62)), (13, 276, (24, 38, 48)))):
        pts = [(0, H)] + [(x, base + math.sin(x * .025 + layer * 2) * amp * .6 + math.sin(x * .09) * amp * .2) for x in range(0, 276, 5)] + [(W, H)]
        d.polygon(pts, fill=mix(col, (130, 150, 200), flash * .5))
    d.rectangle([0, HORIZON, W, H], fill=mix((22, 46, 36), (120, 160, 140), flash * .6))
    for i in range(70):
        y = HORIZON + 6 + (i * 37) % 190
        x = (i * 83) % W
        d.ellipse([x, y, x + 6 + i % 19, y + 2 + i % 3], fill=mix((30, 40, 44) if i % 3 else (52, 70, 96), (190, 210, 255), flash * .7))
    return img


def grass(d, t, flash, lo, hi):
    wind = 7 + 4 * math.sin(t * 2.3)
    for x, y, k in GRASS:
        if not lo <= y < hi:
            continue
        depth = (y - HORIZON) / 195
        h = 3 + depth * 17 * (.5 + k)
        bend = (wind + 3 * math.sin(t * 7 + x * .08 + k * 6)) * h / 14
        col = mix(mix((34, 74, 46), (96, 138, 66), k * depth + .15), (215, 240, 200), flash * .65)
        d.line([(x, y), (x + bend * .4, y - h * .65), (x + bend, y - h * .9)], fill=col, width=1)


def rain(d, t, flash, heavy=1.0):
    for i, (x, y, k) in enumerate(RAIN[:int(len(RAIN) * heavy)]):
        sp = 420 + 260 * k
        px = (x + t * sp * .34) % 340 - 40
        py = (y + t * sp) % 500 - 10
        col = mix((88, 106, 150), (245, 250, 255), flash * .9 + (k - .5) * .5)
        d.line([(px, py), (px + 3 + 3 * k, py + 9 + 9 * k)], fill=col, width=1)
    for i in range(60):  # splash rings
        ph = (t * 2.6 + i * .173) % 1
        x, y = (i * 71 + int(t * 2.6 + i * .173) * 53) % W, HORIZON + 14 + (i * 47) % 180
        d.arc([x - 1 - ph * 5, y - ph * 2, x + 1 + ph * 5, y + ph * 2], 180, 360, fill=mix((140, 170, 200), (40, 60, 60), ph))


def bolt(img, p0, p1, seed, power=1.0):
    main = jag(p0, p1, seed)
    r = random.Random(seed + 1)

    def paint(d):
        for i in (12, 24, 33, 45, 54):
            a = main[min(i, len(main) - 1)]
            b = (a[0] + r.uniform(-70, 70), a[1] + r.uniform(20, 75))
            d.line(jag(a, b, seed + i, 12, 4), fill=(96, 140, 230), width=1)
        d.line(main, fill=(130, 180, 255), width=int(5 * power) + 1, joint="curve")
        d.line(main, fill=(255, 255, 255), width=int(2 * power) + 1, joint="curve")
    return glow(img, paint, 9, 1.8)


def walker(d, x, y, s, t, flash, jolt=0.0, walking=True):
    """Adult seen from behind: raincoat, hood down, backpack."""
    ph = t * 5.2 if walking else 0
    bob = -abs(math.sin(ph)) * 2 * s
    j = jolt

    def P(px, py):
        return (x + px * s + j * random.Random(int(t * 60 + px * 7 + py)).uniform(-2, 2), y + py * s + bob * (py < -20))
    lit = lambda c: mix(c, (235, 245, 255), flash * .45)
    d.ellipse([x - 20 * s, y - 3 * s, x + 20 * s, y + 4 * s], fill=(10, 24, 22))
    for side in (-1, 1):
        lift = max(0, math.sin(ph) * side) * 9
        knee = P(side * (6 + 3 * j), -27 - lift * .7)
        foot = P(side * (7 + 9 * j), -2 - lift)
        limb(d, [P(side * 5, -48), knee, foot], 8 * s, lit((44, 54, 84)))
        limb(d, [(foot[0] - 1, foot[1]), (foot[0] + 3 * s * side, foot[1] + 1)], 6 * s, lit((84, 56, 40)))
    for side in (-1, 1):
        sw = math.sin(ph) * side * 5
        sh = P(side * 11, -76)
        elbow = P(side * (16 + 12 * j), -60 - 22 * j + sw * .4)
        hand = P(side * (17 + 17 * j), -44 - 48 * j + sw)
        limb(d, [sh, elbow, hand], 7 * s, lit((196, 128, 36)))
        dot(d, hand, 3.2 * s, lit(SKIN))
    d.polygon([P(-13, -80), P(13, -80), P(15, -46), P(7, -42), P(-7, -42), P(-15, -46)], fill=lit((224, 152, 44)), outline=INK)
    d.line([P(0, -80), P(0, -44)], fill=lit((170, 106, 30)))
    d.polygon([P(-9, -74), P(9, -74), P(10, -54), P(-10, -54)], fill=lit((66, 92, 84)), outline=INK)
    d.line([P(-7, -66), P(7, -66)], fill=lit((110, 140, 124)))
    limb(d, [P(0, -82), P(0, -86)], 7 * s, lit(SKIN_D))
    hx, hy = P(0, -93)
    d.ellipse([hx - 8 * s, hy - 9 * s, hx + 8 * s, hy + 9 * s], fill=lit((66, 42, 30)), outline=INK)
    for k in range(-3, 4):
        d.line([(hx + k * 2 * s, hy - 6 * s), (hx + k * 2.4 * s + 2 * math.sin(t * 9 + k), hy + 7 * s)], fill=lit((104, 68, 44)))
    d.arc([P(-12, -88)[0], P(-12, -88)[1], P(12, -72)[0], P(12, -72)[1]], 0, 180, fill=lit((246, 184, 70)), width=int(3 * s))


def scene1(t):
    strike = 5.6
    flash = max(0, 1 - abs(t - 1.7) * 4) * .7 + max(0, 1 - abs(t - 3.4) * 5) * .6
    if t >= strike:
        flash = clamp(1.15 - (t - strike) * .7) * (.75 + .25 * math.sin(t * 60))
    img = sky(t, flash)
    if abs(t - 1.7) < .18:
        img = bolt(img, (40, -5), (78, 262), 3 + int(t * 14), .4)
    if abs(t - 3.4) < .14:
        img = bolt(img, (245, -5), (206, 268), 9 + int(t * 14), .4)
    s = lerp(2.0, 1.55, ease(t / 7))
    fy = lerp(452, 422, ease(t / 7))
    d = ImageDraw.Draw(img)
    grass(d, t, flash, HORIZON, fy)
    if strike <= t < strike + 1.3:
        img = bolt(img, (176, -10), (206, 372), 40 + int(t * 16), 1.6 - (t - strike))
        d = ImageDraw.Draw(img)
        for i in range(70):  # mud thrown from the ground strike
            r = random.Random(i)
            a, v, u = r.uniform(.25, math.pi - .25), r.uniform(40, 150), t - strike
            dot(d, (206 + math.cos(a) * v * u, 372 - math.sin(a) * v * u + 150 * u * u), r.uniform(.6, 2), (86, 64, 46))
        for k in range(3):  # ground current
            rr = ((t - strike) * 140 + k * 28) % 150
            d.arc([206 - rr, 372 - rr * .3, 206 + rr, 372 + rr * .3], 0, 360, fill=ZAP)
    jolt = clamp((t - strike - .12) * 6) * clamp(1 - (t - strike - .9))
    walker(d, 128 + math.sin(t) * 3, fy, s, min(t, strike), flash, jolt, t < strike)
    if t < strike:
        for i in range(14):
            ph = (t * 3.3 + i / 14) % 1
            sx = 128 + (-1) ** i * (7 + ph * 12) * s
            dot(d, (sx + (i % 5) - 2, fy - math.sin(ph * math.pi) * 9 - (i % 3)), 1, (150, 175, 205) if i % 2 else (98, 74, 54))
    else:
        img = glow(img, lambda g: [g.line(jag((128, fy - 100 * s), (128 + k * 14, fy), int(t * 20) + k, 9, 4), fill=ZAP) for k in (-1, 0, 1)], 6, jolt)
        d = ImageDraw.Draw(img)
    grass(d, t, flash, fy, H)
    rain(d, t, flash)
    z = 1 + .08 * t / 8 + (.12 * max(0, 1 - (t - strike) * 2) if t > strike else 0)
    img = camera(img, z, 135, 290, 5 * flash if t > strike else 0, int(t * 30))
    if t > 7.45:
        img = Image.blend(img, Image.new("RGB", img.size, "white"), ease((t - 7.45) / .5))
    return img


# --------------------------------------------------------------- anatomy
def anatomy_bg(t, tint=(20, 26, 56)):
    img = gradient(mix(tint, (0, 0, 0), .35), tint)
    d = ImageDraw.Draw(img)
    for x in range(int(t * 4) % 18 - 18, W, 18):
        d.line([(x, 0), (x, H)], fill=mix(tint, (80, 120, 200), .12))
    for y in range(int(t * 7) % 18 - 18, H, 18):
        d.line([(0, y), (W, y)], fill=mix(tint, (80, 120, 200), .12))
    for i in range(110):
        x = (i * 97 + math.sin(t + i) * 12) % W
        y = (i * 53 - t * (8 + i % 13)) % H
        d.point((x, y), fill=(110, 160, 230) if i % 4 else (220, 240, 255))
    return img


HEAD = (135, 74)
ARMS = [[(96, 132), (72, 190), (60, 256), (54, 286)], [(174, 132), (198, 190), (210, 256), (216, 286)]]
LEGS = [[(116, 250), (110, 342), (106, 440), (96, 458)], [(154, 250), (160, 342), (164, 440), (174, 458)]]
TORSO = [(122, 100), (94, 118), (90, 140), (104, 200), (102, 252), (135, 272), (168, 252), (166, 200), (180, 140), (176, 118), (148, 100)]


def silhouette(d, fill, edge):
    for col, grow in ((edge, 4), (fill, 0)):
        for a in ARMS:
            limb(d, a, 22 + grow, col, col)
            dot(d, a[-1], 9 + grow / 2, col)
        for l in LEGS:
            limb(d, l, 29 + grow, col, col)
        d.polygon(TORSO, fill=col, outline=edge)
        d.ellipse([HEAD[0] - 24 - grow / 2, HEAD[1] - 30 - grow / 2, HEAD[0] + 24 + grow / 2, HEAD[1] + 28 + grow / 2], fill=col)
        d.rectangle([123 - grow / 2, 92, 147 + grow / 2, 112], fill=col)


def muscles(d, t, level=1.0):
    def fibers(a, b, width, seed):
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy)
        nx, ny = -dy / L, dx / L
        sq = 1 + .25 * max(0, math.sin(t * 19 + seed)) * level
        for k in range(-3, 4):
            o = k / 3 * width / 2
            mid = ((a[0] + b[0]) / 2 + nx * o * 1.5 * sq, (a[1] + b[1]) / 2 + ny * o * 1.5 * sq)
            d.line([(a[0] + nx * o * .4, a[1] + ny * o * .4), mid, (b[0] + nx * o * .4, b[1] + ny * o * .4)],
                   fill=MUS_L if k % 2 else MUS, width=2)
    for a in ARMS:
        fibers(a[0], a[1], 15, 1)
        fibers(a[1], a[2], 13, 2)
    for l in LEGS:
        fibers(l[0], l[1], 22, 3)
        fibers(l[1], l[2], 17, 4)
    for s in (-1, 1):
        fibers((135 + s * 3, 128), (135 + s * 40, 122), 22, 5)
        fibers((135 + s * 26, 165), (135 + s * 24, 240), 14, 6)
        for k in range(4):
            y = 188 + k * 14
            d.rectangle([135 + s * 2 - (13 if s < 0 else 0), y, 135 + s * 2 + (13 if s > 0 else 0), y + 11], fill=MUS, outline=MUS_D)


def skeleton(d):
    d.ellipse([117, 50, 153, 88], outline=BONE, width=2)
    d.arc([121, 76, 149, 98], 0, 180, fill=BONE, width=3)
    for x in (127, 143):
        d.ellipse([x - 4, 68, x + 4, 76], fill=BONE_D)
    for y in range(96, 258, 8):
        d.rectangle([132, y, 138, y + 5], fill=BONE, outline=BONE_D)
    for k in range(8):
        y, w = 124 + k * 9, 30 + math.sin((k + 1) / 9 * math.pi) * 9
        d.arc([135 - w, y - 7, 133, y + 16], 165, 285, fill=BONE, width=2)
        d.arc([137, y - 7, 135 + w, y + 16], 255, 375, fill=BONE, width=2)
    d.line([(100, 122), (132, 116), (138, 116), (170, 122)], fill=BONE, width=3)
    d.polygon([(110, 240), (130, 256), (140, 256), (160, 240), (156, 268), (135, 262), (114, 268)], outline=BONE)
    for chain in ARMS + LEGS:
        for a, b in zip(chain[:2], chain[1:3]):
            d.line([a, b], fill=BONE, width=4)
            dot(d, a, 3.5, BONE)
            dot(d, b, 3.5, BONE_D)
    for a in ARMS:
        for k in range(-2, 3):
            d.line([a[2], (a[3][0] + k * 4, a[3][1] + 8 - abs(k))], fill=BONE)


VESSELS = [[(132, 160), (130, 112), (128, 80)], [(132, 160), (100, 130), (74, 188), (62, 254)], [(132, 160), (142, 200), (140, 250), (118, 280), (112, 340), (108, 436)],
           [(142, 150), (172, 130), (196, 188), (208, 254)], [(142, 200), (156, 280), (162, 340), (166, 436)]]
NERVES = [[(135, 66), (135, 110), (135, 250)], [(135, 112), (100, 126), (68, 190), (56, 280)], [(135, 112), (170, 126), (202, 190), (214, 280)],
          [(135, 245), (116, 262), (107, 345), (100, 452)], [(135, 245), (154, 262), (163, 345), (170, 452)]] + \
         [[(135, 135 + k * 16), (135 + s * 24, 140 + k * 16), (135 + s * 36, 152 + k * 16)] for k in range(6) for s in (-1, 1)]


def vessels(d, t):
    for i, v in enumerate(VESSELS):
        d.line(v, fill=ART, width=3 if i < 3 else 2)
        d.line([(x + 6, y + 2) for x, y in v], fill=VEIN, width=2)
        for k in range(5):
            dot(d, along(v, t * .5 + k / 5), 1.8, (255, 120, 120))


def heart_icon(d, x, y, s, beat):
    s *= 1 + .14 * beat
    pts = []
    for i in range(40):
        a = i / 40 * TAU
        pts.append((x + 16 * math.sin(a) ** 3 * s / 16, y - (13 * math.cos(a) - 5 * math.cos(2 * a) - 2 * math.cos(3 * a) - math.cos(4 * a)) * s / 16))
    d.polygon(pts, fill=ART, outline=(255, 140, 130))
    d.line([(x - s * .2, y - s * .5), (x - s * .25, y - s * 1.05)], fill=ART, width=max(2, int(s * .2)))
    d.line([(x + s * .25, y - s * .5), (x + s * .45, y - s * .95)], fill=VEIN, width=max(2, int(s * .18)))


def body(t, layers=(1, 1, 1, 1), beat_rate=9.0):
    img = anatomy_bg(t)
    d = ImageDraw.Draw(img)
    silhouette(d, (86, 46, 66), SKIN)
    if layers[0]:
        muscles(d, t)
    if layers[1]:
        skeleton(d)
    if layers[2]:
        vessels(d, t)
    if layers[3]:
        for n in NERVES:
            d.line(n, fill=NERVE, width=1)
        d.ellipse([122, 54, 148, 72], fill=(226, 140, 160), outline=NERVE)
    heart_icon(d, 143, 162, 14, max(0, math.sin(t * beat_rate)) ** 4)
    return img


OUTLINE_PATH = [(135, 40), (110, 60), (122, 100), (94, 118), (60, 250), (54, 290), (72, 250), (100, 160), (102, 252), (92, 350), (92, 455), (112, 455), (135, 280),
                (158, 455), (178, 455), (176, 345), (168, 252), (170, 160), (198, 250), (216, 290), (210, 250), (176, 118), (148, 100), (160, 60), (135, 40)]


def body_current(img, t, progress=1.0):
    paths = [OUTLINE_PATH, [(148, 46), (150, 100), (168, 140), (156, 220), (166, 300), (172, 455)], [(120, 48), (112, 104), (96, 150), (112, 230), (104, 340), (98, 455)]]

    def paint(d):
        for i, p in enumerate(paths):
            upto = [along(p, min(.999, progress) * k / 60) for k in range(61)]
            d.line(jag_path(upto, int(t * 18) + i), fill=ZAP, width=2)
            if progress >= .99:
                sparks(d, p, t, 16, .35 + .1 * i)
            else:
                dot(d, upto[-1], 4, ZAP_W)
    return glow(img, paint, 7, 1.4)


def jag_path(pts, seed, a=3.0):
    r = random.Random(seed)
    return [(x + r.uniform(-a, a), y + r.uniform(-a, a)) for x, y in pts]


def macro_skin(t):
    img = anatomy_bg(t, (30, 30, 66))
    d = ImageDraw.Draw(img)
    wave_ = lambda y, x: y + math.sin(x * .05) * 6 + math.sin(x * .17 + t * 3) * 2
    for y0, col in ((150, (238, 180, 138)), (178, (206, 110, 112)), (270, (226, 182, 82)), (338, MUS_D)):
        d.polygon([(0, H)] + [(x, wave_(y0, x)) for x in range(0, 276, 5)] + [(W, H)], fill=col)
    r = random.Random(2)
    for _ in range(260):  # epidermis cells
        x, y = r.uniform(0, W), r.uniform(153, 172)
        y = wave_(y, x)
        d.ellipse([x, y, x + 9, y + 5], fill=(226, 158, 122), outline=(176, 104, 88))
    for _ in range(420):  # dermis collagen
        x, y = r.uniform(0, W), r.uniform(186, 262)
        d.arc([x, y, x + 14, y + 7], r.uniform(0, 180), r.uniform(200, 340), fill=(232, 146, 138))
    for _ in range(120):  # fat lobules
        x, y = r.uniform(-5, W), r.uniform(276, 324)
        d.ellipse([x, y, x + 17, y + 14], fill=(244, 208, 106), outline=(182, 134, 56))
    for k in range(17):
        y = 346 + k * 9
        d.line([(x, y + math.sin(x * .04 + k) * 3 + max(0, math.sin(t * 17 + k)) * math.sin(x * .12) * 3) for x in range(0, 276, 5)], fill=MUS if k % 2 else MUS_L, width=5)
    for x in (42, 122, 214):  # hair follicles and sweat glands
        d.line([(x + 12, 96), (x + 6, 134), (x, 158), (x - 6, 226)], fill=(70, 46, 40), width=2)
        dot(d, (x - 6, 228), 6, (150, 80, 96))
    for base, col, w in ((238, ART, 7), (252, VEIN, 7), (210, NERVE, 2)):
        path = [(x, base + math.sin(x * .045 + base) * 13) for x in range(-5, 281, 5)]
        d.line(path, fill=col, width=int(w + max(0, math.sin(t * 10)) * 2))
        sparks(d, path, t, 9, .5, (255, 230, 200))

    def paint(g):
        for k in range(3):
            y = 140 + k * 6
            g.line(jag((-5, y), (275, y + 6), int(t * 20) + k, 14, 5), fill=ZAP if k else ZAP_W, width=1 + (k == 0))
        for x in (60, 190):
            g.line(jag((x, 148), (x + 30, 372), int(t * 14) + x, 16, 5), fill=(70, 150, 230))
    return glow(img, paint, 7, 1.4)


def fibers_view(t):
    img = anatomy_bg(t, (52, 14, 36))
    d = ImageDraw.Draw(img)
    for k in range(-2, 11):
        y = k * 54
        tw = max(0, math.sin(t * 15 - k * .9)) ** 2
        top = [(x, y + x * .28 + math.sin(x * .02 + k) * 5 - tw * 9 * math.sin(x / W * math.pi)) for x in range(-10, 285, 8)]
        bot = [(x, yy + 36 + tw * 18 * math.sin(clamp(x / W) * math.pi)) for x, yy in top]
        d.polygon(top + bot[::-1], fill=mix(MUS, MUS_L, tw), outline=INK)
        for j in range(1, 6):
            d.line([(x, lerp(a, b, j / 6)) for (x, a), (_, b) in zip(top, bot)], fill=MUS_D)
        step = 12 - 4 * tw
        x = (k * 7) % 12
        while x < W:
            i = int((x + 10) / 8)
            if i < len(top):
                d.line([(x, top[i][1] + 3), (x - 3, bot[i][1] - 3)], fill=(232, 130, 120))
            x += step
        dot(d, (60 + (k * 71) % 160, y + 24 + (60 + (k * 71) % 160) * .28), 4, (110, 70, 150))
    return glow(img, lambda g: [sparks(g, [(-10, 60 + k * 110), (280, 141 + k * 110)], t + k * .2, 6, .9, ZAP_W, 2) for k in range(4)], 6)


def cells_view(t):
    img = anatomy_bg(t, (18, 40, 66))
    d = ImageDraw.Draw(img)
    r = random.Random(8)
    cells = []
    for gy in range(-1, 14):
        for gx in range(-1, 8):
            x = gx * 40 + (gy % 2) * 20 + r.uniform(-4, 4) + math.sin(t * 3 + gy) * 2
            y = gy * 37 + r.uniform(-4, 4) - (t * 12) % 37
            lit = max(0, math.sin(t * 7 - (x + y) * .025)) ** 3
            d.ellipse([x - 19, y - 18, x + 19, y + 18], fill=mix((150, 78, 110), (140, 220, 255), lit), outline=(240, 160, 176), width=2)
            d.ellipse([x - 7, y - 6, x + 6, y + 6], fill=mix((94, 50, 126), (255, 255, 255), lit))
            for k in range(4):
                a = t + k * 1.6 + gx
                dot(d, (x + math.cos(a) * 12, y + math.sin(a) * 11), 1.5, (255, 196, 110))
            cells.append((x, y, lit))
    return glow(img, lambda g: [g.ellipse([x - 8, y - 8, x + 8, y + 8], outline=mix((0, 0, 0), ZAP, l)) for x, y, l in cells if l > .5], 8, 1.5)


def scene2(t):
    if t < 4.2:
        img = body_current(body(t), t, ease(t / 2.2))
        img = camera(img, 1 + .35 * ease((t - 1.5) / 2.7), 135, lerp(250, 175, ease((t - 1.5) / 2.7)))
        label = "THE CURRENT OFTEN RACES OVER THE SKIN"
    elif t < 6.6:
        img = camera(macro_skin(t), 1.05 + .2 * ease((t - 4.2) / 2.4), 135, 250)
        label = "SOME CAN PASS THROUGH TISSUE"
    elif t < 8.4:
        img = camera(fibers_view(t), 1.3 - .2 * ease((t - 6.6) / 1.8), 135, 240)
        label = "MUSCLES CONTRACT ON THEIR OWN"
    else:
        img = camera(cells_view(t), 1 + .4 * ease((t - 8.4) / 1.6))
        label = "IT REACHES DOWN TO CELLS"
    text(img, label, 34, 13)
    return img


# --------------------------------------------------------------- heart
def ecg(x, chaos_from):
    """ECG value at time x (s): sinus rhythm, then ventricular fibrillation."""
    if x >= chaos_from:
        k = clamp((x - chaos_from) * 2)
        vf = .55 * math.sin(x * 29) + .3 * math.sin(x * 43 + 1) + .22 * math.sin(x * 17.3)
        return vf * k * (.8 + .2 * math.sin(x * 3))
    p = (x / .8) % 1
    g = lambda c, w: math.exp(-((p - c) / w) ** 2)
    return .15 * g(.16, .035) - .18 * g(.28, .012) + g(.31, .014) - .28 * g(.345, .014) + .3 * g(.55, .06)


def monitor(img, box, t, chaos_from, label=True):
    x0, y0, x1, y1 = box
    d = ImageDraw.Draw(img)
    d.rectangle([x0 - 4, y0 - 4, x1 + 4, y1 + 4], fill=(62, 70, 86), outline=INK)
    d.rectangle(box, fill=(4, 18, 16))
    for x in range(x0, x1, 12):
        d.line([(x, y0), (x, y1)], fill=(14, 52, 40))
    for y in range(y0, y1, 12):
        d.line([(x0, y), (x1, y)], fill=(14, 52, 40))
    mid, amp = (y0 + y1) / 2 + 6, (y1 - y0) * .34
    pts = [(x, mid - ecg(t - (x1 - x) / 70, chaos_from) * amp) for x in range(x0 + 2, x1 - 2)]
    bad = t > chaos_from
    img2 = glow(img, lambda g: (g.line(pts, fill=(255, 80, 70) if bad else (70, 255, 140)), dot(g, pts[-1], 2, (255, 255, 255))), 4)
    img.paste(img2)
    if label:
        d = ImageDraw.Draw(img)
        d.fontmode = "1"
        d.text((x0 + 5, y0 + 2), "IRREGULAR: VF" if bad else "NORMAL RHYTHM", font=font(10),
               fill=(255, 90, 80) if bad and int(t * 4) % 2 == 0 else (110, 230, 150))


def big_heart(t, chaos):
    img = anatomy_bg(t, (46, 14, 40))
    d = ImageDraw.Draw(img)
    for s in (-1, 1):
        for k in range(7):
            d.arc([135 + s * 20 - 140, 60 + k * 52, 135 + s * 20 + 140, 190 + k * 52], 200 if s < 0 else 290, 250 if s < 0 else 340, fill=(120, 108, 96), width=7)
    if chaos:
        beat = 0
        q = lambda x, y: (x + math.sin(t * 41 + y * .09) * 2.4, y + math.cos(t * 37 + x * .11) * 2.4)
    else:
        beat = max(0, math.sin(t * TAU / .8)) ** 3
        q = lambda x, y: (135 + (x - 135) * (1 - .055 * beat), 235 + (y - 235) * (1 - .055 * beat))
    P = lambda pts: [q(*p) for p in pts]
    d.line(P([(140, 170), (138, 92), (164, 72), (192, 92), (194, 190)]), fill=ART, width=26, joint="curve")
    for x in (146, 164, 180):
        d.line(P([(x, 80), (x + 2, 46)]), fill=ART, width=9)
    d.line(P([(82, 90), (86, 190)]), fill=VEIN, width=24)
    d.line(P([(92, 330), (84, 410)]), fill=VEIN, width=24)
    d.line(P([(132, 186), (120, 128), (74, 116)]), fill=(112, 92, 190), width=18, joint="curve")
    outer = [(78, 196), (96, 170), (130, 180), (166, 166), (206, 190), (218, 240), (204, 300), (170, 362), (150, 388), (118, 366), (84, 310), (68, 248)]
    d.polygon(P(outer), fill=MUS, outline=(255, 130, 120))
    for k in range(26):
        y = 200 + k * 7
        d.arc([q(70, y)[0], y - 20, q(214, y)[0], y + 16], 30, 150, fill=MUS_D if k % 2 else MUS_L)
    ra = [(84, 204), (104, 188), (128, 196), (130, 238), (106, 248), (82, 236)]
    la = [(146, 190), (174, 182), (200, 200), (202, 232), (168, 246), (144, 232)]
    rv = [(86, 262), (108, 256), (130, 262), (134, 312), (142, 356), (118, 346), (94, 306)]
    lv = [(150, 262), (176, 256), (200, 260), (192, 304), (164, 356), (156, 340), (150, 300)]
    for ch, col in ((ra, (70, 24, 72)), (rv, (66, 22, 68)), (la, (118, 20, 36)), (lv, (112, 18, 32))):
        d.polygon(P(ch), fill=col, outline=(240, 130, 130))
        cx, cy = np.mean(ch, 0)
        for i in range(9):
            a = t * (2.5 + i % 3) + i * 2.1
            dot(d, q(cx + math.cos(a) * (4 + i * 1.6), cy + math.sin(a) * (3 + i * 1.9)), 2.6, (246, 76, 80) if cx > 135 else (168, 80, 160))
    op = (1 - beat) if not chaos else .4 + .4 * math.sin(t * 33)
    for cx, cy in ((106, 254), (172, 250)):  # AV valves
        for s in (-1, 1):
            d.line(P([(cx + s * 21, cy - 2), (cx + s * (2 + 9 * op), cy + 3 + 13 * op)]), fill=BONE, width=3)
            d.line(P([(cx + s * (2 + 9 * op), cy + 3 + 13 * op), (cx + s * 12, cy + 50)]), fill=BONE_D)
    paths = [[(96, 196), (112, 220), (133, 250)], [(96, 196), (140, 200), (184, 202)], [(133, 250), (141, 268), (143, 330), (152, 376)],
             [(143, 330), (116, 356), (92, 300), (92, 270)], [(152, 376), (188, 330), (204, 262)], [(143, 300), (126, 330)], [(146, 320), (170, 340)]]

    def paint(g):
        for i, p in enumerate(paths):
            pp = P(p)
            g.line(pp, fill=(120, 96, 20), width=2)
            if chaos:
                for k in range(3):
                    r = random.Random(int(t * 16) * 31 + i * 7 + k)
                    a = q(r.uniform(90, 196), r.uniform(200, 370))
                    g.line(jag(a, (a[0] + r.uniform(-34, 34), a[1] + r.uniform(-34, 34)), i + k + int(t * 16), 8, 3), fill=ZAP if k else (255, 110, 90), width=2)
            else:
                ph = (t / .8) % 1
                lo, hi = [(0, .25), (0, .25), (.3, .5), (.45, .65), (.45, .65), (.45, .65), (.45, .65)][i]
                if lo <= ph <= hi:
                    u = (ph - lo) / (hi - lo)
                    for k in range(5):
                        dot(g, along(pp, max(0, min(.999, u - k * .06))), 4 - k * .6, NERVE)
        dot(g, q(96, 196), 6, NERVE)
        dot(g, q(133, 250), 5, NERVE)
    return glow(img, paint, 6, 1.3)


def scene3(t):
    chaos = t > 6.4
    if t < 2.8:
        img = body(t, (0, 1, 1, 0), TAU / .8)
        img = camera(img, 1.4 + 2.3 * ease(t / 2.8), 137, lerp(190, 164, ease(t / 2.8)))
        label = "THE BIGGEST DANGER: THE HEART"
    else:
        img = big_heart(t, chaos)
        a = (t - 2.8) * .8
        img = camera(img, 1.1 + .08 * math.sin(a), 135 + math.sin(a) * 14, 235 + math.cos(a) * 12, 1.5 if chaos else 0, int(t * 30))
        label = "THE SIGNAL TURNS CHAOTIC. BLOOD STOPS MOVING." if chaos else "A NATURAL SPARK RUNS EVERY BEAT"
    monitor(img, (12, 398, 257, 456), t, 6.4)
    text(img, label, 30, 13)
    return img


# --------------------------------------------------------------- nerves and muscles
def neurons(t):
    img = anatomy_bg(t, (24, 14, 56))
    somas = [(70, 120), (196, 186), (92, 300), (208, 372), (50, 420), (230, 66)]
    paths = []
    d = ImageDraw.Draw(img)
    for i, s in enumerate(somas):
        r = random.Random(i)
        for k in range(8):
            a = k / 8 * TAU + r.uniform(-.3, .3)
            end = (s[0] + math.cos(a) * r.uniform(34, 66) + math.sin(t * 1.5 + k) * 3, s[1] + math.sin(a) * r.uniform(34, 66))
            p = jag(s, end, i * 20 + k, 9, 3)
            d.line(p, fill=(150, 108, 190), width=3)
            for j in (3, 6):
                q_ = (p[j][0] + r.uniform(-20, 20), p[j][1] + r.uniform(-20, 20))
                d.line(jag(p[j], q_, j + k, 5, 2), fill=(118, 84, 168), width=1)
            paths.append(p)
    for i, s in enumerate(somas):
        n = somas[(i + 1) % len(somas)]
        ax = jag(s, n, 99 + i, 22, 4)
        d.line(ax, fill=(176, 130, 200), width=4)
        for u in range(1, 9):
            p = along(ax, u / 9)
            d.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], fill=(214, 186, 226))
        paths.append(ax)
    for s in somas:
        d.ellipse([s[0] - 15, s[1] - 14, s[0] + 15, s[1] + 14], fill=(190, 130, 196), outline=(240, 200, 240), width=2)
        dot(d, s, 6, (90, 50, 130))
    return glow(img, lambda g: [sparks(g, p, t + i * .13, 2, 1.1, NERVE if i % 3 else ZAP_W, 2.4) for i, p in enumerate(paths)], 7, 1.5)


def arm_view(t):
    img = anatomy_bg(t, (22, 34, 62))
    d = ImageDraw.Draw(img)
    sh = lambda k: (math.sin(t * 47 + k) * 3, math.cos(t * 39 + k) * 3)
    limb(d, [(-30, 420), (70, 345), (140, 270)], 70, SKIN)
    hx, hy = 156 + sh(0)[0], 248 + sh(0)[1]
    limb(d, [(128, 282), (hx, hy)], 48, SKIN)
    for k, (dx, dy, L) in enumerate(((-30, -46, 1), (-6, -62, 1.12), (20, -62, 1.1), (44, -48, .92))):
        m = (hx + dx * .75 + sh(k)[0], hy + dy * L * .8 + sh(k)[1])
        tip = (hx + dx * 1.35 + sh(k + 3)[0] * 1.5, hy + dy * L * 1.75 + sh(k + 3)[1])
        limb(d, [(hx + dx * .3, hy + dy * .35), m, tip], 17, SKIN)
        d.arc([m[0] - 7, m[1] - 5, m[0] + 7, m[1] + 5], 20, 160, fill=SKIN_D)
    limb(d, [(hx + 8, hy + 10), (hx + 48, hy + 6 + sh(5)[1]), (hx + 66, hy - 26)], 19, SKIN)
    d.ellipse([hx - 34, hy - 26, hx + 34, hy + 28], fill=SKIN)

    def fern(a, ang, length, depth, seed):  # Lichtenberg figure
        if depth == 0:
            return
        r = random.Random(seed)
        b = (a[0] + math.cos(ang) * length, a[1] + math.sin(ang) * length)
        d.line(jag(a, b, seed, 3, 2), fill=(188, 62, 70), width=max(1, depth - 2))
        fern(b, ang + r.uniform(-.35, .1), length * .78, depth - 1, seed * 3 + 1)
        fern(b, ang + r.uniform(.35, .9) * r.choice((-1, 1)), length * .62, depth - 2 if depth > 1 else 0, seed * 3 + 2)
    fern((18, 390), -.72, 40, 6, 4)
    fern((60, 352), -.55, 26, 5, 11)
    for i in range(70):
        r = random.Random(i)
        dot(d, (r.uniform(0, 170), 440 - r.uniform(0, 1) * 130 - i % 9 * 4), .7, SKIN_D)
    return glow(img, lambda g: [g.line(jag((-10, 400), (hx + k * 16, hy - 60), int(t * 17) + k, 16, 5), fill=(60, 150, 230)) for k in (-1, 1)], 6)


def face(img, t, cx, cy, s, eye=1.0, mouth=1.0, wet=True, hair=(66, 42, 30), skin=SKIN):
    d = ImageDraw.Draw(img)
    E = lambda x, y, rx, ry, **kw: d.ellipse([cx + (x - rx) * s, cy + (y - ry) * s, cx + (x + rx) * s, cy + (y + ry) * s], **kw)
    L = lambda pts, **kw: d.line([(cx + x * s, cy + y * s) for x, y in pts], **kw)
    E(0, -10, 62, 68, fill=hair)
    for k in (-1, 1):
        E(k * 55, 6, 10, 15, fill=skin, outline=SKIN_D)
    d.polygon([(cx + x * s, cy + y * s) for x, y in ((-52, -34), (-30, -54), (30, -54), (52, -34), (50, 26), (26, 62), (0, 72), (-26, 62), (-50, 26))], fill=skin)
    for k in range(-6, 7):
        L([(k * 8, -62), (k * 9 + 5, -36 + (k % 3) * 6)], fill=hair, width=int(7 * s))
    blink = 1 if (t % 2.1) > .12 else .1
    for k in (-1, 1):
        E(k * 23, -4, 14, 10 * eye * blink, fill=(244, 240, 235), outline=INK)
        E(k * 23 + math.sin(t * 13) * 1.5, -4, 5, 5 * blink, fill=(70, 96, 120))
        E(k * 23 + math.sin(t * 13) * 1.5, -4, 2, 2 * blink, fill=INK)
        L([(k * 9, -22 - 5 * eye), (k * 36, -20 - eye)], fill=hair, width=int(4 * s))
    L([(2, -2), (-5, 24), (5, 25)], fill=SKIN_D, width=int(2 * s))
    E(0, 45, 13, 2 + 12 * mouth, fill=(92, 34, 42), outline=(172, 84, 84))
    if wet:
        for i in range(9):
            r = random.Random(i)
            x, y = r.uniform(-45, 45), (r.uniform(-40, 60) + t * 24) % 100 - 40
            E(x, y, .8, 2, fill=(188, 222, 250))


def scene4(t):
    if t < 3.6:
        img = camera(neurons(t), 1.45 - .4 * ease(t / 3.6), 135 + 24 * math.sin(t * .7), 230)
        label = "NERVE SIGNALS GET SCRAMBLED"
    elif t < 5.9:
        img = camera(fibers_view(t * 1.3), 1 + .35 * ease((t - 3.6) / 2.3), 100 + 30 * (t - 3.6), 250)
        label = "MUSCLES SEIZE AND CAN BE INJURED"
    elif t < 8.6:
        img = camera(arm_view(t), 1 + .18 * ease((t - 5.9) / 2.7), 130, 250)
        label = "SKIN MAY SHOW FERN-LIKE MARKS"
    else:
        img = anatomy_bg(t, (26, 32, 58))
        d = ImageDraw.Draw(img)
        limb(d, [(135, 300), (135, 340)], 56, SKIN_D)
        d.polygon([(20, 480), (50, 362), (110, 334), (160, 334), (220, 362), (250, 480)], fill=(206, 136, 38), outline=INK)
        face(img, t, 135 + math.sin(t * 50) * 1.2, 250, 1.55, 1.3, .8 + .1 * math.sin(t * 8))
        d = ImageDraw.Draw(img)
        rain(d, t, .2, .35)
        img = camera(img, 1 + .25 * ease((t - 8.6) / 2.4), 135, 240)
        label = "DAZE, CONFUSION, RINGING EARS"
    text(img, label, 34, 13)
    return img


# --------------------------------------------------------------- aftermath
def lying(d, x, y, t, lit=0.0):
    b = math.sin(t * 2) * .6
    d.ellipse([x - 66, y - 8, x + 66, y + 14], fill=(12, 26, 22))
    for o in (0, 6):
        limb(d, [(x + 12, y + o - 2), (x + 38, y + o), (x + 64, y + o + 1)], 9, (44, 54, 84))
        limb(d, [(x + 64, y + o + 1), (x + 68, y + o - 4)], 7, (84, 56, 40))
    limb(d, [(x - 28, y - b), (x + 12, y + 1)], 20, (224, 152, 44))
    limb(d, [(x - 24, y + 5), (x - 4, y + 15), (x + 14, y + 16)], 7, (196, 128, 36))
    dot(d, (x + 17, y + 16), 3, SKIN)
    d.ellipse([x - 52, y - 11, x - 34, y + 8], fill=(66, 42, 30), outline=INK)
    d.ellipse([x - 49, y - 11, x - 36, y + 3], fill=SKIN)
    d.line([(x - 46, y - 6), (x - 43, y - 6)], fill=INK)


def responder(d, x, y, t, kneel=0.0, run=False, flip=1, press=0.0, top=(196, 46, 50)):
    ph = t * 12
    hipy = y - lerp(36, 17, kneel)
    for s in (-1, 1):
        if run:
            foot = (x + math.sin(ph) * s * 15, y - max(0, math.cos(ph) * s) * 10)
            knee = ((x + foot[0]) / 2 + flip * 5, (hipy + foot[1]) / 2)
        else:
            knee = (x + flip * lerp(s * 4, 12, kneel), lerp(y - 18, y - 2, kneel) + s)
            foot = (x + lerp(s * 7, -flip * 12 + s * 3, kneel), y)
        limb(d, [(x + s * 3, hipy), knee, foot], 8, (30, 44, 78))
    sx, sy = x + flip * lerp(3, 10, kneel), hipy - 28 + press * 3
    limb(d, [(x, hipy), (sx, sy)], 18, top)
    d.line([(x - 6, hipy - 10), (x + 10 * flip, hipy - 14)], fill=(250, 236, 90), width=3)
    for s in (-1, 1):
        if run:
            hand = (sx + math.sin(ph) * -s * 14, sy + 18)
        else:
            hand = (sx + flip * (20 + s * 2) * max(kneel, .2), sy + 20 + press * 5)
        limb(d, [(sx, sy + 2), ((sx + hand[0]) / 2 + flip * 3, (sy + hand[1]) / 2 + 3), hand], 6, top)
        dot(d, hand, 3, (126, 200, 220))
    hx, hy = sx + flip * 4, sy - 15
    dot(d, (hx, hy), 8, SKIN)
    d.pieslice([hx - 9, hy - 10, hx + 9, hy + 8], 180, 360, fill=(44, 30, 26))
    dot(d, (hx + flip * 4, hy - 1), 1.2, INK)


def field_rescue(t):
    img = sky(t + 8, max(0, 1 - abs(t - 1.2) * 4) * .5)
    d = ImageDraw.Draw(img)
    grass(d, t, 0, HORIZON, 392)
    # ambulance arriving
    ax = lerp(340, 188, ease(t / 2.6))
    d.rectangle([ax - 40, 292, ax + 36, 330], fill=(226, 230, 236), outline=INK)
    d.polygon([(ax - 40, 330), (ax - 64, 330), (ax - 64, 314), (ax - 52, 300), (ax - 40, 300)], fill=(226, 230, 236), outline=INK)
    d.polygon([(ax - 52, 303), (ax - 42, 303), (ax - 42, 314), (ax - 61, 314)], fill=(90, 140, 180))
    d.rectangle([ax - 40, 314, ax + 36, 320], fill=(206, 46, 56))
    d.rectangle([ax - 6, 297, ax, 311], fill=(206, 46, 56))
    d.rectangle([ax - 10, 301, ax + 4, 307], fill=(206, 46, 56))
    for wx in (ax - 48, ax + 20):
        dot(d, (wx, 332), 9, INK)
        dot(d, (wx, 332), 4, (130, 136, 150))
    red = int(t * 6) % 2
    img = glow(img, lambda g: (dot(g, (ax - 30, 289), 4, (255, 40, 40) if red else (40, 90, 255)), dot(g, (ax + 26, 289), 4, (40, 90, 255) if red else (255, 40, 40))), 14, 2.2)
    d = ImageDraw.Draw(img)
    lying(d, 135, 404, t)
    k = ease((t - 2.2) / .6)
    x1 = lerp(-30, 72, ease(t / 2.2))
    x2 = lerp(310, 204, ease((t - .3) / 2.3))
    press = abs(math.sin(t * TAU * 1.8)) if t > 4.2 else 0
    responder(d, x1 + 4 * k, 424, t, k, t < 2.2, 1, press)
    responder(d, x2, 420, t + .4, ease((t - 2.6) / .6), t < 2.6, -1)
    if t > 3:
        d.rectangle([168, 414, 192, 432], fill=(246, 204, 50), outline=INK)
        d.rectangle([172, 418, 182, 424], fill=(20, 60, 40))
        dot(d, (188, 420), 2, (80, 255, 120) if int(t * 4) % 2 else (30, 90, 50))
        if t > 4:
            d.line([(172, 414), (150, 396), (128, 400)], fill=(230, 230, 230))
    grass(d, t, 0, 436, H)
    rain(d, t, 0, clamp(1 - t / 12))
    return camera(img, 1.15 + .2 * ease((t - 2) / 4), 135, 360)


def staff(img, x, y, scale, top, t, flip, press):
    """A larger clinician: draw on a small layer, then scale up with hard pixels."""
    layer = Image.new("RGBA", (90, 100))
    responder(ImageDraw.Draw(layer), 45, 90, t, 0, False, flip, press, top)
    big = layer.resize((int(90 * scale), int(100 * scale)), Image.NEAREST)
    img.paste(big, (int(x - 45 * scale), int(y - 90 * scale)), big)


def hospital(t):
    img = gradient((188, 214, 222), (120, 150, 166))
    d = ImageDraw.Draw(img)
    for x in range(0, W, 30):
        d.line([(x, 0), (x, 330)], fill=(166, 192, 204))
    d.rectangle([0, 330, W, H], fill=(84, 104, 122))
    for k in range(9):
        d.line([(k * 34, 330), (k * 70 - 140, H)], fill=(104, 126, 144))
    img = glow(img, lambda g: [g.ellipse([x - 26, 62, x + 26, 74], fill=(150, 150, 130)) for x in (60, 210)], 16, 1.6)
    d = ImageDraw.Draw(img)
    d.line([(34, 150), (34, 340)], fill=(90, 100, 116), width=3)
    d.rectangle([24, 152, 44, 184], fill=(214, 240, 246), outline=INK)
    dy = (t * 28) % 30
    dot(d, (34, 190 + dy), 1.5, (80, 160, 220))
    d.line([(34, 184), (44, 260), (74, 300)], fill=(220, 240, 250))
    monitor(img, (138, 130, 254, 214), t, 99, False)
    d = ImageDraw.Draw(img)
    d.fontmode = "1"
    d.text((144, 134), "HR %d" % (86 + int(t * 2) % 3), font=font(11), fill=(110, 240, 150))
    d.text((200, 134), "SpO2 97", font=font(11), fill=(110, 200, 250))
    staff(img, 216, 390, 1.9, (60, 140, 150), t * .3, -1, .5 + .5 * math.sin(t * 3))
    d = ImageDraw.Draw(img)
    d.rectangle([40, 322, 238, 348], fill=(232, 238, 244), outline=INK)
    d.rectangle([40, 348, 238, 358], fill=(100, 112, 130))
    for x in (52, 224):
        d.line([(x, 358), (x, 396)], fill=(80, 90, 108), width=5)
        dot(d, (x, 399), 6, INK)
    d.ellipse([46, 300, 88, 324], fill=(250, 250, 252), outline=INK)
    d.ellipse([62, 291, 86, 315], fill=SKIN, outline=INK)
    d.arc([62, 291, 86, 315], 110, 260, fill=(66, 42, 30), width=6)
    d.line([(73, 302), (78, 302)], fill=INK)
    b = math.sin(t * 2.2) * 2
    d.polygon([(88, 312), (130, 300 - b), (200, 308), (234, 314), (234, 324), (88, 324)], fill=(96, 158, 196), outline=INK)
    for i, x in enumerate((100, 114, 128)):
        d.line([(x, 306 - b), (138, 262), (138, 216)], fill=[(220, 70, 70), (240, 240, 240), (60, 60, 60)][i])
        dot(d, (x, 306 - b), 2.5, (250, 250, 250))
    staff(img, 96, 470, 2.0, (80, 110, 180), t * .3 + 1, 1, .5 + .5 * math.sin(t * 2.3))
    return camera(img, 1 + .14 * ease(t / 3), 135, 280)


def scene5(t):
    if t < 6:
        img = field_rescue(t)
        label = "CALL FOR HELP. SAFE TO TOUCH." if t < 3.6 else "NOT BREATHING? CPR + AED NOW."
    elif 8.3 <= t < 9.5:
        img = gradient((150, 190, 204), (90, 120, 140))
        d = ImageDraw.Draw(img)
        d.polygon([(20, 480), (50, 362), (110, 334), (160, 334), (220, 362), (250, 480)], fill=(238, 244, 248), outline=INK)
        d.polygon([(112, 336), (135, 382), (158, 336)], fill=(70, 150, 160))
        limb(d, [(135, 300), (135, 334)], 54, SKIN_D)
        d.arc([88, 318, 182, 420], 0, 180, fill=(40, 46, 60), width=5)
        dot(d, (182, 370), 9, (170, 180, 196))
        face(img, t + 1, 135, 250, 1.45, .75, .05, False, (40, 34, 40))
        img = camera(img, 1 + .2 * (t - 8.3) / 1.2, 135, 245)
        label = "EVERY SURVIVOR NEEDS A CHECK"
    else:
        img = hospital(t - 6)
        label = "HOSPITAL: HEART IS WATCHED CLOSELY"
    text(img, label, 34, 13)
    return img


# --------------------------------------------------------------- finale
def scene6(t):
    img = anatomy_bg(t, (14, 18, 44))
    d = ImageDraw.Draw(img)
    silhouette(d, (30, 40, 80), (110, 170, 240))
    which = int(t / .75) if t < 3 else 4
    if which in (2, 4):
        muscles(d, t, .6)
    if which == 4:
        skeleton(d)
        vessels(d, t)
    if which in (1, 4):
        img = glow(img, lambda g: ([g.line(n, fill=NERVE) for n in NERVES], [sparks(g, n, t + i * .2, 2, .8, ZAP_W) for i, n in enumerate(NERVES[:5])], dot(g, (135, 63), 9, NERVE)), 5)
        d = ImageDraw.Draw(img)
    beat = max(0, math.sin(t * TAU / lerp(.55, 1.0, clamp(t / 7)))) ** 6
    heart_icon(d, 143, 162, 17, beat)
    if which in (0, 4):
        img = glow(img, lambda g: g.ellipse([124 - beat * 6, 142 - beat * 6, 162 + beat * 6, 182 + beat * 6], outline=(255, 70, 70), width=2), 10, 1.6)
    if which >= 3:
        img = body_current(img, t * (.6 if which == 4 else 1))
    img = camera(img, 1.9 - .9 * ease(t / 2.6), 138, lerp(170, 240, ease(t / 2.6)))
    if t < 3:
        text(img, ["HEART", "NERVES", "MUSCLES", "SKIN"][min(3, which)], 34, 22)
    elif t < 6:
        text(img, "LIGHTNING CAN DISRUPT YOUR HEART'S ELECTRICAL SYSTEM AND DAMAGE NERVES, MUSCLES, AND OTHER TISSUES.", 340, 15)
    else:
        text(img, "IF SOMEONE IS STRUCK BY LIGHTNING, CALL EMERGENCY SERVICES IMMEDIATELY. DO NOT WAIT FOR SYMPTOMS.", 326, 15)
        text(img, "SAFE TO TOUCH. NOT BREATHING? START CPR.", 434, 11, (255, 224, 90))
    if 8.55 < t < 8.9:
        img = bolt(img, (30, -5), (100, 300), int(t * 20), .7)
        img = bolt(img, (250, -5), (180, 320), int(t * 20) + 7, .7)
    return img


SCENES = [(0, scene1), (8, scene2), (18, scene3), (29, scene4), (40, scene5), (51, scene6)]


INTRO = 2.5


def frame(t):
    if t < INTRO:
        return cover(t)
    if t < INTRO + .4:  # fade from the hook into the field
        return Image.blend(cover(t), story(t), ease((t - INTRO) / .4))
    return story(t)


def story(t):
    i = max(k for k, (s, _) in enumerate(SCENES) if s <= t)
    start, fn = SCENES[i]
    img = fn(t - start)
    u = t - start
    if i == 1 and u < .6:  # out of the white flash
        img = Image.blend(Image.new("RGB", img.size, "white"), img, ease(u / .6))
    elif i > 1 and u < .5:  # electric wipe from the previous scene
        ps, pf = SCENES[i - 1]
        prev = pf(start - ps - 1 / FPS)
        edge = int(ease(u / .5) * (H + 60)) - 30
        comp = prev.copy()
        if edge > 0:
            comp.paste(img.crop((0, 0, W, min(H, edge))), (0, 0))
        img = glow(comp, lambda g: (g.line(jag((-5, edge), (275, edge), int(t * 30), 16, 5), fill=ZAP_W, width=2)), 9, 1.8)
    return img.resize((W * SCALE, H * SCALE), Image.NEAREST)


# --------------------------------------------------------------- cover
def cover(a=0.0):
    """Hook card (also the thumbnail), animated by a = seconds. Full title from the first frame."""
    t = 6.2 + a
    flick = max(0, math.sin(a * 11)) ** 8
    img = sky(t, .15 + .6 * flick)
    img = bolt(img, (40, -5), (14, 300), 12 + int(a * 10), .7)
    img = bolt(img, (232, -5), (262, 320), 31 + int(a * 10), .7)
    d = ImageDraw.Draw(img)
    grass(d, t, .2, HORIZON, H)
    xray = body_current(body(2.0 + a), 2.0 + a)
    mask = Image.new("L", (W, H))
    silhouette(ImageDraw.Draw(mask), 255, 255)
    size = (int(W * .76), int(H * .76))
    img.paste(xray.resize(size, Image.NEAREST), ((W - size[0]) // 2, 140), mask.resize(size, Image.NEAREST))
    img = bolt(img, (150, -5), (136, 162), 7 + int(a * 12), 1.3)
    rain(ImageDraw.Draw(img), t, .1, .6)
    text(img, "WHAT HAPPENS IF LIGHTNING STRIKES YOU?", 70, 23, (255, 224, 90), 230)
    text(img, "SEE INSIDE YOUR BODY", 392, 16)
    return camera(img, 1 + .04 * a, 135, 200).resize((W * SCALE, H * SCALE), Image.NEAREST)


# --------------------------------------------------------------- sound
SR = 44100


def build_audio(path):
    n = SR * DUR
    mixbuf = np.zeros((2, n))
    rng = np.random.default_rng(3)

    def T(d):
        return np.arange(int(d * SR)) / SR

    def band(x, lo=0, hi=20000):
        X = np.fft.rfft(x)
        f = np.fft.rfftfreq(len(x), 1 / SR)
        X *= 1 / (1 + (lo / np.maximum(f, 1)) ** 4) / (1 + (f / hi) ** 4)
        y = np.fft.irfft(X, len(x))
        return y / (np.abs(y).max() + 1e-9)

    def add(x, at, g=1.0, pan=0.0):
        i = int(at * SR)
        x = x[: n - i].copy()
        fade = min(200, len(x) // 2)
        if fade:
            x[:fade] *= np.linspace(0, 1, fade)
            x[-fade:] *= np.linspace(1, 0, fade)
        mixbuf[0, i:i + len(x)] += x * g * (1 - pan) ** .5
        mixbuf[1, i:i + len(x)] += x * g * (1 + pan) ** .5

    def env(d, pts):
        return np.interp(T(d), [p[0] for p in pts], [p[1] for p in pts])

    def noise(d):
        return rng.standard_normal(int(d * SR))

    def thunder(at, d, g):
        x = band(noise(d), 20, 190) * np.exp(-T(d) * 1.1) * (.6 + .4 * np.abs(np.sin(T(d) * 9) * np.sin(T(d) * 3.7)))
        add(x, at, g)

    def crack(at, g=1.0):
        d = 1.4
        add(band(noise(d), 900, 12000) * np.exp(-T(d) * 6) * (rng.random(int(d * SR)) > .3), at, g)
        thunder(at + .03, 3.2, g)

    def zap(at, d, g):
        t = T(d)
        gate = np.repeat(rng.random(int(d * 45) + 1) > .45, SR // 45 + 1)[: len(t)]
        add(band(np.sign(np.sin(TAU * 110 * t)) + noise(d) * 1.6, 700, 7000) * gate, at, g, .2)

    def beat(at, g=.8):
        for off, f, a in ((0, 62, 1), (.17, 50, .7)):
            t = T(.2)
            add(np.sin(TAU * f * t) * np.exp(-t * 20), at + off, g * a)

    def beep(at, f=980, g=.2, d=.11):
        add(np.sin(TAU * f * T(d)), at, g, .3)

    def tone(at, d, f, g, pts):
        add(np.sin(TAU * f * T(d)) * env(d, pts), at, g)

    # weather
    for at, d, g in ((0, 8.6, .32), (40, 6.4, .24)):
        add(band(noise(d), 1500, 9000) * env(d, [(0, .6), (.3, 1), (d - .5, 1), (d, 0)]), at, g, -.15)
        add(band(noise(d), 150, 700) * (.6 + .4 * np.sin(T(d) * 2.1)), at, g * .8, .15)
    crack(.05, .75)
    zap(.1, 1.2, .25)
    thunder(1.75, 3, .5)
    thunder(3.45, 2.5, .4)
    crack(5.6, 1.0)
    zap(5.65, 1.1, .5)
    tone(6.1, 3.2, 3400, .1, [(0, 0), (.5, 1), (3.2, 0)])
    for s in np.arange(.2, 5.5, .60):  # footsteps
        add(band(noise(.12), 200, 2500) * np.exp(-T(.12) * 35), s, .28)
    # bass drone under the medical scenes
    for at, d, f in ((8, 10, 46), (18, 11, 41), (29, 11, 49), (51, 9, 43)):
        t = T(d)
        add((np.sin(TAU * f * t) + .5 * np.sin(TAU * f * 1.503 * t)) * env(d, [(0, 0), (1, 1), (d - 1, 1), (d, 0)]), at, .14)
        add(band(noise(d), 90, 350) * env(d, [(0, 0), (1, 1), (d - 1, 1), (d, 0)]), at, .07)
    for at, d in ((8, 2), (10.6, .9), (12.2, 1.6), (14.8, .8), (16.4, 1.1), (20.8, .5), (29, .8), (30.8, .7), (32.6, 1.2), (35, .9), (37.4, .6)):
        zap(at, d, .2)
    for w in (8, 18, 29, 40, 51):  # transition whooshes
        add(band(noise(.6), 300, 3500) * np.sin(np.pi * T(.6) / .6) ** 2, w - .25, .3)
    for s in np.arange(8.2, 18, .48):
        beat(s, .65)
    for s in np.arange(18, 24.4, .8):  # normal rhythm
        beat(s, .9)
        beep(s + .25, 980, .16)
    zap(24.3, 1.0, .35)
    for i, s in enumerate(np.arange(24.6, 29, .42)):  # alarm
        beep(s, 1180 if i % 2 else 880, .2, .2)
    for s in np.arange(29.4, 40, .62):
        beat(s, .55)
    for s in np.arange(32.7, 34.9, .21):  # muscle twitches
        add(band(noise(.05), 100, 900), s, .25)
    tone(37.4, 2.6, 3300, .09, [(0, 0), (.6, 1), (2.6, 0)])
    # siren, footsteps, AED, CPR
    t = T(5.4)
    add(np.sin(np.cumsum(TAU * (850 + 300 * np.sin(TAU * .55 * t)) / SR)) * env(5.4, [(0, .05), (2.4, 1), (3.4, .5), (5.4, 0)]), 40.3, .2, .4)
    for s in np.arange(40.1, 42.6, .2):
        add(band(noise(.1), 200, 1800) * np.exp(-T(.1) * 40), s, .3)
    beep(43.5, 1500, .2, .1)
    beep(43.7, 1500, .2, .1)
    for s in np.arange(44.2, 46, .555):
        add(np.sin(TAU * 90 * T(.15)) * np.exp(-T(.15) * 25), s, .6)
    add(band(noise(5), 120, 900) * env(5, [(0, 0), (.4, 1), (4.5, 1), (5, 0)]), 46, .08)
    for s in np.arange(46.2, 51, .7):
        beep(s, 990, .18)
    for s in (46.5, 46.95, 47.4, 47.85):
        add(band(noise(.09), 300, 1500) * np.exp(-T(.09) * 40), s, .25, -.4)
    # finale
    thunder(51, 4, .4)
    s, gap = 51.3, .55
    while s < 59.2:
        beat(s, .75)
        s += gap
        gap = min(1.0, gap + .06)
    add(np.sin(TAU * 38 * T(1.5)) * np.exp(-T(1.5) * 3), 57, .9)
    crack(59.55 - 1.0, .7)
    zap(59.0, .7, .3)

    mixbuf = np.tanh(mixbuf * 1.1)
    mixbuf *= .93 / np.abs(mixbuf).max()
    mixbuf[:, -4000:] *= np.linspace(1, 0, 4000)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((mixbuf.T * 32767).astype("<i2").tobytes())


# --------------------------------------------------------------- main
def render_frame(i):
    return frame(i / FPS).tobytes()


def main():
    OUT.mkdir(exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "cover":
        cover().save(OUT / "cover.png")
        return
    if cmd == "still":
        for s in sys.argv[2:]:
            frame(float(s)).save(OUT / f"still_{float(s):05.1f}.png")
        return
    build_audio(OUT / "lightning.wav")
    from multiprocessing import Pool
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W * SCALE}x{H * SCALE}", "-r", str(FPS), "-i", "-",
                           "-i", str(OUT / "lightning.wav"), "-c:v", "libx264", "-preset", "medium", "-crf", "22", "-pix_fmt", "yuv420p",
                           "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(OUT / "lightning.mp4")], stdin=subprocess.PIPE)
    with Pool() as pool:
        for i, raw in enumerate(pool.imap(render_frame, range(FPS * DUR), chunksize=4)):
            ff.stdin.write(raw)
            if i % 150 == 0:
                print(f"frame {i}/{FPS * DUR}", flush=True)
    ff.stdin.close()
    if ff.wait():
        sys.exit("ffmpeg failed")
    print("wrote", OUT / "lightning.mp4")


if __name__ == "__main__":
    main()
