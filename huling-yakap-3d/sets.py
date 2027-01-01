"""Scenery and props, all built from simple 3D shapes."""
import math, random
from PIL import Image, ImageDraw, ImageFont
from engine import T, S, Rx, Ry, Rz, norm

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

def font(n):
    return ImageFont.truetype(FONT, n)

def mul(c, f):
    return tuple(max(0, min(255, int(v * f))) for v in c)

# ---------------- textures ----------------
def _bamboo():
    r = random.Random(1)
    im = Image.new("RGB", (256, 256))
    d = ImageDraw.Draw(im)
    for i in range(8):
        x = i * 32
        base = mul((198, 150, 94), r.uniform(0.86, 1.1))
        for k in range(32):
            d.line([(x + k, 0), (x + k, 256)], fill=mul(base, 0.68 + 0.42 * math.sin(math.pi * (k + 0.5) / 32)))
        for y in (r.randrange(256), r.randrange(256)):
            d.line([(x + 1, y), (x + 30, y)], fill=mul(base, 0.55), width=4)
    return im

def _planks():
    r = random.Random(2)
    im = Image.new("RGB", (256, 256))
    d = ImageDraw.Draw(im)
    for j in range(4):
        base = mul((146, 102, 66), r.uniform(0.85, 1.12))
        d.rectangle([0, j * 64, 256, j * 64 + 63], fill=base)
        for _ in range(60):
            x, y = r.randrange(256), j * 64 + r.randrange(6, 58)
            d.line([(x, y), (x + r.randrange(14, 60), y)], fill=mul(base, r.uniform(0.86, 1.14)), width=2)
        d.line([(0, j * 64), (256, j * 64)], fill=mul(base, 0.5), width=4)
        x = r.randrange(256); d.line([(x, j * 64), (x, j * 64 + 64)], fill=mul(base, 0.5), width=4)
    return im

def _thatch():
    r = random.Random(3)
    im = Image.new("RGB", (256, 256), (166, 126, 66))
    d = ImageDraw.Draw(im)
    for _ in range(2600):
        x, y = r.randrange(-10, 266), r.randrange(-20, 256)
        d.line([(x, y), (x + r.randrange(-5, 6), y + r.randrange(14, 34))], fill=mul((176, 134, 70), r.uniform(0.62, 1.35)), width=2)
    for y in range(0, 256, 64):
        d.line([(0, y), (256, y)], fill=(104, 76, 40), width=5)
    return im

def _grass():
    r = random.Random(4)
    im = Image.new("RGB", (256, 256), (108, 170, 70))
    d = ImageDraw.Draw(im)
    for _ in range(2400):
        x, y = r.randrange(256), r.randrange(256)
        d.line([(x, y), (x + r.randrange(-3, 4), y - r.randrange(3, 10))], fill=mul((108, 170, 70), r.uniform(0.75, 1.28)), width=2)
    return im

def _noise(base, spread, seed, dots=5000):
    def make():
        r = random.Random(seed)
        im = Image.new("RGB", (256, 256), base)
        d = ImageDraw.Draw(im)
        for _ in range(dots):
            x, y, k = r.randrange(256), r.randrange(256), r.randrange(1, 4)
            d.ellipse([x, y, x + k, y + k], fill=mul(base, r.uniform(1 - spread, 1 + spread)))
        return im
    return make

def _tiles():
    im = Image.new("RGB", (256, 256), (168, 190, 196))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 127, 127], fill=(184, 204, 208)); d.rectangle([128, 128, 255, 255], fill=(184, 204, 208))
    for v in (0, 128, 255):
        d.line([(v, 0), (v, 256)], fill=(132, 156, 164), width=3); d.line([(0, v), (256, v)], fill=(132, 156, 164), width=3)
    return im

def tx(eng, name):
    make = dict(bamboo=_bamboo, planks=_planks, thatch=_thatch, grass=_grass, tiles=_tiles,
                asphalt=_noise((66, 70, 82), 0.28, 5), concrete=_noise((158, 154, 158), 0.1, 6),
                dirt=_noise((190, 148, 100), 0.18, 7), plaster=_noise((186, 212, 208), 0.04, 8))[name]
    return eng.texture(name, make, repeat=True)

def label(eng, text, bg, fg, w=1024, h=256, size=150):
    def make():
        im = Image.new("RGB", (w, h), bg)
        d = ImageDraw.Draw(im)
        d.rectangle([8, 8, w - 8, h - 8], outline=mul(bg, 0.6), width=14)
        d.text((w / 2, h / 2), text, font=font(size), fill=fg, anchor="mm")
        return im
    return eng.texture(("label", text), make)

def drawing_paper(eng):
    """the child's crayon drawing of the big house"""
    def make():
        w, h = 800, 1040
        im = Image.new("RGB", (w, h), (252, 246, 228))
        d = ImageDraw.Draw(im)
        s = 4
        def P(*p):
            return [(p[i] * s, p[i + 1] * s) for i in range(0, len(p), 2)]
        lw = 16
        d.ellipse(P(150, 14, 186, 50), fill=(255, 206, 60), outline=(230, 150, 30), width=lw)
        for a in range(0, 360, 45):
            c, n = math.cos(math.radians(a)), math.sin(math.radians(a))
            d.line(P(168 + c * 22, 32 + n * 22, 168 + c * 30, 32 + n * 30), fill=(230, 150, 30), width=lw)
        d.rectangle(P(36, 92, 164, 196), outline=(60, 100, 200), width=lw)
        d.line(P(22, 94, 100, 30, 178, 94, 22, 94), fill=(204, 56, 60), width=lw + 4, joint="curve")
        for x in (50, 124):
            d.rectangle(P(x, 108, x + 28, 134), outline=(60, 150, 80), width=lw)
            d.line(P(x + 14, 108, x + 14, 134), fill=(60, 150, 80), width=lw)
        d.rectangle(P(76, 140, 124, 196), outline=(150, 90, 40), width=lw)
        for x, hh, c in ((48, 44, (40, 120, 134)), (150, 38, (214, 140, 30)), (100, 28, (224, 60, 100))):
            y = 228
            d.ellipse(P(x - 8, y - hh - 16, x + 8, y - hh), outline=c, width=lw)
            d.line(P(x, y - hh, x, y - 12), fill=c, width=lw)
            d.line(P(x - 12, y - hh + 10, x + 12, y - hh + 10), fill=c, width=lw)
            d.line(P(x - 9, y, x, y - 12, x + 9, y), fill=c, width=lw)
        d.text((400, 980), "BAHAY NI TATAY", font=font(68), fill=(180, 50, 56), anchor="mm")
        return im
    return eng.texture("paper", make)

# ---------------- outdoor ----------------
def ground(eng, name="grass", color=(255, 255, 255), size=160, scale=0.14, y=0.0, gloss=0.0):
    eng.box(T(0, y - 0.5, -20), (size, 1, size), color, r=0, tex=tx(eng, name), uvmode=2, uvscale=scale, cast=False, gloss=gloss)

def palm(eng, x, z, h=11, lean=1.0, sway=0.0, dark=False):
    trunk = (74, 56, 50) if dark else (146, 108, 70)
    leafc = (26, 52, 54) if dark else (62, 152, 70)
    pts = []
    for i in range(9):
        u = i / 8
        pts.append((x + lean * u * u * 1.7 + sway * u * u, h * u, z))
    for i in range(8):
        eng.rod(pts[i], pts[i + 1], 0.36 - i * 0.018, trunk if i % 2 else mul(trunk, 0.86), sides=10)
    top = pts[-1]
    for k in range(9):
        a = k * 2 * math.pi / 9 + 0.35
        eng.frond(T(*top) @ Ry(a) @ Rz(0.12 + sway * 0.12 * math.cos(a)) @ S(h * 0.4, h * 0.36, h * 0.4), leafc if k % 2 else mul(leafc, 1.16))
    for k in range(3):
        a = k * 2.1
        eng.ball((top[0] + math.cos(a) * 0.35, top[1] - 0.25, top[2] + math.sin(a) * 0.35), 0.3, mul((170, 128, 52), 0.45 if dark else 1))

def hut(eng, x, z, yaw=0.0, k=1.0, warm=False, door_open=False):
    B = T(x, 0, z) @ Ry(yaw) @ S(k)
    wood, dark = (116, 80, 50), (82, 56, 36)
    for sx in (-2.6, 0, 2.6):
        for sz in (-1.8, 1.8):
            eng.box(B @ T(sx, 0.65, sz), (0.32, 1.3, 0.32), wood, r=0.05)
    eng.box(B @ T(0, 1.4, 0), (6.4, 0.3, 4.6), dark)
    eng.box(B @ T(0, 3.25, 0), (5.8, 3.5, 4.0), (255, 255, 255), r=0.05, tex=tx(eng, "bamboo"), uvmode=2, uvscale=0.42)
    eng.cyl(B @ T(0, 6.55, 0) @ S(1, 1, 0.74) @ Ry(math.pi / 4) @ S(1, 3.2, 1), 0.5, 5.6, (255, 255, 255), sides=4,
            tex=tx(eng, "thatch"), uvmode=2, uvscale=0.34)
    eng.box(B @ T(0, 8.15, 0), (1.1, 0.34, 0.7), dark)
    glass = (255, 204, 108) if warm else (74, 54, 46)
    for wx in (-1.7, 1.75):
        eng.box(B @ T(wx, 3.5, 2.0), (1.5, 1.3, 0.12), dark)
        eng.box(B @ T(wx, 3.5, 2.06), (1.2, 1.0, 0.08), glass, emis=1.5 if warm else 0)
        eng.box(B @ T(wx, 3.5, 2.12), (0.1, 1.05, 0.06), dark); eng.box(B @ T(wx, 3.5, 2.12), (1.25, 0.1, 0.06), dark)
    eng.box(B @ T(0, 2.85, 2.0), (1.5, 2.65, 0.1), (255, 190, 104) if door_open else (130, 88, 54), emis=1.3 if door_open else 0)
    for i in range(4):
        eng.box(B @ T(0, 1.25 - i * 0.32, 2.45 + i * 0.5), (1.9, 0.18, 0.55), wood)

def fence(eng, x0, x1, z):
    n = int((x1 - x0) / 1.3)
    for i in range(n + 1):
        eng.box(T(x0 + i * 1.3, 0.8, z), (0.22, 1.6, 0.22), (150, 106, 68))
    for y in (0.7, 1.25):
        eng.box(T((x0 + x1) / 2, y, z), (x1 - x0, 0.14, 0.1), (168, 120, 76))

def bush(eng, x, z, r=0.9, color=(70, 142, 66)):
    for dx, dy, k in ((-0.7, 0, 0.75), (0, 0.35, 1), (0.75, 0, 0.7)):
        eng.ball((x + dx * r, r * 0.5 + dy * r, z), r * k, mul(color, 1 + dx * 0.12))

def tufts(eng, seed, n, x0, x1, z0, z1, color=(96, 164, 60), h=0.5):
    r = random.Random(seed)
    for _ in range(n):
        x, z = r.uniform(x0, x1), r.uniform(z0, z1)
        for k in (-1, 0, 1):
            eng.box(T(x + k * 0.1, h * 0.4, z) @ Rz(-k * 0.35), (0.07, h * r.uniform(0.7, 1.2), 0.07), mul(color, r.uniform(0.85, 1.25)), r=0, cast=False)

def flowers(eng, seed, n, x0, x1, z0, z1):
    r = random.Random(seed)
    for _ in range(n):
        x, z = r.uniform(x0, x1), r.uniform(z0, z1)
        eng.box(T(x, 0.2, z), (0.05, 0.4, 0.05), (70, 130, 50), r=0, cast=False)
        eng.ball((x, 0.44, z), 0.13, r.choice([(255, 224, 80), (255, 130, 160), (250, 250, 240)]), cast=False)

def mountains(eng, color=(104, 142, 160)):
    for x, z, h, w, f in ((-38, -95, 30, 30, 1.0), (6, -110, 40, 36, 0.92), (44, -90, 26, 28, 1.08), (-6, -80, 15, 26, 0.8)):
        eng.cyl(T(x, h / 2 - 1, z) @ S(1, h, 1), 0.6, w, mul(color, f), sides=7, cast=False)

def clouds(eng, t, color=(255, 255, 255), y=30, z=-75, emis=0.55):
    for i, (x, dy) in enumerate(((-26, 0), (4, 7), (28, -4), (-4, 15))):
        cx = ((x + t * (0.5 + i * 0.15) + 45) % 90) - 45
        for dx, ddy, w, h in ((0, 0, 7, 2.2), (2.4, 1.1, 4.5, 2.0), (-2.8, -0.4, 4, 1.5)):
            eng.box(T(cx + dx, y + dy + ddy, z), (w, h, 2.5), color, r=0.9, emis=emis, cast=False)

def chicken(eng, x, z, t, facing=1.0, k=1.0):
    peck = 0.35 if (t * 1.6 + x) % 2 < 0.45 else 0.0
    B = T(x, 0, z) @ Ry(facing) @ S(k)
    body = (246, 236, 216)
    eng.box(B @ T(0, 0.62, 0), (0.62, 0.58, 0.9), body, r=0.25)
    eng.box(B @ T(0, 0.9, -0.5) @ Rx(-0.7), (0.34, 0.6, 0.22), (206, 112, 58), r=0.08)
    H = B @ T(0, 1.08 - peck, 0.48 + peck * 0.4)
    eng.box(H, (0.38, 0.4, 0.38), body, r=0.16)
    eng.box(H @ T(0, 0.28, 0), (0.08, 0.2, 0.24), (220, 50, 50), r=0.03)
    eng.box(H @ T(0, -0.02, 0.26), (0.14, 0.1, 0.2), (240, 172, 44), r=0.03)
    for sx in (-0.18, 0.18):
        eng.ball((H @ [sx, 0.06, 0.17, 1])[:3], 0.045, (30, 16, 16))
        eng.box(B @ T(sx, 0.18, 0), (0.07, 0.36, 0.07), (226, 156, 40), r=0.02)

# ---------------- indoors ----------------
def home(eng, t, mode):
    """the one-room house: bamboo walls, window, shelf, family picture"""
    eng.box(T(0, -0.5, 1), (30, 1, 22), (255, 255, 255), r=0, tex=tx(eng, "planks"), uvmode=2, uvscale=0.2, cast=False)
    wall = dict(tex=tx(eng, "bamboo"), uvmode=2, uvscale=0.34, cast=False)
    zw = -3.6
    x0, x1, y0, y1 = 1.9, 5.1, 4.4, 7.4
    eng.box(T((-15 + x0) / 2, 8, zw), (x0 + 15, 16, 0.4), (255, 255, 255), r=0, **wall)
    eng.box(T((15 + x1) / 2, 8, zw), (15 - x1, 16, 0.4), (255, 255, 255), r=0, **wall)
    eng.box(T((x0 + x1) / 2, y0 / 2, zw), (x1 - x0, y0, 0.4), (255, 255, 255), r=0, **wall)
    eng.box(T((x0 + x1) / 2, (16 + y1) / 2, zw), (x1 - x0, 16 - y1, 0.4), (255, 255, 255), r=0, **wall)
    frame = (106, 70, 44)
    for px, py, sx, sy in ((x0, (y0 + y1) / 2, 0.24, y1 - y0 + 0.24), (x1, (y0 + y1) / 2, 0.24, y1 - y0 + 0.24),
                           ((x0 + x1) / 2, y0, x1 - x0, 0.3), ((x0 + x1) / 2, y1, x1 - x0, 0.24),
                           ((x0 + x1) / 2, (y0 + y1) / 2, 0.12, y1 - y0), ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, 0.12)):
        eng.box(T(px, py, zw + 0.24), (sx, sy, 0.2), frame, r=0.04)
    eng.box(T((x0 + x1) / 2, y0 - 0.2, zw + 0.45), (x1 - x0 + 0.5, 0.2, 0.6), (134, 92, 58))
    if mode == "day":
        palm(eng, 5.2, -12, 8.6, -1.0, math.sin(t) * 0.15)
    if mode == "rain":
        palm(eng, 5.2, -12, 8.6, -1.0, 0.5 + math.sin(t * 3) * 0.3, dark=True)
    eng.box(T(0, 3.3, zw + 0.24), (30, 0.22, 0.14), frame, r=0.03)
    # shelf and pots
    eng.box(T(-3.7, 4.75, zw + 0.55), (3.4, 0.2, 0.8), frame)
    eng.ball((-4.6, 5.28, zw + 0.55), (0.46, 0.44, 0.46), (186, 92, 60))
    eng.cyl(T(-3.5, 5.25, zw + 0.55) @ S(1, 0.8, 1), 0.28, 0.28, (170, 182, 192), gloss=0.8)
    eng.cyl(T(-2.6, 5.08, zw + 0.55) @ S(1, 0.46, 1), 0.46, 0.3, (236, 230, 216))
    # family picture
    eng.box(T(-1.2, 6.9, zw + 0.25), (1.9, 1.6, 0.16), frame)
    eng.box(T(-1.2, 6.9, zw + 0.34), (1.6, 1.3, 0.06), (238, 226, 198))
    for dx, h, c in ((-0.45, 0.6, (46, 132, 146)), (0.05, 0.52, (236, 172, 52)), (0.5, 0.34, (232, 76, 118))):
        eng.box(T(-1.2 + dx, 6.35 + h / 2, zw + 0.39), (0.34, h, 0.03), c, r=0.02)
        eng.box(T(-1.2 + dx, 6.38 + h + 0.14, zw + 0.39), (0.24, 0.24, 0.03), (204, 142, 100), r=0.05)

def stool(eng, x, z, h):
    eng.box(T(x, h - 0.12, z), (1.7, 0.24, 1.2), (134, 90, 56))
    for sx in (-0.65, 0.65):
        for sz in (-0.4, 0.4):
            eng.box(T(x + sx, (h - 0.2) / 2, z + sz), (0.2, h - 0.2, 0.2), (106, 70, 44))

def dining(eng):
    top = 2.3
    eng.box(T(0, top - 0.14, 1.55), (8.6, 0.28, 1.8), (182, 124, 76))
    eng.box(T(0, top - 0.42, 2.3), (8.3, 0.3, 0.14), (140, 94, 58))
    for sx in (-3.9, 3.9):
        for sz in (0.9, 2.2):
            eng.box(T(sx, (top - 0.3) / 2, sz), (0.3, top - 0.3, 0.3), (118, 78, 48))
    plate = (238, 236, 230)
    eng.cyl(T(0.35, top + 0.06, 1.75) @ S(1, 0.12, 1), 0.9, 0.7, plate, sides=24, gloss=0.6)
    for dx in (-0.34, 0.34):
        eng.ball((0.35 + dx, top + 0.15, 1.75), (0.3, 0.08, 0.27), (255, 253, 244), gloss=0.5)
        eng.ball((0.35 + dx, top + 0.2, 1.78), (0.13, 0.09, 0.13), (255, 184, 30), gloss=0.8)
    eng.cyl(T(-1.75, top + 0.22, 1.7) @ S(1, 0.44, 1), 0.66, 0.4, (166, 92, 62), sides=20)
    eng.ball((-1.75, top + 0.42, 1.7), (0.6, 0.3, 0.6), (252, 250, 242))
    for x in (-3.4, 3.55):
        eng.cyl(T(x, top + 0.3, 1.5) @ S(1, 0.6, 1), 0.24, 0.2, (188, 212, 228), gloss=1.0)

def banig(eng, x, z, w=5.6, d=2.6):
    eng.box(T(x, 0.06, z), (w, 0.12, d), (188, 160, 96), r=0.03)
    for i in range(int(w / 0.45)):
        eng.box(T(x - w / 2 + 0.25 + i * 0.45, 0.13, z), (0.18, 0.02, d), (150, 124, 74), r=0, cast=False)
    eng.box(T(x, 0.14, z + d / 2 - 0.15), (w, 0.02, 0.2), (150, 60, 60), r=0, cast=False)

def candle(eng, x, y, z, t):
    eng.box(T(x, y / 2, z), (1.1, y, 1.0), (120, 82, 52), r=0.1)
    eng.cyl(T(x, y + 0.08, z) @ S(1, 0.16, 1), 0.34, 0.3, (170, 140, 110))
    eng.cyl(T(x, y + 0.5, z) @ S(1, 0.72, 1), 0.14, 0.15, (244, 234, 208), emis=0.25)
    f = math.sin(t * 13) * 0.04
    eng.ball((x + f, y + 1.06, z), (0.11, 0.24 + math.sin(t * 21) * 0.02, 0.11), (255, 176, 52), emis=3.0, cast=False, unlit=True)
    eng.ball((x + f * 0.5, y + 0.99, z), (0.06, 0.13, 0.06), (255, 246, 190), unlit=True, cast=False)
    flick = 1 + math.sin(t * 9) * 0.04 + math.sin(t * 23) * 0.03
    return ((x, y + 1.3, z + 0.3), (1.35 * flick, 0.74 * flick, 0.28 * flick), 13)

# ---------------- factory ----------------
def factory(eng):
    ground(eng, "asphalt", (200, 204, 220), scale=0.12, gloss=0.5)
    z = -11
    eng.box(T(0, 5.2, z - 1), (17, 10.4, 2), (220, 214, 220), r=0.05, tex=tx(eng, "concrete"), uvmode=2, uvscale=0.2)
    for i in range(-2, 3):
        eng.cyl(T(i * 3.4, 11.4, z - 1) @ S(1, 1, 0.8) @ Ry(math.pi / 4) @ S(1, 2.0, 1), 0.06, 2.4, (112, 108, 118), sides=4)
    eng.cyl(T(5.8, 13.4, z - 2) @ S(1, 6, 1), 0.7, 0.85, (128, 100, 98))
    eng.cyl(T(5.8, 16.4, z - 2) @ S(1, 0.4, 1), 0.86, 0.86, (80, 66, 70))
    for x in (-6.6, -4.4, -2.2, 0, 2.2, 4.4, 6.6):
        eng.box(T(x, 8.7, z + 0.02), (1.4, 1.3, 0.1), (42, 50, 70), gloss=1.0)
        eng.box(T(x, 8.7, z + 0.1), (0.1, 1.35, 0.06), (120, 124, 138))
    eng.box(T(0, 2.75, z), (6.4, 5.5, 0.12), (48, 46, 56))
    for i in range(15):
        eng.box(T(-2.9 + i * 0.415, 2.75, z + 0.2), (0.1, 5.4, 0.1), (164, 164, 174), r=0.03, gloss=0.8)
    for y in (1.4, 4.4):
        eng.box(T(0, y, z + 0.24), (6.2, 0.16, 0.08), (164, 164, 174))
    eng.box(T(0, 2.7, z + 0.34), (0.55, 0.65, 0.2), (214, 176, 60), gloss=0.9)
    eng.quad(T(0, 7.35, z + 0.12) @ S(5.2, 1.3, 1), label(eng, "PABRIKA", (78, 74, 84), (224, 218, 206)))
    eng.quad(T(0, 6.0, z + 0.4) @ Rz(0.05) @ S(4.6, 1.15, 1), label(eng, "SARADO NA", (204, 46, 52), (255, 244, 230)), emis=0.25)
    for x, zz, r in ((-3.5, 2, 1.8), (3.2, -2, 2.4), (1.5, 6, 1.0), (-4.5, -5, 1.6)):
        eng.cyl(T(x, 0.02, zz) @ S(r, 0.03, r * 0.6), 1, 1, (52, 62, 92), sides=28, gloss=2.0, cast=False)

# ---------------- road ----------------
def road(eng, t, scroll, lamp_on=True):
    """returns the lamp lights"""
    ground(eng, "grass", (50, 76, 70))
    eng.box(T(0, 0.03, 0.5), (120, 0.08, 9), (190, 196, 220), r=0, tex=tx(eng, "asphalt"), uvmode=2, uvscale=0.18, gloss=0.9, cast=False)
    def wrap(x0, span):
        return ((x0 - scroll) % span) - span / 2
    for i in range(10):
        eng.box(T(wrap(i * 4.4, 44), 0.09, 0.6), (2.1, 0.03, 0.22), (206, 188, 118), r=0, cast=False)
    for i in range(7):
        x = wrap(i * 11.0, 77)
        eng.box(T(x, 2.2, -15), (5.4, 4.4, 2), (58, 64, 100), r=0.05)
        eng.cyl(T(x, 5.5, -15) @ Ry(math.pi / 4) @ S(1, 2.2, 1), 0.1, 4.6, (46, 48, 78), sides=4)
        if i % 2 == 0:
            eng.box(T(x + 0.9, 2.4, -13.95), (1.2, 1.1, 0.1), (255, 192, 92), emis=1.6)
    for i in range(6):
        x = wrap(i * 13.0 + 5, 78)
        palm(eng, x, -8 - (i % 3) * 1.6, 10 + i % 3, -1.0, -1.1 + math.sin(t * 3.2 + i) * 0.55, dark=True)
    for i, (dx, z) in enumerate(((3, 2.6), (13, -1.6), (24, 3.8), (33, 0.8), (42, -2.4))):
        eng.cyl(T(wrap(dx, 48), 0.09, z) @ S(1.5, 0.03, 0.75), 1, 1, (56, 74, 116), sides=28, gloss=2.5, cast=False)
    lights = []
    if lamp_on:
        x = wrap(34, 30)
        eng.box(T(x, 4.4, -4.4), (0.3, 8.8, 0.3), (64, 66, 82))
        eng.box(T(x, 8.8, -3.6), (0.18, 0.18, 1.8), (64, 66, 82))
        eng.ball((x, 8.6, -2.8), (0.42, 0.3, 0.42), (255, 232, 160), emis=3.0, unlit=True)
        eng.cyl(T(x, 4.4, -2.8) @ S(1, 8.2, 1), 0.3, 3.2, (255, 220, 140), sides=20, alpha=0.07, unlit=True, cast=False)
        lights.append(((x, 7.8, -1.8), (1.5, 1.15, 0.6), 14))
    return lights

def truck(eng, x, z, glare=1.0):
    """front of the truck points toward -x"""
    B = T(x, 0, z)
    eng.box(B @ T(1.6, 3.0, 0), (3.2, 3.6, 4.2), (86, 40, 48), r=0.35, gloss=0.8)
    eng.box(B @ T(-0.02, 3.9, 0), (0.1, 1.5, 3.6), (30, 40, 66), r=0.05, gloss=2.0)
    eng.box(B @ T(6.6, 3.5, 0), (6.4, 4.6, 4.4), (58, 62, 84), r=0.15)
    eng.box(B @ T(-0.1, 1.5, 0), (0.5, 0.7, 4.4), (150, 152, 164), r=0.15, gloss=1.5)
    for wx in (1.6, 5.2, 8.2):
        for wz in (-2.1, 2.1):
            eng.cyl(B @ T(wx, 1.0, wz) @ Rx(math.pi / 2) @ S(1, 0.6, 1), 1.0, 1.0, (24, 24, 30), sides=18)
    lights = []
    for wz in (-1.5, 1.5):
        eng.ball((x - 0.35, 2.15, z + wz), (0.16, 0.42, 0.42), (255, 250, 220), emis=4.0, unlit=True)
        eng.ball((x - 0.5, 2.15, z + wz), 0.9 * glare, (255, 240, 190), alpha=0.16, unlit=True, cast=False)
        eng.ball((x - 0.5, 2.15, z + wz), 1.9 * glare, (255, 230, 170), alpha=0.07, unlit=True, cast=False)
    lights.append(((x - 2.5, 2.6, z + 1.2), (2.4, 2.1, 1.5), 20))
    return lights

def grocery_bag(eng, M):
    eng.box(M @ T(0, 0, 0), (1.05, 1.0, 0.8), (234, 238, 244), r=0.34, gloss=0.8)
    eng.box(M @ T(0, 0.6, 0), (0.28, 0.42, 0.28), (234, 238, 244), r=0.1)
    for dx, dy in ((-0.25, -0.18), (0.28, -0.22)):
        eng.ball((M @ [dx, dy, 0.38, 1])[:3], (0.3, 0.22, 0.2), (214, 146, 68))
    eng.box(M @ T(0.05, 0.2, 0.42), (0.44, 0.34, 0.06), (204, 44, 58), r=0.02)
    eng.box(M @ T(0.05, 0.2, 0.46), (0.07, 0.22, 0.02), (255, 255, 255), r=0, cast=False)
    eng.box(M @ T(0.05, 0.2, 0.46), (0.22, 0.07, 0.02), (255, 255, 255), r=0, cast=False)

def _ring():
    out = []
    n = 40
    for i in range(n):
        a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        p = [(math.cos(a0) * 0.93, 0, math.sin(a0) * 0.93), (math.cos(a0), 0, math.sin(a0)),
             (math.cos(a1), 0, math.sin(a1)), (math.cos(a1) * 0.93, 0, math.sin(a1) * 0.93)]
        out += [(*p[k], 0, 1, 0, 0, 0) for k in (0, 1, 2, 0, 2, 3)]
    return out

def ripple(eng, x, z, r, alpha, y=0.22):
    eng.add(eng.mesh("ring", _ring), T(x, y, z) @ S(r, 1, r), (190, 214, 250), alpha=alpha, unlit=True, cast=False)

def puddle_props(eng, t):
    ground(eng, "asphalt", (170, 176, 204), scale=0.2, gloss=1.2)
    eng.cyl(T(0, 0.03, 0) @ S(4.6, 0.06, 3.8), 1, 1, (44, 58, 96), sides=40, gloss=3.0, cast=False)
    grocery_bag(eng, T(-1.3, 0.55, -0.5) @ Rz(1.25) @ Ry(0.3) @ S(1.35))
    for i, (x, z) in enumerate(((0.3, 0.5), (1.2, -0.4), (-0.2, 1.6), (2.2, 0.9), (-2.2, 1.3))):
        bob = math.sin(t * 1.6 + i) * 0.04
        eng.ball((x, 0.34 + bob, z), (0.62, 0.34, 0.46), (210, 142, 66), gloss=0.6)
        eng.ball((x - 0.1, 0.55 + bob, z), (0.34, 0.16, 0.24), (240, 190, 112))
    B = T(2.0, 0.34, -1.5) @ Ry(0.5) @ Rz(math.pi / 2)
    eng.cyl(B @ S(1, 1.5, 1), 0.34, 0.34, (244, 246, 250), gloss=1.5)
    eng.cyl(B @ T(0, 0.9, 0) @ S(1, 0.32, 1), 0.24, 0.24, (60, 118, 196), gloss=1.5)
    eng.box(T(1.9, 0.7, -1.5) @ Ry(0.5), (0.7, 0.08, 0.5), (206, 46, 60), r=0.02)
    eng.box(T(1.9, 0.76, -1.5) @ Ry(0.5), (0.1, 0.03, 0.36), (255, 255, 255), r=0)
    eng.box(T(1.9, 0.76, -1.5) @ Ry(0.5), (0.36, 0.03, 0.1), (255, 255, 255), r=0)
    for k in range(3):
        eng.ball((2.6 + k * 0.45, 0.16, -0.4 + (k % 2) * 0.4), (0.2, 0.1, 0.12), (250, 246, 230))
    S_ = T(-2.0, 0.22, 2.4) @ Ry(0.7)
    eng.box(S_, (1.0, 0.24, 2.0), (54, 92, 176), r=0.4, gloss=0.8)
    for sx in (-0.22, 0.22):
        eng.box(S_ @ T(sx, 0.16, 0.2) @ Ry(sx * 2.2), (0.13, 0.08, 1.0), (24, 38, 86), r=0.03)
    for i in range(16):
        ph = (t * 0.85 + i * 0.173) % 1
        r = random.Random(i * 31 + int(t * 0.85 + i * 0.173))
        ripple(eng, r.uniform(-3.8, 3.8), r.uniform(-2.8, 3.0), 0.1 + ph * 1.1, 0.75 * (1 - ph))

# ---------------- hospital ----------------
def hospital(eng, t):
    eng.box(T(0, -0.5, 1), (32, 1, 24), (255, 255, 255), r=0, tex=tx(eng, "tiles"), uvmode=2, uvscale=0.25, cast=False, gloss=0.3)
    eng.box(T(0, 8, -4.6), (32, 18, 0.4), (255, 255, 255), r=0, tex=tx(eng, "plaster"), uvmode=2, uvscale=0.15, cast=False)
    eng.box(T(0, 2.9, -4.3), (32, 0.4, 0.2), (122, 162, 168))
    eng.box(T(-0.2, 7.9, -4.35), (3.6, 3.4, 0.1), (226, 236, 238))
    eng.box(T(-0.2, 7.9, -4.25), (3.2, 3.0, 0.06), (28, 40, 74), emis=0.5, gloss=1.5)
    eng.box(T(-0.2, 7.9, -4.18), (0.14, 3.0, 0.06), (226, 236, 238))
    for i in range(22):
        x = -1.7 + (i * 0.77) % 3.0
        y = 9.35 - (t * 2.6 + i * 0.41) % 2.9
        eng.box(T(x, y, -4.19), (0.03, 0.22, 0.02), (170, 196, 236), r=0, unlit=True, cast=False)
    for i in range(7):
        eng.box(T(-6.2 + i * 0.5, 5.2, -3.6 + (i % 2) * 0.25), (0.52, 10.4, 0.2), (118, 178, 176), r=0.08)
    eng.cyl(T(3.0, 9.6, -4.3) @ Rx(math.pi / 2) @ S(1, 0.2, 1), 0.72, 0.72, (246, 248, 246), sides=28)
    eng.box(T(3.0, 9.85, -4.15), (0.08, 0.5, 0.04), (30, 30, 40)); eng.box(T(3.17, 9.6, -4.15), (0.36, 0.08, 0.04), (30, 30, 40))
    # bed
    metal = (170, 180, 192)
    for sx in (-1.9, 1.9):
        for sz in (-2.9, 3.5):
            eng.box(T(sx, 0.7, sz), (0.24, 1.4, 0.24), metal, gloss=0.8)
    eng.box(T(0, 1.35, 0.3), (4.1, 0.4, 6.8), metal, gloss=0.8)
    eng.box(T(0, 1.75, 0.3), (3.9, 0.5, 6.6), (244, 246, 250), r=0.2)
    eng.box(T(0, 3.1, -3.2), (4.1, 3.2, 0.24), (214, 222, 232), r=0.1)
    for i in range(6):
        eng.box(T(-1.6 + i * 0.64, 3.1, -3.06), (0.14, 2.6, 0.08), (160, 172, 188))
    eng.box(T(0, 1.9, 3.65), (4.1, 1.2, 0.24), (214, 222, 232), r=0.1)
    eng.box(T(0, 3.5, -2.35) @ Rx(-0.6), (2.9, 2.3, 0.8), (252, 252, 255), r=0.4)
    # IV stand
    eng.rod((-2.9, 0, -2.4), (-2.9, 7.2, -2.4), 0.08, metal, gloss=1.0)
    eng.rod((-3.4, 7.2, -2.4), (-2.4, 7.2, -2.4), 0.07, metal, gloss=1.0)
    eng.box(T(-2.5, 6.45, -2.4), (0.65, 1.1, 0.35), (206, 236, 248), r=0.16, alpha=0.75, gloss=2.0)
    eng.rod((-2.5, 5.9, -2.4), (-1.6, 3.4, -0.6), 0.025, (224, 240, 248))

def blanket(eng, t, breathing=True):
    b = math.sin(t * 1.8) * 0.04 if breathing else 0.0
    eng.box(T(0, 2.3 + b / 2, 1.35), (3.7, 0.9 + b, 4.3), (112, 160, 208), r=0.4)
    eng.box(T(0, 2.5 + b, -0.7), (3.74, 0.6, 0.5), (244, 248, 252), r=0.22)
    for x in (-1.0, 0.1, 1.15):
        eng.box(T(x, 2.76 + b, 1.45), (0.08, 0.02, 3.6), (86, 130, 182), r=0, cast=False)

def monitor_image(t, alive, flat_for):
    w, h = 512, 384
    im = Image.new("RGB", (w, h), (6, 24, 22))
    d = ImageDraw.Draw(im)
    for x in range(0, w, 64):
        d.line([(x, 0), (x, h)], fill=(14, 46, 40), width=2)
    for y in range(0, h, 64):
        d.line([(0, y), (w, y)], fill=(14, 46, 40), width=2)
    col = (80, 246, 146) if alive else (255, 74, 74)
    mid = h * 0.62
    pts = []
    for i in range(0, w, 3):
        ph = ((t - (w - i) / 340) / 1.05) % 1
        v = 0
        if alive:
            if .10 < ph < .14: v = -18
            elif .18 < ph < .21: v = 30
            elif .21 <= ph < .25: v = -170
            elif .25 <= ph < .28: v = 62
            elif .40 < ph < .50: v = -26
        elif (w - i) / 340 > flat_for and .21 <= ph < .25:
            v = -70
        pts.append((i, mid + v))
    d.line(pts, fill=col, width=7, joint="curve")
    d.text((28, 22), "HR " + ("42" if alive else "--"), font=font(68), fill=col)
    return im

def monitor(eng, x, y, z, t, alive, flat_for=0.0):
    eng.rod((x, 0, z - 0.1), (x, y - 0.9, z - 0.1), 0.12, (150, 160, 170), gloss=1.0)
    eng.box(T(x, y, z - 0.15), (2.6, 2.1, 0.4), (206, 212, 220), r=0.15)
    tex = eng.texture("monitor", lambda: monitor_image(0, True, 0), mip=False)
    tex.write(monitor_image(t, alive, flat_for).transpose(Image.FLIP_TOP_BOTTOM).convert("RGBA").tobytes())
    eng.quad(T(x, y, z + 0.06) @ S(2.3, 1.76, 1), tex, unlit=True)

# ---------------- end card ----------------
HEART = ["..XXX...XXX..", ".XXXXX.XXXXX.", "XXWWXXXXXXXXX", "XXWXXXXXXXXXX", "XXXXXXXXXXXXX", ".XXXXXXXXXXX.",
         "..XXXXXXXXX..", "...XXXXXXX...", "....XXXXX....", ".....XXX.....", "......X......"]

def voxel_heart(eng, center, size, yaw, split=0.0):
    for j, row in enumerate(HEART):
        for i, ch in enumerate(row):
            if ch == ".":
                continue
            crack = 6 + (1 if j % 4 in (1, 2) else -1)
            if split > 0 and i == crack:
                continue
            side = -1 if i < crack else 1
            M = T(*center) @ Ry(yaw) @ T(side * split, -abs(split) * 0.4, 0) @ Rz(-side * split * 0.12) @ T((i - 6) * size, (5 - j) * size, 0)
            eng.box(M, (size * 0.96, size * 0.96, size * 2.2), (255, 170, 184) if ch == "W" else (238, 44, 80), r=size * 0.18,
                    emis=0.25, gloss=1.2)
