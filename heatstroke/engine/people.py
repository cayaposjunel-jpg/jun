"""The walker: full figure, face, chest and hand close-ups."""
import math
from functools import lru_cache

from PIL import Image, ImageDraw

import timeline

from .anatomy import ARM, HEAD, LEG, TORSO, _m
from .core import H, W, Shape, clamp, flat, glow, gradient, noise, rgb, spline, volume

SKIN = ["#4a2024", "#8a4438", "#bd6d4e", "#e2976c", "#ffc99a"]
FLUSH = "#e8432e"
HAIR = ["#0c080e", "#1c1018", "#2e1c22", "#48302c", "#6e4a38"]
SHIRT = ["#06252c", "#0b4450", "#10687a", "#1c94a4", "#5cc8cc"]
PANTS = ["#171226", "#2a2240", "#3f3560", "#5a4c80", "#7c6ca6"]
BOOT = ["#140c0c", "#2c1a14", "#4a2c1e", "#6c4430", "#946048"]
PACK = ["#2a1608", "#55300f", "#86521a", "#b8782a", "#e0a548"]


def _seg(origin, length, angle):
    """Point `length` away; 0 rad is straight down, positive swings right."""
    return (origin[0] + math.sin(angle) * length, origin[1] + math.cos(angle) * length)


def _limb(img, pts, widths, ramp):
    for (a, b), w in zip(zip(pts, pts[1:]), widths):
        volume(img, Shape().line([a, b], w), ramp, max(3, w * 0.55))


def drop(img, x, y, r, alpha=1.0):
    """A bead of sweat with a highlight."""
    shape = Shape().oval(x, y, r, r * 1.1).poly([(x - r * 0.75, y - r * 0.55), (x, y - r * 2.3), (x + r * 0.75, y - r * 0.55)])
    flat(img, shape, "#bfe9ff", 0.8 * alpha)
    flat(img, Shape().oval(x + r * 0.15, y + r * 0.35, r * 0.6, r * 0.5), "#6fb8e6", 0.8 * alpha)
    flat(img, Shape().oval(x - r * 0.3, y - r * 0.25, max(1, r * 0.3)), "#ffffff", alpha)


def walker(img, t, x, ground, stagger=0.0):
    """Side view, walking to the right with a heavy, tired gait."""
    phase = (t - timeline.FOOTSTEPS[0]) / 1.2
    lean = 0.17 + 0.05 * math.sin(t * 1.3) + stagger * math.sin(t * 5) * 0.14
    hip = (x, ground - 164 + 7 * abs(math.sin(2 * math.pi * phase)))
    chest = (hip[0] + math.sin(lean) * 112, hip[1] - math.cos(lean) * 112)
    head = (chest[0] + 20 + 3 * math.sin(t * 2), chest[1] - 46 + 5 * math.sin(2 * math.pi * phase * 2))
    # shadow thrown towards the viewer's left
    flat(img, Shape().poly([(x - 30, ground + 4), (x + 44, ground + 6), (x - 130, ground + 70), (x - 215, ground + 52)]),
         "#2a0c0c", 0.45)
    flat(img, Shape().oval(x, ground + 6, 74, 14), "#2a0c0c", 0.5)

    def leg(offset, ramp, boot):
        u = 2 * math.pi * (phase + offset)
        thigh = 0.40 * math.sin(u)
        bend = 0.12 + 0.72 * max(0.0, math.cos(u)) ** 2
        knee = _seg(hip, 82, thigh)
        ankle = _seg(knee, 78, thigh - bend)
        _limb(img, [hip, knee, ankle], [33, 26], ramp)
        toe = (ankle[0] + 26, ankle[1] + 6 + 5 * max(0.0, math.cos(u)))
        volume(img, Shape().line([ankle, toe], 20), boot, 9)

    def arm(offset, ramp, skin, wipe=False):
        swing = 0.34 * math.sin(2 * math.pi * (phase + offset))
        shoulder = (chest[0] - 2, chest[1] + 8)
        elbow = _seg(shoulder, 62, swing - 0.05)
        hand = _seg(elbow, 58, swing + 0.35)
        if wipe:
            k = clamp(1 - abs(t - 2.55) / 0.75) ** 0.5 if abs(t - 2.55) < 0.75 else 0.0
            raised = _seg(shoulder, 62, 1.35)
            brow = (head[0] + 34 + 5 * math.sin(t * 11), head[1] - 22)
            elbow = tuple(a + (b - a) * k for a, b in zip(elbow, raised))
            hand = tuple(a + (b - a) * k for a, b in zip(hand, brow))
        _limb(img, [shoulder, elbow], [24], ramp)
        _limb(img, [elbow, hand], [16], skin)
        volume(img, Shape().oval(hand[0], hand[1], 10, 11), skin, 7)

    dim = lambda ramp: [ramp[0]] + ramp[:4]
    arm(0.0, dim(SHIRT), dim(SKIN))
    leg(0.5, dim(PANTS), dim(BOOT))
    volume(img, Shape().line([(chest[0] - 36, chest[1] + 18), (hip[0] - 36, hip[1] - 34)], 42), PACK, 16)
    leg(0.0, PANTS, BOOT)
    torso = spline([(chest[0] - 25, chest[1] - 6), (chest[0] + 6, chest[1] - 16), (chest[0] + 30, chest[1] + 16),
                    (hip[0] + 23, hip[1] - 24), (hip[0] + 21, hip[1] + 12), (hip[0] - 21, hip[1] + 12),
                    (hip[0] - 22, hip[1] - 40), (chest[0] - 34, chest[1] + 20)], 6)
    volume(img, Shape().poly(torso), SHIRT, 24)
    flat(img, Shape().oval(chest[0] + 6, chest[1] + 40, 13, 22), SHIRT[0], 0.45)     # sweat patch
    volume(img, Shape().line([(chest[0] + 8, chest[1] - 6), (head[0] - 4, head[1] + 18)], 19), SKIN, 8, outline=False)
    volume(img, Shape().oval(head[0], head[1], 30, 33), SKIN, 22)
    volume(img, Shape().oval(head[0] - 7, head[1] - 12, 33, 27).cut_poly(
        [(head[0] - 14, head[1] + 24), (head[0] - 6, head[1] - 11), (head[0] + 34, head[1] - 16),
         (head[0] + 34, head[1] + 24)]), HAIR, 12)
    volume(img, Shape().oval(head[0] + 29, head[1] + 6, 8, 7), SKIN, 5, outline=False)     # nose
    d = ImageDraw.Draw(img)
    ex, ey = head[0] + 16, head[1] - 1
    d.line([ex - 5, ey, ex + 5, ey + 1], fill=rgb("#1a0c10"), width=2)
    d.line([ex - 7, ey - 9, ex + 6, ey - 5], fill=rgb("#2a1418"), width=2)
    gape = 3 + 3 * (0.5 + 0.5 * math.sin(t * 6.5))
    d.ellipse([head[0] + 14, head[1] + 16, head[0] + 27, head[1] + 17 + gape], fill=rgb("#3a0c10"))
    flat(img, Shape().oval(head[0] + 9, head[1] + 9, 10, 7), FLUSH, 0.4)
    arm(0.5, SHIRT, SKIN, wipe=True)
    for i in range(7):     # sweat flying off the face
        life = (t * 1.25 + i / 7) % 1.0
        drop(img, head[0] + 18 - 30 * life + noise(i) * 14, head[1] - 14 + 95 * life * life, 2.2 + noise(i + 3) * 1.6, 1 - life)


# ------------------------------------------------------------ close-ups
@lru_cache(maxsize=1)
def _hot_sky():
    img = gradient(W, H, [(0, "#7a1c24"), (0.4, "#e2641f"), (0.7, "#ffc35a"), (1, "#8c3a1c")], step=7)
    glow(img, 430, 170, 420, "#ffd070", 0.9)
    glow(img, 430, 170, 130, "#ffffff", 0.9)
    return img


@lru_cache(maxsize=1)
def _face_base():
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    volume(img, Shape().poly(spline([(170, 620), (370, 620), (392, 790), (148, 790)], 6)), SKIN, 60)
    volume(img, Shape().poly(spline([(30, 850), (150, 752), (270, 800), (390, 752), (512, 850), (560, 1000),
                                     (-20, 1000)], 6)), SHIRT, 70)
    for side in (-1, 1):
        volume(img, Shape().oval(270 + side * 184, 470, 34, 58), SKIN, 26)
        flat(img, Shape().oval(270 + side * 188, 472, 14, 30), SKIN[1], 0.8)
    face = spline([(270, 168), (392, 205), (452, 330), (448, 470), (416, 600), (346, 686), (270, 708),
                   (194, 686), (124, 600), (92, 470), (88, 330), (148, 205)], 8)
    volume(img, Shape().poly(face), SKIN, 150, dither=0.8)
    hair = spline([(74, 420), (70, 270), (150, 140), (270, 108), (396, 136), (474, 264), (468, 420), (446, 330),
                   (414, 268), (352, 250), (318, 214), (290, 262), (224, 232), (196, 280), (146, 270), (104, 320),
                   (94, 400)], 8)
    volume(img, Shape().poly(hair), HAIR, 36)
    d = ImageDraw.Draw(img)
    for i in range(70):    # damp strands
        x = 110 + noise(i) * 320
        y = 140 + noise(i + 9) * 90
        d.line(spline([(x, y), (x + 14, y + 26), (x + 8 + noise(i + 4) * 20, y + 52)], 5, closed=False),
               fill=rgb(HAIR[3] if i % 3 else HAIR[4]), width=2)
    # nose
    flat(img, Shape().poly(spline([(284, 420), (300, 500), (322, 548), (290, 566), (284, 500)], 6)), SKIN[1], 0.55)
    volume(img, Shape().oval(270, 542, 34, 24), SKIN, 24, outline=False)
    for side in (-1, 1):
        flat(img, Shape().oval(270 + side * 20, 554, 9, 5), SKIN[0], 0.9)
    for side in (-1, 1):
        flat(img, Shape().oval(270 + side * 106, 520, 54, 34), FLUSH, 0.26)
        flat(img, Shape().oval(270 + side * 106, 520, 30, 19), FLUSH, 0.2)
        flat(img, Shape().oval(270 + side * 82, 452, 46, 16), "#6a2a3c", 0.35)      # tired eyes
    return img


def face(t):
    """A flushed, exhausted face with sweat running down it."""
    img = _hot_sky().copy()
    bob = math.sin(t * 2.1) * 6
    layer = _face_base().copy()
    d = ImageDraw.Draw(layer)
    ink = rgb("#22101a")
    lid = 0.35 + 0.3 * (0.5 + 0.5 * math.sin(t * 3.4)) ** 3
    for side in (-1, 1):
        ex, ey = 270 + side * 82, 420
        volume(layer, Shape().oval(ex, ey, 37, 19), ["#8a7a80", "#c8b8b8", "#e8dcd8", "#fff4ee", "#ffffff"], 12, outline=False)
        d.ellipse([ex - 12 - side * 3, ey - 9, ex + 12 - side * 3, ey + 15], fill=rgb("#4a2818"))
        d.ellipse([ex - 6 - side * 3, ey - 3, ex + 6 - side * 3, ey + 9], fill=ink)
        d.rectangle([ex - 8, ey - 3, ex - 4, ey + 1], fill=rgb("#ffffff"))
        cover = ey - 24 + 36 * lid
        flat(layer, Shape().poly(spline([(ex - 42, ey), (ex - 20, ey - 26), (ex + 20, ey - 26), (ex + 42, ey),
                                         (ex + 22, cover), (ex - 22, cover)], 6)), SKIN[2])
        d.line(spline([(ex - 40, ey), (ex - 22, cover), (ex + 22, cover), (ex + 40, ey)], 6, closed=False), fill=ink, width=5)
        d.line([ex - 30, ey + 19, ex + 30, ey + 19], fill=rgb(SKIN[1]), width=3)
        d.line(spline([(ex - side * 46, ey - 68), (ex, ey - 54), (ex + side * 46, ey - 42)], 8, closed=False),
               fill=rgb(HAIR[2]), width=11)
    gape = 10 + 22 * (0.5 + 0.5 * math.sin(t * 7.2))
    mouth = spline([(216, 622), (246, 610), (270, 615), (294, 610), (324, 622), (298, 624 + gape), (242, 624 + gape)], 8)
    volume(layer, Shape().poly(mouth), ["#14040a", "#2a0810", "#481018", "#5c1820", "#702028"], 14)
    d.rectangle([244, 621, 296, 627], fill=rgb("#efe4d8"))
    d.line(spline([(216, 622), (246, 608), (270, 614), (294, 608), (324, 622)], 8, closed=False), fill=rgb("#8c3038"), width=9)
    d.line(spline([(222, 628), (244, 628 + gape), (270, 634 + gape), (298, 628 + gape), (320, 628)], 8, closed=False),
           fill=rgb("#b84a4c"), width=12)
    img.alpha_composite(layer, (0, int(bob)))
    for i in range(22):     # beads that swell, then run
        life = (t * (0.28 + noise(i + 1) * 0.3) + noise(i)) % 1.0
        x = 118 + noise(i + 17) * 304
        y = 276 + noise(i + 29) * 110 + bob
        run = max(0.0, life - 0.45) ** 2 * 900
        r = 3 + 6 * min(1.0, life / 0.45) * (0.6 + noise(i + 5) * 0.5)
        if run > 6:
            flat(img, Shape().line([(x, y), (x + math.sin(run / 40 + i) * 3, y + run - r)], max(2, r * 0.45)), "#ffe2cc", 0.35)
        drop(img, x + math.sin(run / 40 + i) * 3, y + run, r)
    glow(img, 470, 150, 260, "#ffb040", 0.35)
    return img


def chest(t):
    """A heaving chest with the pulse thudding through the shirt."""
    img = _hot_sky().copy()
    breath = math.sin(t * 2 * math.pi * 1.25)
    phase, length = timeline.beat_phase(t)
    beat = math.exp(-phase / length * 6)
    k = 1 + 0.05 * breath + 0.014 * beat
    lift = -12 * breath
    grow = lambda pts: [(270 + (x - 270) * k, 560 + (y - 560) * (1 + 0.025 * breath) + lift) for x, y in pts]
    for side in (-1, 1):     # arms
        volume(img, Shape().line(grow([(270 + side * 205, 390), (270 + side * 255, 620), (270 + side * 262, 1000)]), 100),
               SKIN, 46)
        volume(img, Shape().line(grow([(270 + side * 190, 370), (270 + side * 235, 540)]), 132), SHIRT, 60)
    volume(img, Shape().poly(spline(grow([(218, 120), (322, 120), (336, 290), (204, 290)]), 6)), SKIN, 56)
    volume(img, Shape().poly(spline(grow([(148, -40), (392, -40), (372, 96), (316, 168), (270, 184), (224, 168),
                                          (168, 96)]), 8)), SKIN, 80)     # chin and jaw
    d = ImageDraw.Draw(img)
    d.line(spline(grow([(232, 76), (270, 68), (308, 76)]), 8, closed=False), fill=rgb("#8c3038"), width=10)
    d.line(spline(grow([(236, 92), (270, 104), (304, 92)]), 8, closed=False), fill=rgb("#b84a4c"), width=11)
    body = spline(grow([(204, 262), (336, 262), (474, 330), (498, 430), (448, 600), (430, 760), (450, 1000),
                        (90, 1000), (110, 760), (92, 600), (42, 430), (66, 330)]), 8)
    volume(img, Shape().poly(body), SHIRT, 170, dither=0.8)
    d = ImageDraw.Draw(img)
    d.line(spline(grow([(200, 264), (232, 316), (270, 334), (308, 316), (340, 264)]), 10, closed=False),
           fill=rgb(SHIRT[0]), width=13)
    flat(img, Shape().poly(spline(grow([(270, 346), (306, 430), (292, 560), (270, 640), (248, 560), (234, 430)]), 8)),
         SHIRT[0], 0.4)
    for pts in ([(112, 470), (184, 546), (262, 548)], [(428, 470), (356, 546), (278, 548)], [(150, 720), (270, 694), (390, 720)]):
        d.line(spline(grow(pts), 10, closed=False), fill=rgb(SHIRT[1]), width=7)
    hx, hy = grow([(328, 462)])[0]
    glow(img, hx, hy, 150 + 50 * beat, "#ff2410", 0.5 + 0.6 * beat)
    r = 1 + 0.14 * beat
    heart = [(0, -28), (26, -46), (50, -26), (44, 6), (0, 46), (-44, 6), (-50, -26), (-26, -46)]
    flat(img, Shape().poly(spline([(hx + x * r, hy + y * r) for x, y in heart], 8)), "#ff3a2a", 0.3 + 0.45 * beat)
    rings = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ring = ImageDraw.Draw(rings)
    for age in (phase, phase + length, phase + 2 * length):
        rad = 40 + age * 270
        ring.ellipse([hx - rad, hy - rad, hx + rad, hy + rad],
                     outline=(255, 190, 120, int(255 * clamp(1 - age / 1.2))), width=6)
    img.alpha_composite(rings)
    for i in range(14):
        life = (t * (0.5 + noise(i) * 0.5) + noise(i + 2)) % 1.0
        drop(img, 215 + noise(i + 8) * 110, 120 + life * 190, 3 + noise(i + 4) * 3, 1 - life * 0.5)
    return img


def hand(t):
    """A trembling hand against the burning ground."""
    img = _hot_sky().copy()
    jx = math.sin(t * 61) * 7 + math.sin(t * 37) * 4
    jy = math.cos(t * 53) * 5
    mv = lambda pts, k=1.0: [(x + jx * k, y + jy * k) for x, y in pts]
    volume(img, Shape().line(mv([(205, 1040), (222, 900)], 0.3), 182), SHIRT, 80)
    skin = Shape().line(mv([(216, 930), (262, 660)], 0.6), 128)
    skin.poly(spline(mv([(170, 540), (245, 478), (335, 500), (364, 610), (328, 716), (232, 744), (180, 668)]), 8))
    fingers = [([(316, 648), (392, 578), (448, 528)], (60, 46)),
               ([(316, 525), (354, 392), (374, 268)], (52, 40)),
               ([(266, 510), (278, 352), (286, 212)], (54, 42)),
               ([(216, 520), (200, 372), (190, 250)], (52, 40)),
               ([(182, 560), (134, 452), (102, 360)], (48, 36))]
    creases = []
    for i, (joints, widths) in enumerate(fingers):
        wob = math.sin(t * 29 + i * 1.7) * 7
        pts = [(x + jx + wob * k / 2, y + jy + abs(wob) * k / 3) for k, (x, y) in enumerate(joints)]
        for (p, q), w in zip(zip(pts, pts[1:]), widths):
            skin.line([p, q], w)
        creases.append((pts, widths))
    volume(img, skin, SKIN, 34, dither=0.8)
    d = ImageDraw.Draw(img)
    for pts, widths in creases:
        for (p, q), u in (((pts[0], pts[1]), 0.12), ((pts[0], pts[1]), 0.98), ((pts[1], pts[2]), 0.55)):
            x, y = p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u
            n = math.hypot(q[0] - p[0], q[1] - p[1])
            ax, ay = -(q[1] - p[1]) / n * 17, (q[0] - p[0]) / n * 17
            d.line([x - ax, y - ay, x + ax, y + ay], fill=rgb(SKIN[1]), width=3)
    for pts in ([(188, 570), (250, 560), (330, 545)], [(186, 610), (256, 615), (318, 590)], [(312, 535), (266, 622), (258, 706)]):
        d.line(spline(mv(pts), 10, closed=False), fill=rgb(SKIN[1]), width=4)
    flat(img, Shape().oval(262 + jx, 606 + jy, 68, 58), FLUSH, 0.2)
    for i in range(16):
        life = (t * (0.6 + noise(i) * 0.6) + noise(i + 2)) % 1.0
        x = 190 + noise(i + 8) * 150 + jx
        drop(img, x, 500 + noise(i + 12) * 160 + life * life * 260, 3 + noise(i + 4) * 4, 1 - life * 0.6)
    for side in (-1, 1):     # tremor marks
        for k in range(3):
            x = 270 + side * (215 + k * 16) + jx * 2
            d.arc([x - 40, 380 + k * 30, x + 40, 600 + k * 30], 150 if side < 0 else -30, 210 if side < 0 else 30,
                  fill=rgb("#fff0c8"), width=4)
    return img


# ------------------------------------------------------------ full figure, front
def figure(img, cam, t, alpha=1.0):
    """The same person seen from the front, in the anatomy module's body space."""
    if alpha <= 0.02:
        return
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    for outline in (LEG, _m(LEG)):
        volume(over, Shape().poly(cam.pts(spline(outline, 5))), PANTS, cam.s(16))
        volume(over, Shape().poly(cam.pts([(x, y) for x, y in outline if y > 690])), BOOT, cam.s(10))
    for outline in (ARM, _m(ARM)):
        volume(over, Shape().poly(cam.pts(spline(outline, 5))), SKIN, cam.s(14))
        sleeve = outline[:4] + outline[-4:]
        volume(over, Shape().poly(cam.pts(spline(sleeve, 5))), SHIRT, cam.s(14))
    shirt = [(x, min(y, 398)) for x, y in TORSO]
    volume(over, Shape().poly(cam.pts(spline(shirt, 5))), SHIRT, cam.s(34))
    volume(over, Shape().poly(cam.pts([(130, 394), (230, 394), (232, 425), (180, 440), (128, 425)])), PANTS, cam.s(16))
    volume(over, Shape().poly(cam.pts(spline(HEAD, 6))), SKIN, cam.s(30))
    hair = [(140, 84), (141, 58), (158, 40), (180, 34), (202, 40), (219, 58), (220, 84), (206, 66), (190, 62),
            (170, 68), (154, 64)]
    volume(over, Shape().poly(cam.pts(spline(hair, 5))), HAIR, cam.s(10))
    d = ImageDraw.Draw(over)
    for side in (-1, 1):
        x = 180 + side * 15
        d.line(cam.pts([(x - 6, 93), (x + 6, 93)]), fill=rgb("#22101a"), width=max(1, int(cam.s(2.4))))
        d.line(cam.pts([(x - side * 9, 83), (x + side * 8, 87)]), fill=rgb(HAIR[2]), width=max(1, int(cam.s(2.6))))
    gape = 2.5 + 2 * math.sin(t * 6.5)
    flat(over, Shape().oval(*cam.p(180, 119), cam.s(9), cam.s(gape + 1)), "#3a0c14")
    for side in (-1, 1):
        flat(over, Shape().oval(*cam.p(180 + side * 24, 106), cam.s(10), cam.s(6)), FLUSH, 0.35)
    if alpha < 1:
        over.putalpha(over.getchannel("A").point(lambda v: int(v * alpha)))
    img.alpha_composite(over)
