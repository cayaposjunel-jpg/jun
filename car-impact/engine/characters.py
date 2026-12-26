"""People and vehicles, built from shaded shapes."""
import math
from functools import lru_cache

from PIL import Image, ImageDraw

from .core import Shape, flat, glow, layer, line, poly, rect, rgb, spline, volume

SKIN = ["#4a2a24", "#8a4f3a", "#b97552", "#dc9a6c", "#f3bd8c"]
HAIR = ["#0d0a10", "#1f1620", "#33222a", "#4d3438", "#6e4c46"]
HOODIE = ["#4a2a0c", "#8f5410", "#c98218", "#f2ae2b", "#ffd566"]
JEANS = ["#10162e", "#1c2a52", "#2b407a", "#3d5a9e", "#5b7ec2"]
SHOE = ["#3a3c4c", "#8b8e9c", "#c6c9d4", "#eceef4", "#ffffff"]
MEDIC = ["#06282c", "#0b4a4e", "#107174", "#1a9a98", "#43c4bb"]
HIVIS = ["#3b4206", "#6d7d08", "#a3ba0c", "#d5ee22", "#f2ff85"]
STEEL = ["#1b1f2b", "#3b4254", "#687288", "#9aa5bb", "#d3dbea"]


def _seg(origin, length, angle):
    """Point `length` away; 0 rad is straight down, positive swings right."""
    return (origin[0] + math.sin(angle) * length, origin[1] + math.cos(angle) * length)


def _limb(img, a, b, c, w1, w2, ramp, radius=4):
    volume(img, Shape().line([a, b], w1).oval(a[0], a[1], w1 / 2), ramp, radius)
    volume(img, Shape().line([b, c], w2).oval(b[0], b[1], w2 / 2), ramp, radius)


# ------------------------------------------------------------ pedestrian
def person_front(arms=(-0.16, -0.08, 0.16, 0.08), legs=(-0.05, 0.0, 0.05, 0.0),
                 mood="neutral", bob=0.0):
    """Front view, 200x200, hips at (100, 100), about 152 px tall.

    arms/legs are (left upper, left lower, right upper, right lower) angles.
    """
    img = layer(200, 200)
    hx, hy = 100, 100 + bob
    for side, ua, la in ((-1, legs[0], legs[1]), (1, legs[2], legs[3])):
        hip = (hx + 7 * side, hy)
        knee = _seg(hip, 36, ua)
        ankle = _seg(knee, 34, la)
        _limb(img, hip, knee, ankle, 13, 10, JEANS)
        volume(img, Shape().oval(ankle[0] + 3 * side, ankle[1] + 4, 8, 4.5), SHOE, 4)
    # torso
    torso = spline([(hx - 17, hy - 47), (hx - 6, hy - 51), (hx + 6, hy - 51), (hx + 17, hy - 47),
                    (hx + 13, hy - 24), (hx + 13, hy + 4), (hx - 13, hy + 4), (hx - 13, hy - 24)], 5)
    volume(img, Shape().poly(torso), HOODIE, 10)
    line(img, [(hx - 9, hy - 10), (hx + 9, hy - 10)], HOODIE[1])
    line(img, [(hx - 9, hy - 10), (hx - 11, hy + 1)], HOODIE[1])
    line(img, [(hx + 9, hy - 10), (hx + 11, hy + 1)], HOODIE[1])
    for dx in (-3, 3):
        line(img, [(hx + dx, hy - 45), (hx + dx, hy - 32)], "#f7f1df")
    for side, ua, la in ((-1, arms[0], arms[1]), (1, arms[2], arms[3])):
        sh = (hx + 17 * side, hy - 43)
        elbow = _seg(sh, 26, ua)
        hand = _seg(elbow, 23, la)
        _limb(img, sh, elbow, hand, 10, 8, HOODIE)
        volume(img, Shape().oval(hand[0], hand[1] + 2, 4.5, 5), SKIN, 3)
    # neck, head, face
    volume(img, Shape().line([(hx, hy - 55), (hx, hy - 48)], 9), SKIN, 4, outline=False)
    cy = hy - 65
    volume(img, Shape().oval(hx, cy, 11.5, 13), SKIN, 9)
    hair = Shape().oval(hx, cy - 4, 13, 11.5).cut_poly(
        [(hx - 10, cy + 12), (hx - 10, cy - 3), (hx - 3, cy - 7), (hx + 10, cy - 4), (hx + 10, cy + 12)])
    volume(img, hair, HAIR, 5)
    d = ImageDraw.Draw(img)
    ink = rgb("#1a0f14")
    if mood == "shock":
        for s in (-1, 1):
            ex = hx + 5 * s
            d.rectangle([ex - 2, cy - 2, ex + 2, cy + 2], fill=rgb("#ffffff"), outline=ink)
            d.point((ex, cy), fill=ink)
            d.line([ex - 3, cy - 5, ex + 2 * s, cy - 6], fill=ink)
        d.ellipse([hx - 3, cy + 5, hx + 3, cy + 10], fill=rgb("#3a1016"), outline=ink)
    elif mood == "closed":
        for s in (-1, 1):
            d.line([hx + 5 * s - 2, cy + 1, hx + 5 * s + 2, cy + 1], fill=ink)
        d.line([hx - 2, cy + 7, hx + 2, cy + 7], fill=ink)
    else:
        for s in (-1, 1):
            d.rectangle([hx + 5 * s - 1, cy - 1, hx + 5 * s, cy + 1], fill=ink)
            d.line([hx + 5 * s - 2, cy - 5, hx + 5 * s + 2, cy - 5], fill=ink)
        d.line([hx - 3, cy + 7, hx + 3, cy + 7], fill=rgb("#7a3b32"))
    return img


def person_side(phase, hoodie=HOODIE, jeans=JEANS, hair=HAIR, mood="neutral"):
    """Side view walking to the right, 120x170, feet at (60, 160)."""
    img = layer(120, 170)
    ph = phase * math.tau
    bob = abs(math.sin(ph)) * 3
    hip = (60, 88 - bob)

    def leg(off, shade_down):
        sw = math.sin(ph + off)
        bend = max(0.0, math.cos(ph + off)) * 0.9
        knee = _seg(hip, 36, sw * 0.48)
        ankle = _seg(knee, 35, sw * 0.48 - bend)
        ramp = [jeans[0]] + list(jeans[:-1]) if shade_down else jeans
        _limb(img, hip, knee, ankle, 13, 10, ramp)
        volume(img, Shape().oval(ankle[0] + 5, ankle[1] + 2, 9, 4.5), SHOE, 4)

    def arm(off, shade_down):
        sw = math.sin(ph + off)
        sh = (62, 46 - bob)
        elbow = _seg(sh, 24, sw * 0.5)
        hand = _seg(elbow, 22, sw * 0.5 + 0.35)
        ramp = [hoodie[0]] + list(hoodie[:-1]) if shade_down else hoodie
        _limb(img, sh, elbow, hand, 10, 8, ramp)
        volume(img, Shape().oval(hand[0], hand[1] + 1, 4.5), SKIN, 3)

    leg(math.pi, True)
    arm(0, True)
    leg(0, False)
    torso = spline([(53, 40 - bob), (66, 37 - bob), (73, 52 - bob), (68, 90 - bob), (52, 91 - bob), (50, 62 - bob)], 5)
    volume(img, Shape().poly(torso), hoodie, 10)
    volume(img, Shape().oval(50, 45 - bob, 9, 8), hoodie, 6)   # hood
    arm(math.pi, False)
    cy = 23 - bob
    volume(img, Shape().line([(62, cy + 10), (61, cy + 17)], 8), SKIN, 3, outline=False)
    volume(img, Shape().oval(63, cy, 11, 12.5).poly([(72, cy - 2), (78, cy + 3), (72, cy + 5)]), SKIN, 8)
    volume(img, Shape().oval(60, cy - 4, 13, 11).cut_poly(
        [(63, cy + 12), (64, cy - 2), (69, cy - 7), (80, cy - 6), (80, cy + 12)]), hair, 5)
    d = ImageDraw.Draw(img)
    ink = rgb("#1a0f14")
    if mood == "shock":
        d.rectangle([68, cy - 3, 72, cy + 1], fill=rgb("#ffffff"), outline=ink)
        d.ellipse([68, cy + 5, 72, cy + 10], fill=rgb("#3a1016"), outline=ink)
    else:
        d.rectangle([69, cy - 2, 70, cy], fill=ink)
        d.line([69, cy + 7, 72, cy + 7], fill=rgb("#7a3b32"))
    return img


# ------------------------------------------------------------ vehicles
CAR_RED = ["#25040c", "#5c0a18", "#981222", "#d42a2e", "#ff7a62"]
GLASS = ["#0b1330", "#152552", "#264680", "#4a78ab", "#a9d8ee"]
TYRE = ["#05060a", "#0d0f17", "#171a25", "#262a38", "#3b4052"]


def _wheel(img, x, y, r, angle):
    volume(img, Shape().oval(x, y, r), TYRE, 7)
    volume(img, Shape().oval(x, y, r * 0.62), STEEL, 7)
    for i in range(5):
        a = angle + i * math.tau / 5
        line(img, [(x, y), (x + math.cos(a) * r * 0.55, y + math.sin(a) * r * 0.55)], STEEL[1], 3)
    volume(img, Shape().oval(x, y, r * 0.18), STEEL, 3)


def car_side(angle=0.0, damage=0.0, lights=True, hazard=False, driver=True):
    """Sedan facing left, 310x130. Ground line is y=119, front bumper x=3."""
    img = layer(310, 130)
    body = spline([(4, 88), (5, 68), (16, 58), (60, 51), (100, 48), (138, 10), (160, 5), (222, 7),
                   (262, 46), (300, 52), (306, 70), (304, 94), (270, 100), (160, 101), (40, 100), (8, 97)], 6)
    volume(img, Shape().poly(body), CAR_RED, 26)
    win_f = [(110, 47), (141, 14), (162, 11), (170, 12), (170, 47)]
    win_r = [(177, 47), (177, 12), (219, 13), (250, 46)]
    volume(img, Shape().poly(win_f), GLASS, 14)
    volume(img, Shape().poly(win_r), GLASS, 14)
    if driver:   # looking down at a lit phone, not at the road
        volume(img, Shape().oval(153, 28, 8, 9).poly([(144, 47), (148, 36), (164, 36), (170, 47)]),
               ["#04060f", "#0a0e1e", "#101730", "#1a2444", "#283760"], 6, outline=False)
        rect(img, 139, 38, 144, 46, "#c8f4ff")
        glow(img, 141, 41, 14, "#3fbfe0", 0.55)
    flat(img, Shape().line([(118, 40), (138, 18)], 3).line([(186, 36), (200, 18)], 3), rgb("#e8fbff", 110))
    line(img, [(173, 50), (171, 98)], CAR_RED[0])
    line(img, [(106, 52), (104, 96)], CAR_RED[0])
    line(img, [(238, 50), (236, 80)], CAR_RED[0])
    line(img, [(14, 66), (100, 56), (200, 57), (298, 60)], CAR_RED[4])
    line(img, [(10, 90), (300, 88)], CAR_RED[1], 2)
    rect(img, 183, 56, 194, 58, STEEL[4])
    rect(img, 113, 56, 124, 58, STEEL[4])
    volume(img, Shape().oval(107, 45, 7, 4.5), CAR_RED, 4)   # mirror
    volume(img, Shape().poly([(3, 84), (24, 84), (30, 100), (6, 98)]), TYRE, 4)
    for x in (62, 242):
        volume(img, Shape().oval(x, 97, 27), ["#05060a"] * 3, 3)
        _wheel(img, x, 97, 22, angle)
    head = [(6, 67), (22, 62), (23, 72), (6, 76)]
    poly(img, head, "#fff6c8" if lights else "#9aa5bb")
    poly(img, [(298, 56), (306, 62), (306, 72), (297, 70)], "#ff3b3b")
    if hazard:
        for x, y in ((9, 80), (303, 78)):
            rect(img, x - 3, y - 2, x + 3, y + 2, "#ffb020")
            glow(img, x, y, 24, "#ff9a10", 0.8)
    if damage > 0:   # dented hood and a star-cracked windscreen
        volume(img, Shape().poly([(36, 56), (58, 62), (84, 50), (62, 53)]),
               ["#25040c", "#3d0710", "#5c0a18", "#781020", "#981222"], 5, alpha=damage, outline=False)
        d = ImageDraw.Draw(img)
        cx, cy = 128, 30
        for i in range(11):
            a = i * math.tau / 11 + 0.3
            r = (9 + (i * 7) % 13) * damage
            d.line([cx, cy, cx + math.cos(a) * r * 0.8, cy + math.sin(a) * r], fill=rgb("#eafcff"))
        for r in (5, 10):
            d.arc([cx - r, cy - r, cx + r, cy + r], 20, 320, fill=rgb("#bfeaf5"))
    return img


@lru_cache(maxsize=1)
def car_front_master():
    """Head-on view, 200x170, wheels touch y=160."""
    img = layer(200, 170)
    for x in (34, 166):
        volume(img, Shape().oval(x, 138, 17, 23), TYRE, 8)
    roof = spline([(46, 70), (60, 24), (100, 16), (140, 24), (154, 70)], 8, closed=True)
    volume(img, Shape().poly(roof), CAR_RED, 16)
    volume(img, Shape().poly([(56, 68), (67, 31), (133, 31), (144, 68)]), GLASS, 16)
    flat(img, Shape().line([(74, 60), (86, 36)], 5), rgb("#e8fbff", 90))
    volume(img, Shape().oval(120, 52, 9, 10).poly([(106, 68), (110, 62), (132, 62), (138, 68)]),
           ["#04060f", "#0a0e1e", "#101730", "#1a2444", "#283760"], 6, outline=False)
    rect(img, 108, 58, 113, 64, "#c8f4ff")
    body = spline([(16, 104), (26, 74), (60, 66), (140, 66), (174, 74), (184, 104), (180, 142),
                   (100, 148), (20, 142)], 6)
    volume(img, Shape().poly(body), CAR_RED, 24)
    for s in (-1, 1):
        volume(img, Shape().oval(100 + 88 * s, 72, 10, 7), CAR_RED, 5)
        poly(img, [(100 + 72 * s, 92), (100 + 40 * s, 98), (100 + 42 * s, 108), (100 + 70 * s, 106)], "#fff6c8")
    volume(img, Shape().poly([(66, 112), (134, 112), (126, 130), (74, 130)]), TYRE, 6)
    for y in (117, 122, 126):
        line(img, [(74, y), (126, y)], STEEL[2])
    rect(img, 84, 133, 116, 141, "#e8ecf2")
    line(img, [(40, 84), (100, 80), (160, 84)], CAR_RED[4])
    return img


def ambulance_side(t, doors=0.0, lights=True):
    """Ambulance facing right, 250x150, ground at y=140."""
    img = layer(260, 150)
    white = ["#3a3f55", "#8389a3", "#bcc3d6", "#e6eaf4", "#ffffff"]
    volume(img, Shape().poly([(20, 24), (168, 24), (168, 120), (20, 120)]), white, 14)
    volume(img, Shape().poly(spline([(168, 44), (204, 46), (226, 78), (244, 86), (246, 118), (168, 120)], 4)),
           white, 14)
    volume(img, Shape().poly([(174, 52), (200, 53), (217, 79), (174, 79)]), GLASS, 10)
    rect(img, 20, 86, 168, 99, "#e8392f")
    rect(img, 168, 92, 245, 99, "#e8392f")
    for x in range(24, 164, 20):
        poly(img, [(x, 108), (x + 10, 108), (x + 4, 116), (x - 6, 116)], "#d5ee22")
    # blue "star of life" style cross
    for a in (0, math.pi / 3, -math.pi / 3):
        dx, dy = math.sin(a) * 17, math.cos(a) * 17
        line(img, [(94 - dx, 56 - dy), (94 + dx, 56 + dy)], "#1b63d6", 9)
    line(img, [(94, 46), (94, 66)], "#ffffff", 3)
    if doors > 0:   # rear doors swinging
        w = int(34 * doors)
        volume(img, Shape().poly([(20, 30), (20 - w * 0.55, 24), (20 - w * 0.55, 126), (20, 120)]), white, 6)
        rect(img, 22, 32, 44, 116, "#fff1c4")
        rect(img, 26, 96, 44, 104, STEEL[3])
    for x in (58, 212):
        volume(img, Shape().oval(x, 120, 24), ["#05060a"] * 3, 3)
        _wheel(img, x, 120, 20, 0.0)
    if lights:
        phase = int(t * 6) % 2
        for i, (x, col, dim) in enumerate(((40, "#ff3040", "#5a1018"), (148, "#2f7bff", "#0e2256"),
                                           (188, "#ff3040", "#5a1018"))):
            on = (i % 2) == phase
            rect(img, x - 8, 16 if i < 2 else 37, x + 8, 24 if i < 2 else 45, col if on else dim)
            if on:
                glow(img, x, 20 if i < 2 else 41, 42, col, 0.85)
    poly(img, [(240, 90), (246, 92), (246, 104), (240, 104)], "#fff6c8")
    return img


# ------------------------------------------------------------ responders
def paramedic(kneel=0.0, walk=0.0, facing=1, hands=(0.0, 0.0), bag=True, suit=MEDIC, vest=True):
    """120x150, feet at (60, 140). kneel 0..1. facing +1 right, -1 left."""
    img = layer(120, 150)
    ph = walk * math.tau
    drop = 26 * kneel
    hip = (56, 80 + drop)
    run = 1 - kneel
    for i, off in enumerate((math.pi, 0)):
        sw = math.sin(ph + off) * 0.6 * run
        upper = sw + (1.35 if i else 0.25) * kneel
        lower = sw - max(0, math.cos(ph + off)) * 0.8 * run + (0.0 if i else -1.55) * kneel
        knee = _seg(hip, 30, upper)
        ankle = _seg(knee, 28, lower)
        _limb(img, hip, knee, ankle, 13, 11, suit)
        volume(img, Shape().oval(ankle[0] + 4, ankle[1] + 2, 8, 4.5), ["#05060a", "#14161f", "#232736", "#3a4055"], 3)
    lean = 14 * kneel
    chest = (58 + lean, 46 + drop)
    volume(img, Shape().line([hip, chest], 21), suit, 9)
    if vest:
        volume(img, Shape().line([(hip[0] + lean * 0.3, hip[1] - 14), chest], 22), HIVIS, 9)
        line(img, [(chest[0] - 10, chest[1] + 9), (chest[0] + 10, chest[1] + 9)], "#eef2ff", 3)
    cx, cy = chest[0] + 3 + lean * 0.2, chest[1] - 23
    volume(img, Shape().oval(cx, cy, 10.5, 11.5), SKIN, 7)
    volume(img, Shape().oval(cx - 2, cy - 5, 12, 9).cut_poly(
        [(cx + 1, cy + 8), (cx + 2, cy - 3), (cx + 15, cy - 3), (cx + 15, cy + 8)]), HAIR, 5)
    d = ImageDraw.Draw(img)
    d.rectangle([cx + 4, cy - 1, cx + 5, cy + 1], fill=rgb("#1a0f14"))
    for j, off in enumerate((0, math.pi)):
        sw = math.sin(ph + off) * 0.7 * run
        sh = (chest[0] + 3, chest[1] - 2)
        elbow = _seg(sh, 22, sw + (0.8 + hands[j] * 0.3) * kneel)
        hand = _seg(elbow, 21, sw + 0.5 * run + (1.5 + hands[j]) * kneel)
        _limb(img, sh, elbow, hand, 10, 8, suit)
        volume(img, Shape().oval(hand[0], hand[1], 4.5), ["#0d2a5c", "#17479a", "#2a6fd1", "#56a0f0"], 3)
        if bag and j == 0 and kneel < 0.2:
            volume(img, Shape().poly([(hand[0] - 10, hand[1] + 2), (hand[0] + 10, hand[1] + 2),
                                      (hand[0] + 10, hand[1] + 18), (hand[0] - 10, hand[1] + 18)]),
                   ["#3d060c", "#7c0f18", "#b81d24", "#e8443c"], 6)
            rect(img, hand[0] - 2, hand[1] + 6, hand[0] + 2, hand[1] + 14, "#ffffff")
            rect(img, hand[0] - 4, hand[1] + 8, hand[0] + 4, hand[1] + 12, "#ffffff")
    return img if facing > 0 else img.transpose(Image.FLIP_LEFT_RIGHT)


def stretcher(dst, x, y, w=120, patient=True):
    """Wheeled stretcher whose mattress top is at y, centred on x."""
    line(dst, [(x - w / 2, y + 8), (x + w / 2, y + 8)], STEEL[3], 3)
    for s in (-1, 1):
        line(dst, [(x + s * w * 0.35, y + 8), (x - s * w * 0.2, y + 34)], STEEL[2], 3)
        volume(dst, Shape().oval(x + s * w * 0.32, y + 38, 5), TYRE, 3)
        line(dst, [(x - s * w * 0.2, y + 34), (x + s * w * 0.32, y + 36)], STEEL[2], 2)
    volume(dst, Shape().line([(x - w / 2 + 4, y + 3), (x + w / 2 - 4, y + 3)], 9), MEDIC, 4)
    if patient:
        volume(dst, Shape().line([(x - w * 0.34, y - 7), (x + w * 0.38, y - 5)], 15),
               ["#4a1208", "#8c2a12", "#cf4a1e", "#f2752f", "#ffab5e"], 7)
        volume(dst, Shape().oval(x - w * 0.45, y - 9, 9, 8.5), SKIN, 6)
        volume(dst, Shape().oval(x - w * 0.49, y - 12, 8, 6), HAIR, 4)
        volume(dst, Shape().oval(x - w * 0.42, y - 8, 4.5, 4), ["#1d4a5c", "#4fa5c0", "#a6e4f2", "#e8fdff"], 3, alpha=0.9)
        line(dst, [(x - w * 0.05, y - 13), (x - w * 0.02, y + 2)], "#20242f", 3)
        line(dst, [(x + w * 0.2, y - 13), (x + w * 0.23, y + 2)], "#20242f", 3)
