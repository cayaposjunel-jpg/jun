"""0-8 s: the crossing, the face, the impact."""
import math
from functools import lru_cache

from PIL import Image, ImageDraw

from engine import characters as ch
from engine import city, font
from engine.core import (H, W, Shape, clamp, ease_out, flat, glow, gradient, keys, noise, paste, rgb, shake,
                         smooth, spline, tint, vignette, volume)
from timeline import CLOSEUP_START, GLASS_LANDS, IMPACT, LANDED, SIDE_START

GROUND = 500
STAND_X = 215


# ------------------------------------------------ shot A: down the street
def _scaled(sprite, k):
    size = (max(1, int(sprite.width * k)), max(1, int(sprite.height * k)))
    return sprite.resize(size, Image.NEAREST)


def shot_street(t):
    img = city.perspective_base().copy()
    state = "green" if t < 1.0 else "yellow" if t < 1.9 else "red"
    sx, sy = city.project(5.2, 5.4, 17)
    ImageDraw.Draw(img).line([(sx, sy + 30), city.project(5.2, 0, 17)], fill=rgb("#14122a"), width=4)
    city.traffic_light(img, sx, sy, state, 1.0)
    wx, wy = city.project(-5.1, 3.1, 14)
    ImageDraw.Draw(img).line([(wx, wy + 16), city.project(-5.1, 0, 14)], fill=rgb("#14122a"), width=4)
    city.walk_signal(img, wx, wy)

    # people on the pavements
    for i, (x, z, speed, tone) in enumerate(((-5.9, 17, 0.9, ch.JEANS), (5.9, 22, -1.0, ch.MEDIC),
                                             (-5.8, 31, -0.8, ch.CAR_RED))):
        walker = ch.person_side((t * 1.4 + i * 0.3) % 1, hoodie=tone)
        if speed < 0:
            walker = walker.transpose(Image.FLIP_LEFT_RIGHT)
        k = city.FOCAL * 1.7 / z / 150
        px, py = city.project(x + speed * t * 0.3, 0, z)
        paste(img, _scaled(walker, k), px - 60 * k, py - 160 * k)

    # a car pulling away in the other lane
    z = 24 + t * 7
    px, py = city.project(-2.6, 0, z)
    k = city.FOCAL * 1.8 / z / 176
    rear = _scaled(ch.car_front_master(), k)
    paste(img, rear, px - 100 * k, py - 160 * k)
    for s in (-1, 1):
        glow(img, px + s * 56 * k, py - 60 * k, max(4, 40 * k), "#ff2020", 0.95)

    # the car that does not stop
    z = keys(t, [(0, (62,)), (1.6, (34,)), (CLOSEUP_START, (8.4,))])[0]
    px, py = city.project(1.45, 0, z)
    k = city.FOCAL * 1.85 / z / 176
    bounce = math.sin(t * 23) * 0.8

    def draw_car():
        for s in (-1, 1):
            city.reflections(img, px + s * 56 * k, py + 2, "#ffe7a0", t + s, length=int(40 + 110 * k),
                             spread=max(3, 16 * k))
        paste(img, _scaled(ch.car_front_master(), k), px - 100 * k, py - 160 * k + bounce)
        for s in (-1, 1):
            hx, hy = px + s * 56 * k, py - 160 * k + 100 * k + bounce
            glow(img, hx, hy, 14 + 50 * k, "#fff0b0", 0.95)
            glow(img, hx, hy, 5 + 12 * k, "#ffffff", 0.9)

    def draw_person():
        x = -1.65 + t * 0.93
        fx, fy = city.project(x, 0, 6.4)
        flat(img, Shape().oval(fx + 2, fy + 1, 26, 6), rgb("#05050f", 130))
        sprite = ch.person_side((t * 1.55) % 1, mood="neutral")
        paste(img, _scaled(sprite, 0.96), fx - 58, fy - 154)

    draw_car()
    draw_person()

    fade = 1 - smooth(2.7, 3.15, t)
    for i, (words, color) in enumerate((("WHAT HAPPENS", "#ffffff"), ("TO YOUR BODY", "#ffffff"),
                                        ("WHEN YOU GET", "#ffffff"), ("HIT BY A CAR?", "#ffd23f"))):
        slide = (1 - ease_out((t + 0.35 - i * 0.08) / 0.4)) * 14
        font.text(img, W / 2 + slide, 46 + i * 36, words, color, 4, alpha=fade)
    return img


# ------------------------------------------------------ shot B: the face
@lru_cache(maxsize=1)
def _bokeh():
    img = gradient(W, H, [(0, "#1a1440"), (0.5, "#4a2a58"), (1, "#14101f")])
    for i in range(55):
        col = ["#ffcf7a", "#ff8a5c", "#7ad8ff", "#ff5c8a"][i % 4]
        glow(img, noise(i) * W, noise(i + 40) * H * 0.85, 8 + noise(i + 80) * 30, col, 0.45, bands=4)
    return img


def _eye(img, x, y, open_k, look):
    d = ImageDraw.Draw(img)
    hh = 9 + 13 * open_k
    volume(img, Shape().oval(x, y, 27, hh), ["#8c8ea8", "#c9ccdd", "#f2f3fb", "#ffffff"], 14, outline=False)
    ir = 12 - 2 * open_k
    ix = x + 9 * look
    volume(img, Shape().oval(ix, y, ir, min(ir, hh - 1)), ["#1c0d0a", "#3f2113", "#6b3b1e", "#9a5f30"], 9)
    flat(img, Shape().oval(ix, y, ir * 0.45), rgb("#090406"))
    d.rectangle([ix + 3, y - 6, ix + 7, y - 2], fill=rgb("#ffffff"))
    d.rectangle([ix - 5, y + 3, ix - 3, y + 5], fill=rgb("#ffe9a8"))
    d.arc([x - 29, y - hh - 2, x + 29, y + hh + 2], 195, 345, fill=rgb("#2a1210"), width=4)
    d.arc([x - 27, y - hh, x + 27, y + hh], 25, 155, fill=rgb("#8a4f3a"), width=2)


def shot_face(t):
    u = t - CLOSEUP_START
    img = _bokeh().copy()
    shock = smooth(0.15, 0.5, u)
    cx, cy = 180, 300
    # hoodie and neck
    volume(img, Shape().poly(spline([(20, 660), (44, 520), (112, 468), (180, 490), (248, 468), (316, 520),
                                     (340, 660)], 8)), ch.HOODIE, 40)
    volume(img, Shape().line([(cx, cy + 90), (cx, cy + 180)], 82), ch.SKIN, 34, outline=False)
    flat(img, Shape().oval(cx, cy + 135, 42, 24), rgb("#4a2a24", 120))
    volume(img, Shape().poly(spline([(100, 500), (130, 462), (180, 502), (230, 462), (260, 500), (180, 545)], 6)),
           ch.HOODIE, 16)
    for s in (-1, 1):
        ImageDraw.Draw(img).line([(cx + s * 28, 512), (cx + s * 34, 600)], fill=rgb("#f7f1df"), width=4)
        volume(img, Shape().oval(cx + s * 112, cy + 8, 17, 30), ch.SKIN, 14)
    head = spline([(cx - 108, cy - 40), (cx - 96, cy - 108), (cx, cy - 134), (cx + 96, cy - 108),
                   (cx + 108, cy - 40), (cx + 100, cy + 40), (cx + 66, cy + 104), (cx + 26, cy + 134),
                   (cx - 26, cy + 134), (cx - 66, cy + 104), (cx - 100, cy + 40)], 8)
    volume(img, Shape().poly(head), ch.SKIN, 80, dither=0.45)
    hair = Shape().poly(spline([(cx - 122, cy - 20), (cx - 124, cy - 112), (cx - 60, cy - 166), (cx + 40, cy - 172),
                                (cx + 116, cy - 126), (cx + 122, cy - 24), (cx + 100, cy - 36), (cx + 86, cy - 84),
                                (cx + 36, cy - 66), (cx + 12, cy - 98), (cx - 30, cy - 62), (cx - 82, cy - 74),
                                (cx - 102, cy - 30)], 6))
    volume(img, hair, ch.HAIR, 34)
    d = ImageDraw.Draw(img)
    for i in range(16):
        x = cx - 100 + i * 13
        d.arc([x - 34, cy - 160 + (i % 5) * 7, x + 30, cy - 70 + (i % 4) * 6], 190, 290, fill=rgb("#6e4c46"), width=2)
    look = smooth(0.05, 0.3, u)
    for s in (-1, 1):
        _eye(img, cx + s * 48, cy - 8, shock, look)
        lift = 16 * shock
        d.line(spline([(cx + s * 20, cy - 40 - lift * 1.3), (cx + s * 48, cy - 49 - lift),
                       (cx + s * 80, cy - 36 - lift * 0.6)], 8, closed=False), fill=rgb("#1f1620"), width=9,
               joint="curve")
    volume(img, Shape().poly(spline([(cx - 4, cy - 6), (cx + 6, cy + 24), (cx + 17, cy + 44), (cx, cy + 52),
                                     (cx - 17, cy + 44), (cx - 4, cy + 30)], 6)), ch.SKIN, 16, outline=False)
    d.arc([cx - 18, cy + 34, cx - 4, cy + 50], 40, 200, fill=rgb("#6a3328"), width=2)
    d.arc([cx + 4, cy + 34, cx + 18, cy + 50], 340, 140, fill=rgb("#6a3328"), width=2)
    mh = 4 + 27 * shock
    mw = 30 - 6 * shock
    volume(img, Shape().oval(cx, cy + 82, mw + 5, mh + 4), ["#5a1f24", "#95403c", "#bf5e50", "#dd8670"], 6)
    if shock > 0.15:
        flat(img, Shape().oval(cx, cy + 82, mw, mh), rgb("#2a060c"))
        flat(img, Shape().poly([(cx - mw * 0.7, cy + 82 - mh * 0.72), (cx + mw * 0.7, cy + 82 - mh * 0.72),
                                (cx + mw * 0.6, cy + 82 - mh * 0.42), (cx - mw * 0.6, cy + 82 - mh * 0.42)]),
             rgb("#f4f0ea"))
        flat(img, Shape().oval(cx, cy + 82 + mh * 0.55, mw * 0.6, mh * 0.32), rgb("#a63a46"))
    # headlights bearing down from the right
    g = smooth(0.0, 1.1, u)
    glow(img, 372, 300, 110 + 260 * g, "#fff0b8", 0.35 + 0.55 * g)
    glow(img, 372, 250, 40 + 90 * g, "#ffffff", g)
    for i in range(14):
        y = noise(i) * H
        x = W - ((u * 900 + noise(i + 3) * 500) % 520)
        d.line([x, y, x + 46, y], fill=(255, 244, 200, 120), width=2)
    z = 1.0 + 0.10 * u
    cw, chh = int(W / z), int(H / z)
    img = img.crop(((W - cw) // 2, int((H - chh) * 0.45), (W - cw) // 2 + cw, int((H - chh) * 0.45) + chh))
    img = img.resize((W, H), Image.NEAREST)
    img = shake(img, t, 1 + 5 * g)
    if u > 0.12:
        j = math.sin(t * 60) * 3
        font.text(img, W / 2 + j, 548, "SKRRRR!", "#ffd23f", 6, alpha=clamp((u - 0.12) * 8))
    return img


# ------------------------------------------------------ shot C: the side
def _car_x(t):
    if t < IMPACT:
        return 229 + (IMPACT - t) * 340
    return keys(t, [(IMPACT, (229,)), (5.75, (200,)), (6.6, (182,)), (LANDED, (180,))])[0]


def _body(t):
    """Hip position and rotation; a negative angle tips the head to the right."""
    return keys(t, [(IMPACT, (STAND_X, 422, 0)), (5.3, (227, 414, -30)), (5.75, (250, 418, -68)),
                    (6.15, (262, 422, -80)), (6.6, (232, 422, -86)), (7.0, (150, 448, -97)),
                    (LANDED, (104, 488, -90))])


def draw_victim(img, x, y, angle, arms, legs, mood):
    spr = ch.person_front(arms=arms, legs=legs, mood=mood)
    spr = spr.rotate(angle, resample=Image.NEAREST, center=(100, 100))
    paste(img, spr, x - 100, y - 100)


def _burst(img, x, y, age, seed, color, n=34, speed=190):
    d = ImageDraw.Draw(img)
    for i in range(n):
        a = noise(seed + i) * math.tau
        v = speed * (0.25 + noise(seed + i + 70))
        px = x + math.cos(a) * v * age * 0.6
        py = y + math.sin(a) * v * age * 0.5 + 130 * age * age
        s = 2 if i % 3 else 3
        if py < GROUND + 20:
            d.rectangle([px, py, px + s - 1, py + s - 1], fill=rgb(color))


def shot_side(t):
    img = city.side_base().copy()
    d = ImageDraw.Draw(img)
    # signals and bystanders
    d.line([(318, 424), (318, 300)], fill=rgb("#14122a"), width=4)
    city.traffic_light(img, 318, 262, "red")
    after = t > IMPACT + 0.45
    for i, (x, tone, direction) in enumerate(((36, ch.MEDIC, 1), (108, ch.CAR_RED, -1))):
        phase = 0.0 if after else (t * 1.3 + i * 0.4) % 1
        walker = ch.person_side(phase, hoodie=tone, mood="shock" if after else "neutral")
        walker = _scaled(walker, 0.6)
        px = x + direction * (min(t, IMPACT + 0.45) - SIDE_START) * 16   # they stop where they are
        if after:
            direction = 1
        if direction < 0:
            walker = walker.transpose(Image.FLIP_LEFT_RIGHT)
        paste(img, walker, px - 36, 424 - 96)

    cx = _car_x(t)
    # skid marks behind the rear wheel
    if cx < 340:
        d.line([(cx + 62, 505), (min(W, cx + 62 + (340 - cx)), 505)], fill=rgb("#08070e"), width=4)

    x, y, ang = _body(t)
    k = smooth(IMPACT, IMPACT + 0.35, t)
    down = smooth(6.6, LANDED, t)
    flail = math.sin((t - IMPACT) * 7) * 0.35 * k * (1 - down)
    arms = (-0.16 - 1.9 * k * (1 - down) - 0.5 * down + flail, -0.08 - 2.3 * k * (1 - down) - 0.3 * down,
            0.16 + 2.1 * k * (1 - down) + 0.35 * down - flail, 0.08 + 2.5 * k * (1 - down) + 0.2 * down)
    legs = (-0.05 - 0.55 * k * (1 - down) - 0.12 * down, -0.15 * k + flail * 0.6,
            0.05 - 0.9 * k * (1 - down) + 0.14 * down, -0.35 * k * (1 - down) + 0.1 * down)
    mood = "neutral" if t < 4.45 else "shock" if t < 6.9 else "closed"
    lift = clamp((500 - y - 78) / 60)
    flat(img, Shape().oval(x + (-20 if t > 7.0 else 0), GROUND + 2, 24 + 60 * down, 6),
         rgb("#05050f", int(140 * (1 - lift * 0.6))))

    car = ch.car_side(angle=-cx / 22.0, damage=smooth(5.9, 6.05, t))
    cy = 505 - 119 + (math.sin(t * 40) * 1.2 if t < IMPACT else 4 * smooth(IMPACT, 5.5, t) * (1 - down))
    on_top = t >= 5.3   # once thrown, the body is in front of the car
    if not on_top:
        draw_victim(img, x, y, ang, arms, legs, mood)
    paste(img, car, cx - 3, cy)
    glow(img, cx + 8, cy + 68, 70, "#fff0b0", 0.8)
    city.reflections(img, cx + 8, 512, "#ffe7a0", t, length=46, spread=18)
    if on_top:
        draw_victim(img, x, y, ang, arms, legs, mood)

    # tyre smoke
    if 4.45 < t < 7.6:
        for i in range(26):
            age = (t * 1.8 + noise(i)) % 1.0
            px = cx + 62 + (0 if i % 2 else 180) + age * 70 * (0.5 + noise(i + 5))
            py = 503 - age * 26 * noise(i + 8)
            flat(img, Shape().oval(px, py, 3 + age * 11), rgb("#cfc8dc", int(110 * (1 - age))))
    if t >= IMPACT:
        age = t - IMPACT
        _burst(img, cx + 8, cy + 70, age * 0.8, 10, "#e8fbff", 30)
        if age < 0.45:
            px, py = STAND_X + 14, 455
            for i in range(12):
                a = i * math.tau / 12
                r0, r1 = 8 + age * 60, 22 + age * 150
                d = ImageDraw.Draw(img)
                d.line([px + math.cos(a) * r0, py + math.sin(a) * r0, px + math.cos(a) * r1,
                        py + math.sin(a) * r1], fill=rgb("#fff4b0"), width=3)
            glow(img, px, py, 90 * (1 - age), "#ffffff", 1 - age * 2)
    if t >= GLASS_LANDS:
        _burst(img, cx + 125, cy + 30, (t - GLASS_LANDS) * 0.7, 300, "#bfeaf5", 40, 150)

    img = shake(img, t, 9 * math.exp(-max(0, t - IMPACT) * 4) if t >= IMPACT else 1.5)
    bars = int(46 * smooth(IMPACT, IMPACT + 0.3, t))
    d = ImageDraw.Draw(img)
    if bars:
        d.rectangle([0, 0, W, bars], fill=(0, 0, 0, 255))
        d.rectangle([0, H - bars, W, H], fill=(0, 0, 0, 255))
    if IMPACT + 0.03 <= t < 6.5:
        pop = 1 + int(2 * (1 - ease_out((t - IMPACT) / 0.18)))
        font.text(img, W / 2, 150, "THUD!", "#ff5a3c", 8 + pop, alpha=1 - smooth(6.1, 6.5, t))
    return img


def render(t):
    if t < CLOSEUP_START:
        img = shot_street(t)
    elif t < SIDE_START:
        img = shot_face(t)
    else:
        img = shot_side(t)
    vignette(img)
    tint(img, "#ffffff", 0.9 * max(0, 1 - abs(t - IMPACT) / 0.12))
    tint(img, "#dff4ff", smooth(7.7, 8.0, t))
    return img
