"""The head in profile, a lateral view of the brain, and a field of neurons."""
import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from .core import H, W, Shape, clamp, flat, glow, noise, rgb, spline, volume
from .stage import flow, point_on

CORTEX = ["#3c0f22", "#7c2a44", "#b4506a", "#dc8290", "#f8bcb8"]
CEREB = ["#2e0c24", "#62234a", "#94416e", "#bd6890", "#e6a0b8"]
STEM = ["#46261c", "#86533c", "#b9805c", "#dcaa80", "#f6d6ae"]
BONE = ["#3c3a52", "#8b8793", "#c6bfb2", "#e9e2d0", "#fffaf0"]

# facing left; the brain fills the back and top of the skull
CEREBRUM = [(62, 470), (70, 392), (112, 316), (182, 262), (268, 246), (354, 260), (428, 310), (478, 388),
            (488, 470), (466, 532), (418, 556), (360, 536), (318, 566), (252, 590), (178, 580), (140, 546),
            (150, 508), (110, 512), (74, 500)]
CEREBELLUM = [(330, 556), (382, 540), (444, 556), (468, 594), (440, 636), (388, 652), (338, 632), (316, 594)]
BRAINSTEM = [(270, 558), (324, 566), (330, 612), (320, 670), (324, 748), (286, 752), (282, 672), (258, 626),
             (252, 590)]


def _clip_lines(img, mask_shape, paths, dark, light, width):
    """Draw grooves that stay inside an organ's outline."""
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    for p in paths:
        d.line([(x + 3, y + 4) for x, y in p], fill=rgb(light, 210), width=max(1, width - 2), joint="curve")
        d.line(p, fill=rgb(dark), width=width, joint="curve")
    mask, x0, y0 = mask_shape.mask(img.width, img.height, 4)
    full = np.zeros((img.height, img.width), bool)
    full[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]] = mask[:img.height - y0, :img.width - x0]
    arr = np.array(over)
    arr[..., 3] *= full
    img.alpha_composite(Image.fromarray(arr, "RGBA"))


def _vessel_tree():
    """Branching arteries climbing over the cortex from the base."""
    paths = []

    def grow(x, y, ang, length, width, depth, k):
        pts = [(x, y)]
        for i in range(5):
            ang += (noise(k + i * 3) - 0.5) * 0.55
            x, y = x + math.cos(ang) * length / 5, y + math.sin(ang) * length / 5
            pts.append((x, y))
        paths.append((pts, width))
        if depth:
            grow(x, y, ang - 0.55 - noise(k + 7) * 0.3, length * 0.74, width * 0.68, depth - 1, k * 2 + 11)
            grow(x, y, ang + 0.5 + noise(k + 9) * 0.3, length * 0.7, width * 0.68, depth - 1, k * 2 + 29)

    grow(246, 578, -2.55, 88, 9, 3, 3)
    grow(262, 570, -1.75, 92, 9, 3, 17)
    grow(286, 566, -0.85, 82, 8, 3, 41)
    return paths


VESSELS = _vessel_tree()


@lru_cache(maxsize=1)
def lateral_brain():
    """The brain itself, on a transparent layer."""
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    volume(img, Shape().poly(spline(BRAINSTEM, 6)), STEM, 30)
    d = ImageDraw.Draw(img)
    for x in (282, 296, 310):
        d.line(spline([(x, 580), (x + 6, 640), (x, 700), (x + 4, 746)], 8, closed=False), fill=rgb(STEM[1]), width=3)
    cereb = Shape().poly(spline(CEREBELLUM, 8))
    volume(img, cereb, CEREB, 44)
    folia = [spline([(306, 566 + i * 12), (392, 588 + i * 12), (476, 562 + i * 11)], 14, closed=False) for i in range(-2, 9)]
    _clip_lines(img, cereb, folia, CEREB[0], CEREB[3], 4)
    cortex = Shape().poly(spline(CEREBRUM, 8))
    volume(img, cortex, CORTEX, 120, dither=0.7)
    grooves = []
    for gy in range(264, 590, 44):
        for gx in range(70, 490, 56):
            k = gx * 7 + gy
            x = gx + (noise(k) - 0.5) * 34
            y = gy + (noise(k + 1) - 0.5) * 30
            ang = noise(k + 2) * 2 * math.pi
            pts = [(x, y)]
            for i in range(4):
                ang += (noise(k + 3 + i) - 0.5) * 2.4
                x, y = x + math.cos(ang) * 17, y + math.sin(ang) * 17
                pts.append((x, y))
            grooves.append(spline(pts, 6, closed=False))
    _clip_lines(img, cortex, grooves, CORTEX[0], CORTEX[4], 6)
    big = [spline([(140, 520), (218, 486), (300, 470), (372, 430), (396, 392)], 12, closed=False),
           spline([(270, 250), (284, 320), (254, 372), (262, 440), (236, 476)], 12, closed=False)]
    _clip_lines(img, cortex, big, CORTEX[0], CORTEX[4], 8)
    for pts, width in VESSELS:
        d.line(pts, fill=rgb("#4c0414"), width=max(2, int(width) + 2), joint="curve")
        d.line(pts, fill=rgb("#d22438"), width=max(1, int(width)), joint="curve")
        d.line([(x - 1, y - 1) for x, y in pts], fill=rgb("#ff7a6a"), width=max(1, int(width / 3)), joint="curve")
    return img


def vessel_flow(img, t, scale=1.0):
    for i, (pts, width) in enumerate(VESSELS):
        if scale != 1.0:
            pts = [(300 + (x - 300) * scale, 330 + (y - 330) * scale) for x, y in pts]
        flow(img, pts, t, "#ffd0b8", count=2, speed=0.8, size=max(1, int(width / 4)), phase=noise(i))


def heat_aura(img, t, heat):
    pulse = 0.85 + 0.15 * math.sin(t * 6)
    glow(img, 275, 430, 420, "#ff2a08", 1.0 * heat * pulse)
    glow(img, 275, 420, 300, "#ff8a18", 0.75 * heat * pulse)


def skull_profile(img, t, open_amount):
    """Head in profile; open_amount fades the skull bone away to show the brain."""
    head = [(120, 300), (190, 214), (300, 190), (412, 222), (490, 310), (504, 430), (466, 540), (424, 606),
            (420, 700), (440, 830), (256, 830), (250, 752), (150, 758), (116, 726), (122, 694), (94, 678),
            (104, 646), (86, 624), (110, 600), (46, 570), (92, 486), (90, 396)]
    volume(img, Shape().poly(spline(head, 6)), ["#1a1430", "#3a2a52", "#57406c", "#7c5a84", "#a88098"], 90)
    bone = Image.new("RGBA", img.size, (0, 0, 0, 0))
    cranium = [(64, 470), (78, 368), (152, 270), (264, 228), (386, 250), (464, 326), (494, 434), (478, 520),
               (430, 576), (352, 590), (300, 560), (236, 600), (158, 590), (118, 560), (126, 530), (74, 514)]
    volume(bone, Shape().poly(spline(cranium, 8)), BONE, 90)
    jaw = [(114, 604), (170, 620), (230, 660), (322, 610), (340, 640), (270, 724), (180, 744), (128, 728), (132, 690)]
    volume(bone, Shape().poly(spline(jaw, 6)), BONE, 30)
    d = ImageDraw.Draw(bone)
    d.ellipse([92, 486, 164, 552], fill=rgb("#161026"))
    for i in range(7):
        d.rectangle([122 + i * 14, 602 + i * 3, 133 + i * 14, 622 + i * 3], fill=rgb("#f4eee0"), outline=rgb("#4a445c"))
    d.line(spline([(250, 244), (290, 300), (270, 352), (318, 404), (302, 470), (340, 520)], 8, closed=False),
           fill=rgb("#6a6478"), width=2)
    if open_amount < 1:
        bone.putalpha(bone.getchannel("A").point(lambda v: int(v * (1 - open_amount))))
    if open_amount > 0:
        inner = lateral_brain()
        inner = inner.resize((int(W * 0.84), int(H * 0.84)), Image.NEAREST)
        brain = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        brain.paste(inner, (int(300 * 0.16), int(330 * 0.16)))
        brain.putalpha(brain.getchannel("A").point(lambda v: int(v * min(1, open_amount * 1.4))))
        img.alpha_composite(brain)
    img.alpha_composite(bone)


# ------------------------------------------------------------ neurons
NEURONS = [(128, 250, 36), (404, 232, 30), (290, 420, 46), (96, 560, 32), (440, 590, 38), (240, 730, 34),
           (492, 388, 22), (40, 380, 22), (382, 800, 26)]
AXONS = [(2, 0), (2, 1), (2, 3), (2, 4), (2, 5), (1, 6), (0, 7), (5, 8), (4, 8), (3, 5)]


def _axon(a, b, k):
    (x0, y0, _), (x1, y1, _) = NEURONS[a], NEURONS[b]
    mx, my = (x0 + x1) / 2 + (noise(k) - 0.5) * 120, (y0 + y1) / 2 + (noise(k + 5) - 0.5) * 100
    return spline([(x0, y0), ((x0 + mx) / 2, (y0 + my) / 2 + 18), (mx, my), ((x1 + mx) / 2, (y1 + my) / 2 - 14), (x1, y1)],
                  10, closed=False)


AXON_PATHS = [_axon(a, b, i * 9 + 2) for i, (a, b) in enumerate(AXONS)]


@lru_cache(maxsize=1)
def _neuron_base():
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for p in AXON_PATHS:
        d.line(p, fill=rgb("#2a1248"), width=13, joint="curve")
        d.line(p, fill=rgb("#7a3c9c"), width=7, joint="curve")
        for i in range(8, len(p) - 6, 7):     # myelin beads
            x, y = p[i]
            flat(img, Shape().oval(x, y, 9, 9), "#b878c8", 0.75)

    def dendrite(x, y, ang, length, width, depth, k):
        ex = x + math.cos(ang) * length
        ey = y + math.sin(ang) * length
        mid = ((x + ex) / 2 + (noise(k) - 0.5) * length * 0.5, (y + ey) / 2 + (noise(k + 1) - 0.5) * length * 0.5)
        d.line(spline([(x, y), mid, (ex, ey)], 8, closed=False), fill=rgb("#8c48a8"), width=max(1, int(width)), joint="curve")
        if depth:
            for j, turn in enumerate((-0.6, 0.55)):
                dendrite(ex, ey, ang + turn + (noise(k + 4 + j) - 0.5) * 0.5, length * 0.66, width * 0.6, depth - 1,
                         k * 3 + j + 1)

    for n, (x, y, r) in enumerate(NEURONS):
        for i in range(6):
            a = i / 6 * 2 * math.pi + noise(n + i) * 0.9
            dendrite(x + math.cos(a) * r * 0.7, y + math.sin(a) * r * 0.7, a, r * 1.2, r * 0.3, 2, n * 31 + i * 7)
        soma = [(x + math.cos(i / 9 * 2 * math.pi) * r * (0.85 + noise(n * 9 + i) * 0.4),
                 y + math.sin(i / 9 * 2 * math.pi) * r * (0.85 + noise(n * 9 + i) * 0.4)) for i in range(9)]
        volume(img, Shape().poly(spline(soma, 6)), ["#30104c", "#5e2480", "#9444ac", "#c874c8", "#f4b4e4"], r * 0.7)
        volume(img, Shape().oval(x + 4, y - 2, r * 0.36), ["#1c0a40", "#34207a", "#5646b4", "#8a80e0", "#c8c4ff"], r * 0.3)
    return img


def neurons(img, t, fires, chaos):
    """Signals run along the axons; as heat rises they misfire and cells dim."""
    img.alpha_composite(_neuron_base())
    for i, p in enumerate(AXON_PATHS):
        calm = 1 - chaos
        if calm > 0.1:
            x, y = point_on(p, (t * 0.55 + noise(i)) % 1.0)
            glow(img, x, y, 24, "#80e8ff", calm)
            ImageDraw.Draw(img).ellipse([x - 4, y - 4, x + 4, y + 4], fill=rgb("#eaffff"))
    d = ImageDraw.Draw(img)
    for n, at in enumerate(fires):
        age = t - at
        if 0 <= age < 0.45:
            for j in range(2 + int(chaos * 2)):
                p = AXON_PATHS[(n * 3 + j * 4) % len(AXON_PATHS)]
                head = int(clamp(age / 0.35) * (len(p) - 1))
                seg = p[max(0, head - 12):head + 1]
                if len(seg) > 1:
                    jag = [(x + (noise(int(t * 30) + k) - 0.5) * 16 * chaos,
                            y + (noise(int(t * 30) + k + 50) - 0.5) * 16 * chaos) for k, (x, y) in enumerate(seg)]
                    d.line(jag, fill=rgb("#fff2a0"), width=4)
                    glow(img, jag[-1][0], jag[-1][1], 34, "#ffd040", 0.9)
            x, y, r = NEURONS[(n * 2) % len(NEURONS)]
            glow(img, x, y, r * 2.6, "#ffe060", 0.9 * (1 - age / 0.45))
    for n, (x, y, r) in enumerate(NEURONS):     # injured cells go grey
        hurt = clamp((chaos - 0.45 - noise(n + 3) * 0.4) * 3)
        if hurt > 0:
            flat(img, Shape().oval(x, y, r * 1.05), "#2a2430", 0.7 * hurt * (0.8 + 0.2 * math.sin(t * 9 + n)))
