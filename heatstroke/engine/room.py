"""The emergency room: monitor, drip, fan, three clinicians and a cold-water bath."""
import math
from functools import lru_cache

from PIL import Image, ImageDraw

import timeline

from .core import H, W, Shape, clamp, flat, glow, gradient, lerp, noise, rgb, smooth, spline, volume
from .font import text
from .medical import ecg
from .people import HAIR, SHIRT, SKIN

SCRUB_A = ["#06282c", "#0b4a4e", "#107174", "#1a9a98", "#43c4bb"]
SCRUB_B = ["#0c1440", "#18266c", "#273c9c", "#3f5cc8", "#7490ec"]
GLOVE = ["#0e2460", "#1c46a4", "#3170dc", "#58a0f8", "#a8d4ff"]
STEEL = ["#1b1f2b", "#3b4254", "#687288", "#9aa5bb", "#d3dbea"]
TUB = ["#40485c", "#747e96", "#a8b2c8", "#d4dcea", "#f6f9ff"]
WHITE = ["#6a7084", "#a0a8bc", "#ccd2e0", "#e8ecf4", "#ffffff"]

WATER_Y = 660


@lru_cache(maxsize=1)
def _wall():
    img = gradient(W, H, [(0, "#0e2a36"), (0.35, "#245060"), (0.7, "#1c3c4a"), (0.705, "#2a2c38"), (1, "#101018")], step=6)
    d = ImageDraw.Draw(img)
    for x in range(0, W, 60):
        d.line([x, 0, x, 676], fill=rgb("#16343f"), width=2)
    for y in range(20, 676, 60):
        d.line([0, y, W, y], fill=rgb("#16343f"), width=2)
    for i in range(-6, 7):     # floor tiles in perspective
        d.line([270 + i * 60, 677, 270 + i * 190, 960], fill=rgb("#3a3c4c"), width=2)
    for y in (700, 740, 800, 880):
        d.line([0, y, W, y], fill=rgb("#3a3c4c"), width=2)
    # cabinet of supplies
    d.rectangle([388, 300, 530, 470], fill=rgb("#c8d4e0"), outline=rgb("#4a5a6c"), width=4)
    d.line([459, 300, 459, 470], fill=rgb("#4a5a6c"), width=3)
    d.rectangle([428, 328, 440, 364], fill=rgb("#d22f36"))
    d.rectangle([416, 340, 452, 352], fill=rgb("#d22f36"))
    for x in (478, 496, 512):
        d.rectangle([x - 6, 420, x + 6, 458], fill=rgb("#5aa8d8"), outline=rgb("#2a4a6c"))
    return img


def lamp(img, t):
    d = ImageDraw.Draw(img)
    x = 330 + 14 * math.sin(t * 0.8)
    d.line([(x, -10), (x, 62)], fill=rgb("#687288"), width=12)
    cone = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(cone).polygon([(x - 70, 98), (x + 70, 98), (x + 230, 660), (x - 250, 660)], fill=(210, 240, 255, 26))
    img.alpha_composite(cone)
    volume(img, Shape().oval(x, 82, 92, 34), STEEL, 30)
    for k in (-2, -1, 0, 1, 2):
        glow(img, x + k * 30, 98, 26, "#e8f8ff", 0.9)
        ImageDraw.Draw(img).ellipse([x + k * 30 - 8, 92, x + k * 30 + 8, 104], fill=rgb("#ffffff"))


def monitor(img, t):
    d = ImageDraw.Draw(img)
    x, y = 22, 172
    d.rectangle([x, y, x + 268, y + 208], fill=rgb("#2a3040"), outline=rgb("#8a94ac"), width=4)
    d.rectangle([x + 10, y + 10, x + 258, y + 186], fill=rgb("#041410"))
    for gx in range(x + 10, x + 258, 24):
        d.line([gx, y + 10, gx, y + 186], fill=rgb("#0c3028"))
    for gy in range(y + 10, y + 186, 22):
        d.line([x + 10, gy, x + 258, gy], fill=rgb("#0c3028"))
    phase, length = timeline.beat_phase(t)
    ecg(img, x + 14, y + 74, 236, t, 1.0 / length, t - phase, amp=42)
    pts = [(x + 14 + i, y + 112 - 9 * math.sin((i / 46.0 - t * 1.6) * 2 * math.pi)) for i in range(236)]
    d = ImageDraw.Draw(img)
    d.line(pts, fill=rgb("#4ac8ff"), width=2)
    text(img, x + 22, y + 130, "HR", "#4dff9a", 2, anchor="l", outline=None)
    text(img, x + 22, y + 150, f"{timeline.bpm(t):.0f}", "#4dff9a", 4, anchor="l", outline=None)
    text(img, x + 134, y + 130, "TEMP", "#ffb040", 2, anchor="l", outline=None)
    text(img, x + 134, y + 150, f"{timeline.temperature(t):.1f}", "#ffb040", 4, anchor="l", outline=None)
    if phase < 0.14:
        d.ellipse([x + 236, y + 192, x + 248, y + 204], fill=rgb("#ff5040"))
        glow(img, x + 242, y + 198, 18, "#ff3020", 0.9)


def drip(img, t):
    d = ImageDraw.Draw(img)
    d.line([(352, 190), (352, 700)], fill=rgb("#9aa5bb"), width=7)
    d.line([(318, 194), (386, 194)], fill=rgb("#9aa5bb"), width=6)
    bag = spline([(300, 204), (336, 204), (340, 262), (318, 280), (296, 262)], 5)
    flat(img, Shape().poly(bag), "#cfeaff", 0.75)
    d = ImageDraw.Draw(img)
    d.line(bag + [bag[0]], fill=rgb("#e8f6ff"), width=3)
    flat(img, Shape().poly([(300, 232), (338, 232), (338, 260), (318, 276), (298, 260)]), "#6fc0f8", 0.6)
    d = ImageDraw.Draw(img)
    d.rectangle([311, 280, 325, 306], outline=rgb("#e8f6ff"), width=2)
    for k in range(2):
        u = (t * 1.3 + k / 2) % 1.0
        d.ellipse([315, 282 + u * 18, 321, 290 + u * 18], fill=rgb("#a8e0ff"))
    d.line(spline([(318, 306), (312, 420), (282, 520), (250, 612)], 12, closed=False), fill=rgb("#bfe4ff"), width=3)


def fan(img, t):
    d = ImageDraw.Draw(img)
    d.line([(498, 560), (498, 720)], fill=rgb("#687288"), width=10)
    d.ellipse([464, 712, 532, 730], fill=rgb("#3b4254"))
    cx, cy, r = 488, 540, 50
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=rgb("#1b2630"), outline=rgb("#9aa5bb"), width=4)
    for k in range(3):
        a = t * 17 + k * 2.094
        flat(img, Shape().poly([(cx, cy), (cx + math.cos(a) * r * 0.85, cy + math.sin(a) * r * 0.85),
                                (cx + math.cos(a + 0.8) * r * 0.85, cy + math.sin(a + 0.8) * r * 0.85)]), "#8fd8e8", 0.7)
    d = ImageDraw.Draw(img)
    d.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], fill=rgb("#d3dbea"))
    for k in range(9):     # moving air
        u = (t * 1.8 + noise(k)) % 1.0
        x, y = cx - 50 - u * 150, cy - 40 + noise(k + 3) * 80 + u * 50
        d.line([x, y, x - 22, y + 5], fill=rgb("#cff4ff", int(200 * (1 - u))), width=2)


def clinician(img, x, y, scrubs, t, left_hand, right_hand, seed=0, face=1):
    """Waist-up figure; hands are given in screen coordinates and the arms follow."""
    y += 4 * math.sin(t * 3 + seed)
    body = spline([(x - 52, y - 58), (x - 20, y - 74), (x + 20, y - 74), (x + 52, y - 58), (x + 58, y + 40),
                   (x + 50, y + 180), (x - 50, y + 180), (x - 58, y + 40)], 6)
    volume(img, Shape().poly(body), scrubs, 34)
    d = ImageDraw.Draw(img)
    d.line([(x - 16, y - 72), (x, y - 46), (x + 16, y - 72)], fill=rgb(scrubs[0]), width=5)
    d.rectangle([x + 16, y - 36, x + 34, y - 18], fill=rgb("#ffffff"), outline=rgb("#8a94ac"))
    d.arc([x - 30, y - 72, x + 30, y + 8], 10, 170, fill=rgb("#14141c"), width=4)     # stethoscope
    d.ellipse([x + 20, y - 8, x + 34, y + 6], fill=rgb("#c8d0e0"), outline=rgb("#14141c"))
    hx, hy = x + 5 * face, y - 108
    volume(img, Shape().oval(hx, hy, 32, 36), SKIN, 24)
    volume(img, Shape().oval(hx, hy - 24, 35, 19), scrubs, 14)
    d = ImageDraw.Draw(img)
    mask = [(hx - 27, hy + 4), (hx + 27, hy + 4), (hx + 20, hy + 28), (hx, hy + 36), (hx - 20, hy + 28)]
    d.polygon(mask, fill=rgb("#bfe4f0"), outline=rgb("#5a8ca8"))
    for k in (12, 19, 26):
        d.line([(hx - 20, hy + k), (hx + 20, hy + k)], fill=rgb("#8ac0d8"), width=2)
    blink = (t + seed * 0.7) % 3.1 < 0.12
    for side in (-1, 1):
        ex = hx + side * 12 + 3 * face
        d.line([(ex - 7, hy - 10), (ex + 7, hy - 9)], fill=rgb(HAIR[1]), width=3)
        if blink:
            d.line([(ex - 4, hy - 2), (ex + 4, hy - 2)], fill=rgb("#180c10"), width=2)
        else:
            d.ellipse([ex - 3, hy - 5, ex + 3, hy + 2], fill=rgb("#180c10"))
    for side, hand in ((-1, left_hand), (1, right_hand)):
        shoulder = (x + side * 46, y - 46)
        elbow = ((shoulder[0] + hand[0]) / 2 + side * 26, (shoulder[1] + hand[1]) / 2 + 22)
        volume(img, Shape().line([shoulder, elbow], 30), scrubs, 13)
        volume(img, Shape().line([elbow, hand], 19), SKIN, 9)
        volume(img, Shape().oval(hand[0], hand[1], 15, 13), GLOVE, 9)


def patient_head(img, t):
    breath = math.sin(t * 4.2) * 2
    volume(img, Shape().oval(92, 640, 56, 22), WHITE, 16)     # head support
    volume(img, Shape().line([(122, 626 + breath), (160, 660)], 34), SKIN, 14, outline=False)
    hx, hy = 100, 602 + breath
    volume(img, Shape().oval(hx, hy, 40, 38), SKIN, 30)
    volume(img, Shape().oval(hx - 12, hy - 14, 40, 30).cut_poly(
        [(hx - 14, hy + 26), (hx - 4, hy - 12), (hx + 42, hy - 16), (hx + 42, hy + 30)]), HAIR, 14)
    d = ImageDraw.Draw(img)
    for dx in (6, 26):
        d.arc([hx + dx - 7, hy - 8, hx + dx + 7, hy + 2], 10, 170, fill=rgb("#22101a"), width=3)
    gape = 3 + 3 * (0.5 + 0.5 * math.sin(t * 4.2))
    d.ellipse([hx + 9, hy + 15, hx + 27, hy + 16 + gape], fill=rgb("#4a1018"))
    flat(img, Shape().oval(hx + 30, hy + 9, 10, 7), "#e8432e", 0.45 * clamp((timeline.temperature(t) - 39) / 3))
    flat(img, Shape().oval(hx + 2, hy - 30, 30, 9), "#f4fbff", 0.85)     # cold towel
    for k in range(3):
        d = ImageDraw.Draw(img)
        d.line([(hx - 20 + k * 18, hy - 36), (hx - 16 + k * 18, hy - 24)], fill=rgb("#a8d8f0"), width=2)


def patient_body(img, t):
    breath = math.sin(t * 4.2) * 3
    torso = spline([(140, 648), (200, 636 + breath), (286, 668), (330, 690), (320, 752), (240, 762), (160, 748),
                    (132, 700)], 6)
    volume(img, Shape().poly(torso), SHIRT, 40)
    for knee, foot in (((386, 640), (466, 700)), ((408, 672), (486, 726))):
        volume(img, Shape().line([(312, 720), knee], 44), ["#171226", "#2a2240", "#3f3560", "#5a4c80", "#7c6ca6"], 20)
        volume(img, Shape().line([knee, foot], 34), SKIN, 15)
        volume(img, Shape().oval(foot[0] + 6, foot[1] + 6, 20, 13), SKIN, 10)
    volume(img, Shape().line([(186, 664), (246, 710), (320, 686)], 26), SKIN, 12)


def pouring(t):
    """0..1 how far through a pour we are, or None."""
    for at in timeline.POURS:
        if at <= t < at + timeline.POUR_SECONDS:
            return (t - at) / timeline.POUR_SECONDS
    return None


def water(img, t):
    """Ice water drawn over whatever sits in the tub."""
    d = ImageDraw.Draw(img)
    surface = [(x, WATER_Y + 4 * math.sin(x / 26.0 + t * 4.4) + 2 * math.sin(x / 11.0 - t * 6)) for x in range(46, 500, 8)]
    flat(img, Shape().poly(surface + [(490, 786), (452, 816), (92, 816), (54, 786)]), "#3aa8e0", 0.44)
    d = ImageDraw.Draw(img)
    d.line(surface, fill=rgb("#d8f6ff"), width=4)
    for i in range(17):     # floating ice
        x = 150 + noise(i) * 320 + math.sin(t * 0.9 + i) * 9
        y = WATER_Y + 2 + noise(i + 7) * 46 + math.sin(t * 2.6 + i * 2) * 5
        s = 9 + noise(i + 3) * 9
        a = math.sin(t * 1.4 + i) * 0.35 + noise(i + 11)
        cube = [(x + math.cos(a + k * math.pi / 2) * s, y + math.sin(a + k * math.pi / 2) * s * 0.8) for k in range(4)]
        flat(img, Shape().poly(cube), "#e8fbff", 0.82)
        d = ImageDraw.Draw(img)
        d.line(cube + [cube[0]], fill=rgb("#ffffff"), width=2)
        d.line([cube[2], (x, y), cube[0]], fill=rgb("#a8dcf0"), width=1)
    for i in range(30):
        u = (t * 0.5 + noise(i)) % 1.0
        x = 70 + noise(i + 30) * 390
        y = 810 - u * 140
        d.ellipse([x, y, x + 4, y + 4], outline=rgb("#cff2ff", int(230 * (1 - u))))


def tub_front(img):
    d = ImageDraw.Draw(img)
    wall = [(40, 658), (54, 790), (92, 822), (452, 822), (490, 790), (504, 658)]
    flat(img, Shape().poly([(46, 728), (54, 790), (92, 822), (452, 822), (490, 790), (498, 728)]), "#b8c8e0", 0.6)
    d = ImageDraw.Draw(img)
    d.line(wall, fill=rgb(TUB[3]), width=12, joint="curve")
    d.line([(46, 728), (498, 728)], fill=rgb(TUB[2]), width=4)
    volume(img, Shape().line([(28, 660), (60, 660)], 16), TUB, 8)
    volume(img, Shape().line([(484, 660), (516, 660)], 16), TUB, 8)
    text(img, 272, 764, "ICE WATER", "#10385c", 3, outline=None)
    for x in (96, 448):
        d.line([(x, 822), (x, 846)], fill=rgb(STEEL[3]), width=10)
        d.ellipse([x - 13, 838, x + 13, 862], fill=rgb("#14141c"), outline=rgb(STEEL[3]), width=3)


def stream(img, t, u, mouth, land):
    """Water falling from a jug, with splash and ripples where it lands."""
    d = ImageDraw.Draw(img)
    if 0.08 < u < 0.92:
        pts = []
        for i in range(21):
            k = i / 20
            x = lerp(mouth[0], land[0], k) + math.sin(k * 12 - t * 30) * 3
            y = lerp(mouth[1], land[1], k * k * 0.75 + k * 0.25)
            pts.append((x, y))
        d.line(pts, fill=rgb("#7fd0f8"), width=15, joint="curve")
        d.line(pts, fill=rgb("#e8fbff"), width=6, joint="curve")
    for i in range(44):
        life = (t * 2.3 + noise(i)) % 1.0
        if u < 0.12 or u > 0.96:
            break
        vx = (noise(i + 5) - 0.5) * 190
        vy = 80 + noise(i + 9) * 170
        x = land[0] + vx * life
        y = land[1] - vy * life + 260 * life * life
        s = 4 * (1 - life) + 1
        d.ellipse([x - s, y - s, x + s, y + s], fill=rgb("#d8f6ff", int(255 * (1 - life * 0.6))))
    for k in range(3):
        life = (t * 1.6 + k / 3) % 1.0
        r = 14 + life * 80
        d.ellipse([land[0] - r, land[1] - r * 0.22, land[0] + r, land[1] + r * 0.22],
                  outline=rgb("#eafcff", int(230 * (1 - life))), width=3)


def scene(t):
    """The whole room at time t."""
    img = _wall().copy()
    lamp(img, t)
    monitor(img, t)
    fan(img, t)
    age = t - timeline.S5_ER
    u = pouring(t)
    tilt = 0.0 if u is None else smooth(0.0, 0.18, u) * (1 - smooth(0.82, 1.0, u))
    # clinician at the monitor, tapping a control
    tap = 6 * max(0.0, math.sin(t * 5))
    clinician(img, 232, 500, SCRUB_B, t, (176, 374 + tap), (262, 560), seed=2, face=-1)
    drip(img, t)
    # clinician pouring; rolls in with the cart as the scene opens
    roll = 190 * (1 - smooth(0.0, 1.4, age))
    jx, jy = 372 + roll - 34 * tilt, 548 - 40 * tilt
    clinician(img, 420 + roll, 540, SCRUB_A, t, (jx - 6, jy + 8), (jx + 46, jy - 4), seed=5, face=-1)
    # clinician supporting the head, behind the left end of the bath
    clinician(img, 70, 520, SCRUB_A, t, (58, 624), (118, 640), seed=9)
    d = ImageDraw.Draw(img)
    volume(img, Shape().poly([(40, 646), (504, 646), (488, 800), (452, 822), (92, 822), (56, 800)]), STEEL, 30)
    patient_body(img, t)
    patient_head(img, t)
    water(img, t)
    d = ImageDraw.Draw(img)
    for k, (x, y) in enumerate(((180, 650), (214, 646))):     # monitoring leads
        d.line(spline([(x, y), (x + 6, 560 - k * 14), (150 - k * 20, 450), (130 - k * 18, 380)], 14, closed=False),
               fill=rgb("#14141c" if k else "#c83040"), width=3)
        d.ellipse([x - 7, y - 6, x + 7, y + 6], fill=rgb("#ffffff"), outline=rgb("#c83040"), width=3)
    tub_front(img)
    # the jug
    a = -1.0 * tilt
    jug = [(-26, -30), (26, -30), (30, 30), (-30, 30)]
    rot = lambda p: (jx + 20 + p[0] * math.cos(a) - p[1] * math.sin(a), jy + p[0] * math.sin(a) + p[1] * math.cos(a))
    volume(img, Shape().poly([rot(p) for p in jug]), WHITE, 20)
    flat(img, Shape().poly([rot(p) for p in ((-27, -4), (27, -4), (28, 26), (-28, 26))]), "#4ab8f0", 0.65)
    for hand in ((jx - 6, jy + 8), (jx + 46, jy - 4)):
        volume(img, Shape().oval(hand[0], hand[1], 13, 12), GLOVE, 8)
    if u is not None:
        stream(img, t, u, rot((-28, -30)), (262, WATER_Y + 6))
    return img
