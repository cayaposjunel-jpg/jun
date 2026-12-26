"""51-60 s: the whole body at once, the message, and the hospital."""
import math

from PIL import ImageDraw

from engine import anatomy as A
from engine import font, hospital, medical
from engine.core import W, Cam, ease_out, glow, keys, pulse, rgb, shake, smooth, tint, vignette
from timeline import FINAL_HIT, FIRST_BEEP

START = 51.0


def body_view(t):
    u = t - START
    img = medical.background(t, "#04081a", "#0c1c42", "#060a1e")
    cam = Cam(*keys(u, [(0.0, (182, 256, 2.3)), (2.4, (180, 396, 0.80)), (5.4, (180, 392, 0.84))]), sy=396)
    beat = max(pulse((u * 1.1) % 1.0, 0.1, 0.08, 0.2), 0)
    A.silhouette(img, cam)
    A.skeleton(img, cam, alpha=0.55 + 0.45 * pulse(u, 2.3, 0.2, 0.8))
    lit = tuple(n for n, at in (("heart", 1.1), ("lungs", 1.7), ("liver", 2.8), ("spleen", 2.8)) if u >= at)
    A.organs(img, cam, 1.0, breath=math.sin(u * 2.8), beat=beat, lit=lit)
    # brain, lit first
    A.nerves(img, cam, t, alpha=0.28)
    if u >= 0.5:
        glow(img, *cam.p(180, 74), cam.s(58), "#4fd8ff", 0.55 + 0.45 * pulse(u, 0.5, 0.15, 0.6))
    for at, anchor, pos, name in ((0.5, (196, 68), (308, 214), "BRAIN"), (1.1, (206, 262), (312, 320), "HEART"),
                                  (1.7, (150, 228), (48, 262), "LUNGS"), (2.3, (146, 484), (62, 500), "SKELETON"),
                                  (2.8, (152, 318), (52, 366), "ORGANS")):
        if u >= max(at, 2.0):   # once the camera has pulled back
            font.label(img, cam.p(*anchor), pos, name, u - max(at, 2.0) - (at - 0.5) * 0.12, scale=2)
    return img


def render(t):
    u = t - START
    if t < FINAL_HIT:
        img = body_view(t)
        for a, b, lines in ((0.25, 2.85, ["A CAR ACCIDENT CAN", "DAMAGE MORE THAN JUST", "YOUR *BONES.*"]),
                            (3.0, 5.4, ["*INTERNAL INJURIES* CAN", "BE INVISIBLE FROM", "THE OUTSIDE."])):
            font.caption(img, lines, 50, u - a, hold=b - a)
    else:
        v = t - FINAL_HIT
        img = hospital.exterior(t, ease_out(v / 2.2))
        d = ImageDraw.Draw(img)
        d.rectangle([14, 14, W - 14, 128], fill=(8, 10, 24, 255), outline=rgb("#ffd23f"), width=2)
        for i, (words, colour) in enumerate((("ALWAYS SEEK", "#ffffff"), ("IMMEDIATE MEDICAL", "#ffd23f"),
                                             ("ATTENTION AFTER A", "#ffffff"), ("SERIOUS COLLISION.", "#ffffff"))):
            k = ease_out((v - i * 0.12) / 0.3)
            if k > 0:
                font.text(img, W / 2 + (1 - k) * 30, 24 + i * 25, words, colour, 3, alpha=k)
        medical.ecg(img, 20, 606, 320, t, 1.0, FIRST_BEEP, amp=20)
        img = shake(img, t, 5 * pulse(t, FINAL_HIT, 0.02, 0.4))

    vignette(img, 0.4)
    tint(img, "#ffffff", 0.9 * max(0, 1 - abs(t - FINAL_HIT) / 0.14))
    tint(img, "#000000", 1 - smooth(0.0, 0.3, u))
    tint(img, "#000000", smooth(59.55, 60.0, t))
    return img
