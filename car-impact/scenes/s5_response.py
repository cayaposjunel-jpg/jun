"""40-51 s: help arrives, the checks begin, and on to the emergency room."""
import math

from PIL import Image, ImageDraw

from engine import anatomy as A
from engine import characters as ch
from engine import city, font, hospital, medical
from engine.core import (H, W, Cam, Shape, ease_out, flat, glow, layer, paste, rect, rgb, smooth, tint, vignette,
                         volume)
from timeline import AMBULANCE_STOPS, DOORS_CLOSE, ER_OPEN, HR_STREET, MASK_ON, MONITOR_START

START = 40.0
BODY_X, BODY_Y = 104, 488


def _victim(img, t):
    flat(img, Shape().oval(BODY_X, 502, 84, 6), rgb("#05050f", 110))
    spr = ch.person_front(arms=(-0.5, -0.45, 0.45, 0.4), legs=(-0.17, -0.02, 0.16, 0.06), mood="closed")
    spr = spr.rotate(-90, resample=Image.NEAREST, center=(100, 100))
    paste(img, spr, BODY_X - 100, BODY_Y - 100)
    if t >= MASK_ON:   # neck collar, mask and oxygen cylinder
        neck = BODY_X + 52
        volume(img, Shape().line([(neck, BODY_Y - 8), (neck, BODY_Y + 8)], 8),
               ["#5a6070", "#aab2c4", "#dfe5f0", "#ffffff"], 4)
        volume(img, Shape().oval(BODY_X + 68, BODY_Y - 7, 7, 6), ["#1d4a5c", "#4fa5c0", "#a6e4f2", "#e8fdff"], 4)
        ImageDraw.Draw(img).line([(BODY_X + 70, BODY_Y - 11), (BODY_X + 92, BODY_Y - 24), (BODY_X + 98, BODY_Y - 6)],
                                 fill=rgb("#bfeaf5"), width=2)
        volume(img, Shape().line([(BODY_X + 92, BODY_Y - 4), (BODY_X + 116, BODY_Y - 4)], 13),
               ["#0d3a20", "#17663a", "#28985a", "#5ccc8a"], 6)


def street(t, flash=True):
    u = t - START
    img = city.side_base().copy()
    d = ImageDraw.Draw(img)
    d.line([(318, 424), (318, 300)], fill=rgb("#14122a"), width=4)
    city.traffic_light(img, 318, 262, "red")
    for x, tone, face in ((34, ch.MEDIC, 1), (312, ch.CAR_RED, -1)):
        w = ch.person_side(0.0, hoodie=tone)
        w = w.resize((72, 102), Image.NEAREST)
        if face < 0:
            w = w.transpose(Image.FLIP_LEFT_RIGHT)
        paste(img, w, x - 36, 424 - 96)

    stop = AMBULANCE_STOPS - START
    ax = -280 + 282 * ease_out(u / stop)
    paste(img, ch.ambulance_side(t), ax, 322)
    paste(img, ch.car_side(angle=-180 / 22.0, damage=1.0, lights=True, hazard=int(t * 2.4) % 2 == 0, driver=False),
          177, 386)

    come = smooth(stop + 0.1, stop + 1.3, u)
    kneel = smooth(stop + 1.3, stop + 1.8, u)
    if come > 0:
        for i, (goal, delay) in enumerate(((132, 0.0), (44, 0.18))):
            k = smooth(stop + 0.1 + delay, stop + 1.3 + delay, u)
            x = -60 + (goal + 60) * k
            medic = ch.paramedic(kneel=kneel, walk=(t * 2.2 + i * 0.5) % 1 if k < 1 else 0.0, facing=1,
                                 hands=(math.sin(t * 5 + i) * 0.18 * kneel, math.sin(t * 4 + i) * 0.14 * kneel),
                                 bag=True)
            paste(img, medic, x - 60, 482 - 140 + 4 * i)
    _victim(img, t)
    if flash and u > 0.6:
        col = "#ff2030" if int(t * 4) % 2 else "#2a6cff"
        flat(img, Shape().poly([(0, 0), (W, 0), (W, H), (0, H)]), rgb(col, 14))
        glow(img, 0 if int(t * 4) % 2 else W, 330, 190, col, 0.22)
    return img


def split(t):
    """Top: close on the patient. Bottom: what the team is checking."""
    scene = street(t)
    top = scene.crop((34, 372, 214, 532)).resize((360, 320), Image.NEAREST)
    img = medical.background(t)
    img.paste(top, (0, 0))
    low = medical.background(t).crop((0, 320, W, H))
    cam = Cam(186, 258, 2.0, sy=128)
    A.silhouette(low, cam)
    A.skeleton(low, cam, alpha=0.3)
    beat = max(0.0, 1 - ((t * 1.9) % 1.0) * 4)
    A.organs(low, cam, 1.0, breath=math.sin(t * 3.2), beat=beat, lit=("heart", "lungs"))
    glow(low, *cam.p(224, 312), 34, "#ff1830", 0.55 + 0.45 * math.sin(t * 7))
    rect(low, 0, 244, W, 320, "#040a14")
    medical.ecg(low, 10, 292, 230, t, HR_STREET / 60, MONITOR_START, amp=30)
    font.text(low, 300, 254, f"HR {HR_STREET}", "#4dff9a", 2)
    font.text(low, 300, 276, "SPO2 91", "#7fe7ff", 2)
    font.label(low, cam.p(160, 220), (42, 40), "LUNGS", t - START - 4.3, scale=2)
    font.label(low, cam.p(200, 262), (318, 56), "HEART", t - START - 4.5, scale=2)
    font.label(low, cam.p(226, 314), (312, 210), "POSSIBLE BLEEDING", t - START - 5.0, "#ff8a6a", 1)
    img.paste(low, (0, 320))
    rect(img, 0, 317, W, 323, "#ffd23f")
    return img


def loading(t):
    u = t - START
    img = city.side_base().copy()
    closed = smooth(DOORS_CLOSE - START - 0.35, DOORS_CLOSE - START, u)
    drive = smooth(DOORS_CLOSE - START + 0.05, DOORS_CLOSE - START + 0.5, u) ** 2
    ax = 112 + 320 * drive
    amb = ch.ambulance_side(t, doors=1 - closed)
    big = amb.resize((390, 225), Image.NEAREST)
    bx = int(ax)
    paste(img, big, bx, 500 - 210)
    roll = smooth(7.55, 8.42, u)
    if u < DOORS_CLOSE - START - 0.3:
        over = layer()
        sx = 20 + 270 * roll   # ends fully hidden inside the ambulance
        ch.stretcher(over, sx, 428 - 6 * roll, w=112)
        medic = ch.paramedic(walk=(t * 2.0) % 1 if roll < 1 else 0, facing=1, bag=False, hands=(0.3, 0.2))
        paste(over, medic, sx - 118, 348)
        limit = bx + 62
        ImageDraw.Draw(over).rectangle([limit, 0, W, H], fill=(0, 0, 0, 0))
        img.alpha_composite(over)
    col = "#ff2030" if int(t * 4) % 2 else "#2a6cff"
    flat(img, Shape().poly([(0, 0), (W, 0), (W, H), (0, H)]), rgb(col, 24))
    return img


def render(t):
    u = t - START
    if u < 4.0:
        img = street(t)
    elif t < START + 7.5:
        img = split(t)
    elif t < ER_OPEN:
        img = loading(t)
    else:
        v = t - ER_OPEN
        img = hospital.emergency_room(t, smooth(0.05, 0.6, v), smooth(0.3, 1.6, v))

    for a, b, lines, y in ((0.35, 3.9, ["*CALL* EMERGENCY SERVICES.", "DON'T MOVE THEM", "UNLESS IN DANGER."], 46),
                           (4.3, 7.4, ["*BREATHING* AND", "*BLEEDING* COME FIRST"], 290),
                           (7.6, 9.25, ["GET THEM TO", "*HOSPITAL* FAST"], 46),
                           (9.6, 11.2, ["SCANS CAN FIND", "*HIDDEN* INJURIES"], 62)):
        font.caption(img, lines, y, u - a, hold=b - a)

    vignette(img, 0.4)
    tint(img, "#000000", 1 - smooth(0.0, 0.35, u))
    for cut in (START + 4.0, START + 7.5, ER_OPEN):
        tint(img, "#ffffff", 0.8 * max(0, 1 - abs(t - cut) / 0.13))
    return img
