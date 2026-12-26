"""8-18 s: the force travels through the skeleton."""
from functools import lru_cache

from PIL import Image, ImageDraw

from engine import anatomy as A
from engine import font, medical
from engine.core import (H, W, Cam, Shape, ease_out, glow, keys, noise, pulse, rgb, shake, smooth, tint, vignette,
                         volume)
from timeline import FRACTURE

START = 8.0

CAMERA = [(0.0, (180, 392, 0.73)), (2.6, (180, 392, 0.77)), (3.7, (196, 612, 2.3)), (5.9, (198, 618, 2.45)),
          (6.7, (192, 404, 2.5)), (7.8, (192, 402, 2.6)), (8.7, (184, 250, 2.15)), (10.0, (182, 252, 2.25))]


def _hurt(u):
    out = []
    for name, at in (("tibia", 1.7), ("pelvis", 2.05), ("ribs", 2.4), ("spine", 2.6)):
        if u >= at:
            out.append(name)
    if 3.4 <= u < 6.0:
        return ("tibia",)
    if 6.0 <= u < 8.1:
        return ("pelvis",)
    if u >= 8.1:
        return ("ribs", "spine")
    return tuple(out)


def _crack(img, cam, k):
    """Jagged break across the right shin (the side the bumper hit)."""
    pts = [(191, 633), (197, 628), (200, 636), (204, 630), (208, 637), (213, 631)]
    n = max(2, int(len(pts) * k + 0.999))
    q = cam.pts(pts[:n])
    d = ImageDraw.Draw(img)
    glow(img, *cam.p(202, 633), cam.s(26), "#ff3020", 0.75)
    d.line(q, fill=rgb("#1a0208"), width=max(3, int(cam.s(3.4))))
    d.line(q, fill=rgb("#fff1b0"), width=1)


@lru_cache(maxsize=24)
def _inset(step):
    """Magnified bone with a fracture line growing across it. step 0..20."""
    k = step / 20
    size = 132
    img = Image.new("RGBA", (size, size), rgb("#0a1230"))
    bone = Shape().poly([(30, -20), (104, -20), (99, 40), (97, 92), (108, 152), (26, 152), (35, 92), (35, 40)])
    volume(img, bone, A.BONE, 22)
    volume(img, Shape().poly([(58, -20), (76, -20), (73, 152), (59, 152)]),
           ["#6a3a18", "#a8662a", "#d8953e", "#f2c062"], 9, outline=False)
    for i in range(130):
        x, y = 38 + noise(i) * 58, noise(i + 40) * size
        if not 59 < x < 74:
            ImageDraw.Draw(img).point((x, y), fill=rgb("#8b8793"))
    zig = [(36, 76), (50, 66), (57, 78), (66, 62), (73, 73), (81, 60), (96, 68)]
    n = 1 + int((len(zig) - 1) * k + 0.5)
    d = ImageDraw.Draw(img)
    if n > 1:
        d.line(zig[:n], fill=rgb("#2a0408"), width=1 + int(4 * k))
        d.line([(x, y + 2 + 2 * k) for x, y in zig[:n]], fill=rgb("#ff5a3c"), width=1)
    if k > 0.7:
        d.line([(66, 62), (60, 48)], fill=rgb("#2a0408"), width=2)
        d.line([(73, 73), (79, 90)], fill=rgb("#2a0408"), width=2)
        glow(img, 66, 70, 34, "#ff3020", 0.5)
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).ellipse([0, 0, size - 1, size - 1], fill=255)
    img.putalpha(mask)
    ImageDraw.Draw(img).ellipse([1, 1, size - 2, size - 2], outline=rgb("#ffd23f"), width=3)
    return img


def render(t):
    u = t - START
    img = medical.background(t)
    cam = Cam(*keys(u, CAMERA), sy=362)

    A.silhouette(img, cam, smooth(0.0, 0.5, u))
    wipe = smooth(0.25, 1.35, u)
    if wipe < 1:
        over = Image.new("RGBA", img.size, (0, 0, 0, 0))
        A.skeleton(over, cam)
        cut = int(wipe * H)
        if cut:
            img.alpha_composite(over.crop((0, 0, W, cut)), (0, 0))
        d = ImageDraw.Draw(img)
        d.rectangle([0, cut - 2, W, cut], fill=rgb("#aef2ff"))
        glow(img, 180, cut, 150, "#2a9ae0", 0.6)
    else:
        A.skeleton(img, cam, hurt=_hurt(u))

    # force rippling up from the point of contact
    if 1.5 <= u < 3.2:
        d = ImageDraw.Draw(img)
        for i in range(4):
            age = u - 1.5 - i * 0.22
            if 0 < age < 1.3:
                x, y = cam.p(216, 610)
                r = cam.s(20 + age * 330)
                col = (255, 120, 80, int(230 * (1 - age / 1.3)))
                d.arc([x - r, y - r, x + r, y + r], 195, 345, fill=col, width=3)
        ax, ay = cam.p(300, 610)
        medical.arrow(img, (ax, ay), (cam.p(232, 610)[0], ay), "#ff5a3c", 7, 14)
        font.text(img, ax - 6, ay - 26, "IMPACT", "#ff8a6a", 2)

    at = FRACTURE - START
    if at - 0.3 <= u < 6.2:
        _crack(img, cam, smooth(at - 0.3, at + 0.15, u))
    if at <= u < 6.1:
        k = ease_out((u - at) / 0.35)
        inset = _inset(int(20 * smooth(at + 0.05, at + 0.7, u)))
        side = max(1, int(132 * k))
        x, y = 80, 468
        d = ImageDraw.Draw(img)
        d.line([cam.p(196, 634), (x + 44, y - 44)], fill=rgb("#ffd23f"), width=2)
        img.alpha_composite(inset.resize((side, side), Image.NEAREST), (x - side // 2, y - side // 2))
        font.text(img, x, y + 74, "POSSIBLE FRACTURE", "#ffd23f", 1)

    # anatomy labels, each while its part is on screen
    tags = [(1.0, 2.7, (180, 70), (66, 130), "SKULL"), (1.2, 2.7, (228, 252), (312, 236), "RIB CAGE"),
            (1.4, 2.7, (180, 318), (56, 306), "SPINE"), (1.6, 2.7, (218, 380), (312, 360), "PELVIS"),
            (1.8, 2.7, (204, 470), (60, 450), "FEMUR"),
            (3.9, 6.0, (201, 612), (64, 300), "TIBIA"), (4.1, 6.0, (212, 640), (312, 410), "FIBULA"),
            (4.3, 6.0, (204, 562), (300, 232), "KNEE LIGAMENTS"),
            (6.8, 8.1, (222, 372), (300, 240), "PELVIS"), (7.0, 8.1, (207, 424), (306, 470), "HIP JOINT"),
            (8.8, 10.0, (226, 232), (302, 176), "RIBS"), (9.0, 10.0, (180, 318), (64, 440), "SPINE")]
    for a, b, anchor, pos, name in tags:
        if a <= u < b:
            font.label(img, cam.p(*anchor), pos, name, u - a, scale=2 if len(name) < 10 else 1)

    for a, b, lines in ((0.5, 3.1, ["A COLLISION SENDS", "*FORCE* THROUGH THE BODY"]),
                        (3.5, 5.95, ["THE BUMPER OFTEN", "HITS THE *LEGS* FIRST"]),
                        (6.35, 8.15, ["A BROKEN *PELVIS* CAN", "CAUSE HEAVY BLEEDING"]),
                        (8.4, 10.4, ["BROKEN *RIBS* CAN", "PUNCTURE A LUNG"])):
        font.caption(img, lines, 46, u - a, hold=b - a)

    jolt = pulse(t, START + 1.7, 0.03, 0.6) + pulse(t, FRACTURE, 0.03, 0.7)
    img = shake(img, t, 6 * jolt)
    vignette(img)
    tint(img, "#ff2a18", 0.22 * pulse(t, FRACTURE, 0.04, 0.45))
    tint(img, "#dff4ff", 1 - smooth(0.0, 0.45, u))
    return img
