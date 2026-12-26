"""The emergency department, inside and out."""
from functools import lru_cache


from . import characters as ch
from . import font, medical
from .core import H, W, Shape, flat, glow, gradient, line, noise, paste, poly, rect, rgb, volume
from timeline import ER_OPEN, HR_ER

SCRUBS = ["#0c1c48", "#16357a", "#2355b4", "#3b7fe0", "#7ab4f8"]


@lru_cache(maxsize=1)
def _room():
    img = gradient(W, H, [(0, "#b9d8de"), (0.55, "#e4f4f2"), (1, "#8fb4bc")])
    poly(img, [(0, 0), (W, 0), (270, 170), (90, 170)], "#d3e8ea")           # ceiling
    poly(img, [(0, 0), (90, 170), (90, 430), (0, H)], "#7fb0b8")            # left wall
    poly(img, [(W, 0), (270, 170), (270, 430), (W, H)], "#6da0aa")          # right wall
    poly(img, [(0, H), (90, 430), (270, 430), (W, H)], "#5f7f8c")           # floor
    for x in range(-200, 600, 70):
        line(img, [(180 + (x - 180) * 0.34, 430), (x, H)], "#53707d")
    for y in (446, 470, 506, 558, 632):
        line(img, [(0, y), (W, y)], "#53707d")
    rect(img, 90, 170, 270, 430, "#dcefee")
    for y, half in ((24, 90), (90, 52), (140, 30)):
        flat(img, Shape().poly([(180 - half, y), (180 + half, y), (180 + half * 0.8, y + 14),
                                (180 - half * 0.8, y + 14)]), rgb("#ffffff"))
        glow(img, 180, y + 7, half * 1.5, "#ffffff", 0.5)
    for s in (-1, 1):
        x = 180 + s * 126
        rect(img, x - 24, 250, x + 24, 300, "#e9f6f6")
        rect(img, x - 20, 254, x + 20, 296, "#27566a")
    return img


def emergency_room(t, open_k, roll):
    """open_k 0..1 swings the doors apart; roll 0..1 wheels the patient in."""
    img = _room().copy()
    # surgical lamp
    line(img, [(180, 160), (180, 214)], "#7b8a9c", 5)
    volume(img, Shape().oval(180, 224, 44, 16), ["#4a5468", "#8a96ac", "#c2ccdc", "#eef2fa"], 12)
    for x in (156, 180, 204):
        flat(img, Shape().oval(x, 228, 8, 5), rgb("#fffdea"))
        glow(img, x, 232, 36, "#fff6c0", 0.8)
    # monitor on its stand
    line(img, [(246, 300), (246, 430)], "#4a5468", 5)
    rect(img, 220, 270, 286, 318, "#141a28")
    medical.ecg(img, 224, 298, 56, t, HR_ER / 60, ER_OPEN, amp=13)
    font.text(img, 253, 274, f"HR {HR_ER}", "#4dff9a", 1, outline=None)
    # drip
    line(img, [(106, 262), (106, 430)], "#7b8a9c", 3)
    rect(img, 98, 262, 114, 290, "#bfeaf5")
    line(img, [(106, 290), (132, 360)], "#bfeaf5", 1)
    for i, x in enumerate((88, 262)):
        doc = ch.paramedic(kneel=0.0, walk=0.0, facing=1 if i == 0 else -1, bag=False, suit=SCRUBS, vest=False,
                           hands=(0.2, 0.3))
        paste(img, doc, x - 60, 300)
    y = 452 - 84 * roll
    ch.stretcher(img, 180, y, w=150 - 26 * roll)
    # swing doors
    w = int(90 * (1 - open_k))
    if w > 2:
        for s, x0 in ((-1, 90), (1, 270 - w)):
            rect(img, x0, 170, x0 + w, 430, "#3f7280")
            rect(img, x0 + 3, 174, x0 + w - 3, 426, "#548e9c")
            if w > 30:
                flat(img, Shape().oval(x0 + w / 2, 236, min(22, w / 3)), rgb("#dff8ff"))
                rect(img, x0 + 8, 330, x0 + w - 8, 338, "#c6d6dc")
        rect(img, 92, 148, 268, 170, "#a5242c")
        font.text(img, 180, 152, "EMERGENCY", "#ffffff", 2, outline=None)
    return img


@lru_cache(maxsize=1)
def _outside():
    img = gradient(W, H, [(0, "#0c1440"), (0.35, "#3b3474"), (0.52, "#c96a86"), (0.62, "#ffc08a"), (1, "#ffd6a0")])
    for i in range(50):
        x, y = noise(i) * W, noise(i + 60) * 200
        rect(img, x, y, x + 1, y + 1, "#cfe0ff")
    wall = ["#2c3a66", "#42568c", "#5873ab", "#7590c4"]
    for x0, y0, x1 in ((0, 262, 84), (276, 244, 360), (70, 196, 290)):
        volume(img, Shape().poly([(x0, y0), (x1, y0), (x1, 452), (x0, 452)]), [wall[1]] * 3, 2)
        rect(img, x0, y0, x1, y0 + 6, "#9ab2dc")
        for r in range((376 - y0) // 26):
            for c in range((x1 - x0 - 8) // 24):
                wx, wy = x0 + 8 + c * 24, y0 + 16 + r * 26
                rect(img, wx, wy, wx + 15, wy + 16, "#ffe39a" if noise(x0 + r * 13 + c) > 0.35 else "#1a2450")
                line(img, [(wx + 7, wy), (wx + 7, wy + 16)], "#2c3a66")
    # H sign
    rect(img, 156, 148, 204, 196, "#1b63d6")
    rect(img, 159, 151, 201, 193, "#2a7cf0")
    for x0, y0, x1, y1 in ((167, 157, 174, 188), (186, 157, 193, 188), (173, 169, 187, 176)):
        rect(img, x0, y0, x1, y1, "#ffffff")
    glow(img, 180, 172, 70, "#2a7cf0", 0.5)
    # entrance
    rect(img, 90, 372, 270, 396, "#a5242c")
    font.text(img, 180, 377, "EMERGENCY", "#ffffff", 2, outline=None)
    rect(img, 108, 398, 252, 452, "#dff6ff")
    for x in (144, 180, 216):
        line(img, [(x, 398), (x, 452)], "#4a6a90", 3)
    glow(img, 180, 430, 110, "#bfeaff", 0.45)
    rect(img, 0, 452, W, 466, "#8a7f98")
    rect(img, 0, 466, W, H, "#24213a")
    for x in range(10, 360, 60):
        rect(img, x, 540, x + 30, 545, "#e8c65a")
    for x in (22, 338):
        volume(img, Shape().line([(x, 452), (x, 420)], 6), ["#1c120c", "#3a2618", "#5c3e26"], 3)
        volume(img, Shape().oval(x, 404, 20, 24), ["#0b2a20", "#14503a", "#1f7a50", "#3aa468"], 16)
    return img


def exterior(t, arrive):
    """arrive 0..1 drives the ambulance up to the doors."""
    img = _outside().copy()
    amb = ch.ambulance_side(t)
    x = -270 + 300 * arrive
    paste(img, amb, x, 380)
    flash = "#ff3040" if int(t * 6) % 2 else "#2f7bff"
    flat(img, Shape().poly([(0, 520), (W, 520), (W, H), (0, H)]), rgb(flash, 18))
    return img
