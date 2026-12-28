"""Front-view human anatomy, drawn in "body space" through a camera.

Body space is 360 wide; the crown of the head is y=40 and the soles y=745.
It is a front view, so the person's LEFT side is on the viewer's RIGHT:
heart apex, stomach and spleen appear on the right, the liver on the left.
"""
import math

from PIL import ImageDraw

from .core import Shape, flat, glow, layer, line, noise, rgb, spline, volume

BONE = ["#3c3a52", "#8b8793", "#c6bfb2", "#e9e2d0", "#fffaf0"]
HURT = ["#4a0a18", "#8f1626", "#d22f36", "#ff6a4d", "#ffc8a8"]
MUSCLE = ["#3a0a18", "#6e1524", "#a02431", "#c94445", "#ea7a68"]
LUNG = ["#4a2040", "#80385c", "#b75a76", "#de8593", "#f6b6b4"]
HEART = ["#380510", "#720c1e", "#ad1a2c", "#dd3b41", "#ff8a74"]
LIVER = ["#2a0c10", "#4e1a1a", "#7a2b22", "#a3432c", "#c97046"]
SPLEEN = ["#240a26", "#47143f", "#6f2255", "#96376c", "#c06a92"]
STOMACH = ["#4a2418", "#844430", "#b86a4c", "#dc936c", "#f4c29a"]
GUT = ["#4a2630", "#80424a", "#b06468", "#d68e88", "#f2bdae"]
COLON = ["#3e2430", "#6c3e48", "#98605e", "#bd8676", "#ddb29a"]
KIDNEY = ["#2c0c10", "#57171c", "#86282a", "#ae443c", "#d27458"]


def _m(pts):
    """Mirror points across the body midline."""
    return [(360 - x, y) for x, y in pts]


def _sym(right_half):
    """Closed outline from its right half (top to bottom)."""
    return right_half + _m(right_half)[::-1]


HEAD = _sym([(180, 40), (205, 46), (219, 66), (221, 96), (214, 118), (201, 133), (192, 140)])
TORSO = _sym([(180, 134), (196, 138), (199, 156), (222, 165), (251, 174), (258, 196), (244, 214),
              (236, 252), (226, 300), (221, 335), (230, 380), (235, 412), (210, 430), (180, 436)])
ARM = [(240, 170), (262, 182), (268, 215), (272, 262), (283, 300), (286, 345), (290, 395), (297, 420),
       (297, 447), (287, 458), (280, 446), (277, 428), (272, 440), (273, 405), (265, 355), (258, 305),
       (249, 270), (240, 230), (232, 200)]
LEG = [(184, 395), (232, 388), (234, 440), (226, 505), (218, 545), (221, 572), (222, 600), (214, 650),
       (208, 695), (212, 720), (228, 733), (228, 744), (196, 744), (192, 720), (194, 695), (190, 650),
       (186, 600), (188, 570), (187, 545), (183, 490), (180, 432)]


def silhouette(img, cam, alpha=1.0, fill="#1c4f8c", rim="#6fd2ff"):
    """Translucent x-ray skin with a bright outline."""
    if alpha <= 0.02:
        return
    parts = [spline(TORSO, 4), spline(HEAD, 5), spline(ARM, 4), spline(_m(ARM), 4),
             spline(LEG, 4), spline(_m(LEG), 4)]
    s = Shape()
    for p in parts:
        s.poly(cam.pts(p))
    mask, x0, y0 = s.mask(img.width, img.height, 6)
    if mask is None:
        return
    from PIL import Image
    from scipy import ndimage
    import numpy as np
    from .core import bayer, paste
    dist = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    edge = mask & (dist <= 1.5)
    soft = np.clip(1 - dist / (14 * cam.zoom), 0, 1) * mask
    a = mask * 70 + soft * 110
    a = np.floor(a / 16 + bayer(*mask.shape, x0, y0) + 0.5) * 16
    out = np.zeros(mask.shape + (4,), np.uint8)
    out[..., :3] = rgb(fill)[:3]
    out[..., 3] = np.clip(a * alpha, 0, 255)
    out[edge, :3] = rgb(rim)[:3]
    out[edge, 3] = int(230 * alpha)
    paste(img, Image.fromarray(out, "RGBA"), x0, y0)


# ------------------------------------------------------------------ skeleton
def _bone(img, cam, pts, width, ramp, alpha, ends=0.0):
    s = Shape().line(cam.pts(pts), cam.s(width))
    if ends:
        for p in (pts[0], pts[-1]):
            x, y = cam.p(*p)
            s.oval(x - cam.s(ends * 0.45), y, cam.s(ends * 0.7))
            s.oval(x + cam.s(ends * 0.45), y, cam.s(ends * 0.7))
    volume(img, s, ramp, max(2, cam.s(width * 0.55)), alpha)


def _blob(img, cam, pts, ramp, radius, alpha, holes=()):
    s = Shape().poly(cam.pts(spline(pts, 5)))
    for hx, hy, rx, ry in holes:
        x, y = cam.p(hx, hy)
        s.cut_oval(x, y, cam.s(rx), cam.s(ry))
    volume(img, s, ramp, max(2, cam.s(radius)), alpha)


def skeleton(img, cam, alpha=1.0, hurt=(), heat=1.0):
    """hurt: any of 'tibia', 'pelvis', 'ribs', 'spine' (impact side = right)."""
    if alpha <= 0.02:
        return
    r = lambda part, side=1: HURT if part in hurt and side > 0 else BONE
    # spine
    y, i = 134.0, 0
    while y < 372:
        h = 6.5 if y < 170 else 10 + (y - 170) * 0.012
        w = 8 if y < 170 else 11 + (y - 170) * 0.03
        ramp = HURT if "spine" in hurt else BONE
        _blob(img, cam, [(180 - w, y), (180, y - 1), (180 + w, y), (180 + w * 0.8, y + h),
                         (180, y + h + 1), (180 - w * 0.8, y + h)], ramp, 4, alpha)
        for s in (-1, 1):
            _bone(img, cam, [(180 + s * w * 0.8, y + h / 2), (180 + s * (w + 5), y + h / 2 + 2)], 3.5, ramp, alpha)
        y += h + 2.6
        i += 1
    # ribs
    for i in range(10):
        top = 180 + i * 11.6
        reach = [34, 44, 51, 55, 58, 59, 58, 55, 50, 43][i]
        for s in (-1, 1):
            ramp = HURT if "ribs" in hurt and s > 0 and 3 <= i <= 6 else BONE
            pts = [(180 + s * 9, top), (180 + s * reach * 0.62, top - 3), (180 + s * reach, top + 12),
                   (180 + s * reach * 0.86, top + 24)]
            pts.append((180 + s * (12 + i * 2.6 if i < 7 else reach * 0.66), top + (26 if i < 7 else 27)))
            _bone(img, cam, spline(pts, 6, closed=False), 4.6, ramp, alpha)
    _blob(img, cam, [(173, 177), (187, 177), (186, 200), (184, 262), (180, 272), (176, 262), (174, 200)],
          BONE, 6, alpha)
    for s in (-1, 1):
        side = (lambda p: p) if s > 0 else _m
        # clavicle and shoulder blade
        _bone(img, cam, side(spline([(186, 178), (204, 172), (224, 178), (242, 172)], 6, closed=False)), 7, BONE, alpha, 3)
        _blob(img, cam, side([(226, 184), (244, 180), (240, 200), (230, 222)]), BONE, 4, alpha * 0.75)
        # arm
        _bone(img, cam, side([(246, 187), (256, 240), (267, 298)]), 9.5, BONE, alpha, 6)
        _bone(img, cam, side([(265, 310), (275, 355), (282, 405)]), 5.5, BONE, alpha, 3)
        _bone(img, cam, side([(274, 312), (284, 355), (292, 405)]), 4.5, BONE, alpha, 2.5)
        _blob(img, cam, side([(279, 408), (294, 409), (293, 420), (280, 419)]), BONE, 4, alpha)
        for k in range(4):
            _bone(img, cam, side([(281 + k * 4, 421), (279 + k * 5, 437), (278 + k * 5.4, 450)]), 2.6, BONE, alpha, 1.6)
        _bone(img, cam, side([(278, 414), (274, 430), (274, 438)]), 2.8, BONE, alpha, 1.6)
        # leg: thigh
        _bone(img, cam, side([(204, 408), (217, 424), (210, 480), (205, 550)]), 14, BONE, alpha, 9)
        x, yy = cam.p(*side([(196, 400)])[0])
        volume(img, Shape().oval(x, yy, cam.s(11)), BONE, max(2, cam.s(9)), alpha)
        _bone(img, cam, side([(196, 400), (214, 417)]), 10, BONE, alpha)
        # shin (impact side turns red)
        t = r("tibia", s)
        _bone(img, cam, side([(202, 570), (201, 625), (200, 696)]), 11, t, alpha, 7.5)
        _bone(img, cam, side([(214, 577), (213, 630), (210, 698)]), 4.6, t, alpha, 3)
        _blob(img, cam, side([(199, 551), (208, 553), (209, 565), (203, 570), (197, 563)]), BONE, 5, alpha)
        _blob(img, cam, side([(194, 706), (208, 706), (214, 720), (193, 721)]), BONE, 6, alpha)
        for k in range(5):
            _bone(img, cam, side([(195 + k * 4.2, 722), (195 + k * 6.4, 738)]), 3.2, BONE, alpha, 1.7)
    # pelvis
    for s in (-1, 1):
        side = (lambda p: p) if s > 0 else _m
        _blob(img, cam, side([(186, 372), (204, 360), (226, 362), (234, 374), (226, 392), (214, 402),
                              (206, 396), (196, 394), (188, 388)]), r("pelvis", s), 10, alpha)
        ramp = r("pelvis", s)
        x, yy = cam.p(*side([(196, 418)])[0])
        outline = [(184, 398), (206, 394), (214, 408), (208, 428), (194, 434), (184, 424)]
        ring = Shape().poly(cam.pts(spline(side(outline), 5)))
        ring.cut_oval(x, yy - cam.s(3), cam.s(8), cam.s(9))
        volume(img, ring, ramp, max(2, cam.s(6)), alpha)
    sacrum = [(166, 366), (194, 366), (188, 392), (180, 404), (172, 392)]
    foramina = [(175, 378, 2, 2), (185, 378, 2, 2), (177, 389, 1.6, 1.6), (183, 389, 1.6, 1.6)]
    _blob(img, cam, sacrum, HURT if "pelvis" in hurt else BONE, 8, alpha, holes=foramina)
    skull(img, cam, alpha)


def skull(img, cam, alpha=1.0):
    ramp = BONE
    _blob(img, cam, _sym([(180, 46), (199, 50), (212, 66), (215, 90), (208, 104), (202, 108), (198, 118), (190, 122)]),
          ramp, 22, alpha)
    jaw = Shape().poly(cam.pts(spline([(156, 100), (162, 116), (168, 130), (180, 134), (192, 130), (198, 116),
                                       (204, 100), (197, 112), (192, 122), (180, 124), (168, 122), (163, 112)], 5)))
    volume(img, jaw, ramp, max(2, cam.s(7)), alpha)
    dark = rgb("#140f24", int(255 * alpha))
    for s in (-1, 1):
        x, y = cam.p(180 + s * 14, 92)
        flat(img, Shape().oval(x, y, cam.s(9.5), cam.s(9)), dark)
    flat(img, Shape().poly(cam.pts([(180, 99), (186, 111), (181, 110), (179, 110), (174, 111)])), dark)
    flat(img, Shape().poly(cam.pts([(168, 119), (192, 119), (189, 127), (171, 127)])), dark)
    for k in range(7):
        x = 169.5 + k * 3.3
        flat(img, Shape().poly(cam.pts([(x, 119), (x + 2.4, 119), (x + 2.4, 123), (x, 123)])), rgb("#fffaf0"), alpha)
        flat(img, Shape().poly(cam.pts([(x, 124), (x + 2.4, 124), (x + 2.4, 127), (x, 127)])), rgb("#e9e2d0"), alpha)


# ------------------------------------------------------------------ muscles
def muscles(img, cam, alpha=1.0, flex=0.0):
    """flex in -1..1 stretches and contracts the bellies."""
    if alpha <= 0.02:
        return

    def belly(pts, grain=None, bulge=1.0):
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        sx = 1 - 0.07 * flex * bulge
        sy = 1 + 0.05 * flex * bulge
        q = [(cx + (x - cx) * sx, cy + (y - cy) * sy) for x, y in pts]
        _blob(img, cam, q, MUSCLE, 11, alpha)
        if grain:
            a, b, spread, n = grain
            for k in range(n):
                o = (k - (n - 1) / 2) * spread
                mid = ((a[0] + b[0]) / 2 + o * 1.3, (a[1] + b[1]) / 2)
                curve = spline([(a[0] + o * 0.4, a[1]), mid, (b[0] + o * 0.4, b[1])], 8, closed=False)
                line(img, cam.pts(curve), MUSCLE[1] if k % 2 else MUSCLE[4], max(1, cam.s(1.1)), alpha * 0.85)

    for s in (-1, 1):
        side = (lambda p: p) if s > 0 else _m
        g = lambda a, b, w, n: (side([a])[0], side([b])[0], w, n)
        belly(side([(185, 138), (194, 140), (192, 176), (184, 174)]), g((190, 142), (186, 172), 2.5, 2))
        belly(side([(188, 168), (200, 156), (226, 170), (200, 178)]))
        belly(side([(226, 172), (252, 176), (262, 196), (256, 222), (240, 206)]), g((236, 176), (254, 218), 5, 4))
        belly(side([(184, 182), (214, 178), (240, 196), (234, 224), (206, 236), (184, 228)]),
              g((234, 200), (186, 212), 0, 1))
        for k in range(5):
            line(img, cam.pts(side([(236, 196 + k * 2), (186, 190 + k * 9)])), MUSCLE[1], max(1, cam.s(1.2)), alpha)
        belly(side([(246, 216), (262, 222), (266, 264), (260, 290), (250, 262)]), g((252, 220), (262, 284), 4, 3))
        belly(side([(262, 300), (280, 308), (288, 352), (286, 392), (274, 372), (263, 330)]), g((268, 305), (284, 385), 4, 3))
        belly(side([(214, 252), (232, 250), (222, 300), (220, 340), (228, 376), (206, 372), (204, 300)]),
              g((226, 258), (212, 368), 4, 4))
        for k in range(4):
            y = 244 + k * 29
            belly(side([(182, y), (200, y + 1), (201, y + 24), (182, y + 26)]))
        belly(side([(210, 396), (232, 400), (232, 470), (220, 530), (212, 500), (214, 440)]), g((224, 404), (216, 525), 4.5, 3))
        belly(side([(194, 410), (212, 414), (214, 480), (210, 540), (200, 520), (194, 460)]), g((204, 414), (208, 536), 4, 3))
        belly(side([(184, 432), (193, 440), (198, 500), (200, 545), (188, 540), (184, 490)]), g((188, 440), (194, 538), 3, 2))
        belly(side([(208, 572), (222, 588), (218, 640), (209, 682), (205, 640), (206, 600)]), g((213, 576), (208, 676), 3.5, 3))
        belly(side([(188, 576), (196, 590), (196, 646), (192, 676), (187, 620)]), g((191, 582), (193, 668), 3, 2))


# ------------------------------------------------------------------ organs
def organs(img, cam, alpha=1.0, breath=0.0, beat=0.0, jolt=(0.0, 0.0), hurt=(), lit=()):
    """jolt shifts the soft organs inside the cavity; hurt paints them red."""
    if alpha <= 0.02:
        return
    jx, jy = jolt
    j = lambda pts, k=1.0: [(x + jx * k, y + jy * k) for x, y in pts]
    r = lambda name, base: HURT if name in hurt else base
    for name, pos in (("heart", (192, 252)), ("lungs", (180, 236)), ("liver", (158, 308)), ("spleen", (222, 306))):
        if name in lit:
            x, y = cam.p(*pos)
            glow(img, x, y, cam.s(70), "#ff5a3c", 0.55 * alpha)
    # kidneys sit at the back
    for s in (-1, 1):
        _blob(img, cam, j([(180 + s * 20, 322), (180 + s * 31, 318), (180 + s * 38, 334), (180 + s * 33, 352),
                           (180 + s * 21, 350), (180 + s * 24, 336)], 0.5), KIDNEY, 8, alpha)
    # large intestine frame, then coils
    frame = j([(146, 405), (139, 380), (141, 350), (162, 340), (188, 346), (214, 334), (224, 352), (221, 384),
               (206, 400), (188, 404), (184, 418)], 0.8)
    path = spline(frame, 6, closed=False)
    _bone(img, cam, path, 14, COLON, alpha)
    for k in range(2, len(path) - 2, 4):
        x, y = cam.p(*path[k])
        flat(img, Shape().oval(x, y, cam.s(1.6)), rgb(COLON[1]), alpha)
    coil = [(156, 357), (174, 353), (184, 362), (170, 368), (153, 373), (164, 382), (186, 376), (204, 362),
            (208, 372), (192, 385), (208, 390), (194, 395), (172, 388), (156, 392), (168, 398), (184, 397)]
    _bone(img, cam, spline(j(coil, 1.1), 6, closed=False), 10.5, GUT, alpha)
    # bladder
    _blob(img, cam, j([(170, 408), (180, 404), (190, 408), (188, 420), (180, 424), (172, 420)], 0.6),
          ["#4a3c14", "#80681e", "#b3942c", "#d9bc48", "#f2e08a"], 8, alpha)
    # windpipe
    _bone(img, cam, [(180, 140), (180, 214)], 8, ["#27405a", "#3f6482", "#6f95ac", "#a8c7d4", "#e0f2f6"], alpha)
    for y in range(146, 212, 6):
        line(img, cam.pts([(177, y), (183, y)]), "#3f6482", 1, alpha)
    _bone(img, cam, [(180, 212), (162, 232)], 5, ["#3f6482", "#6f95ac", "#a8c7d4"], alpha)
    _bone(img, cam, [(180, 212), (198, 232)], 5, ["#3f6482", "#6f95ac", "#a8c7d4"], alpha)
    # lungs: three lobes on the person's right (viewer left), two on the left
    k = 1 + 0.045 * breath
    grow = lambda pts, cx, cy: [(cx + (x - cx) * k + jx * 0.4, cy + (y - cy) * k + jy * 0.4) for x, y in pts]
    lung_r = grow([(169, 188), (176, 204), (174, 232), (175, 262), (170, 280), (150, 284), (131, 291),
                   (128, 262), (133, 228), (146, 201), (160, 188)], 150, 240)
    lung_l = grow([(191, 188), (200, 188), (214, 201), (227, 228), (232, 262), (229, 291), (214, 282),
                   (210, 272), (212, 258), (202, 244), (187, 232), (184, 204)], 210, 240)
    _blob(img, cam, lung_r, r("lungs", LUNG), 20, alpha)
    _blob(img, cam, lung_l, r("lungs", LUNG), 20, alpha)
    for a, b in (((131, 250), (174, 232)), ((134, 266), (170, 258)), ((229, 238), (206, 276))):
        line(img, cam.pts(grow([a, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 5), b], (a[0] + b[0]) / 2, 250)),
             LUNG[1], max(1, cam.s(1.4)), alpha)
    for root, sgn in (((168, 232), -1), ((192, 232), 1)):
        for n in range(5):
            ang = -0.9 + n * 0.55
            end = (root[0] + sgn * math.cos(ang) * 30, root[1] + math.sin(ang) * 30)
            line(img, cam.pts(grow([root, end], root[0], 240)), LUNG[4], max(1, cam.s(0.9)), alpha * 0.6)
    # heart and great vessels
    b = 1 + 0.09 * beat
    hb = lambda pts: [(191 + (x - 191) * b + jx * 0.6, 254 + (y - 254) * b + jy * 0.6) for x, y in pts]
    _bone(img, cam, hb([(186, 238), (186, 222), (195, 214), (204, 222), (202, 240)]), 8, HEART, alpha)
    _bone(img, cam, hb([(177, 214), (176, 242)]), 7, ["#0c1540", "#18296e", "#27449c", "#3f6ac8", "#7ea4f0"], alpha)
    _blob(img, cam, hb([(176, 240), (188, 233), (203, 238), (212, 254), (214, 272), (204, 276), (188, 270),
                        (176, 258)]), r("heart", HEART), 16, alpha)
    line(img, cam.pts(hb([(188, 238), (197, 254), (210, 272)])), "#3f6ac8", max(1, cam.s(1.5)), alpha)
    line(img, cam.pts(hb([(195, 250), (206, 252)])), HEART[4], max(1, cam.s(1)), alpha)
    # liver, gallbladder, stomach, spleen
    _blob(img, cam, j([(129, 298), (148, 289), (175, 290), (200, 300), (204, 308), (186, 314), (168, 326),
                       (150, 338), (134, 336), (128, 318)]), r("liver", LIVER), 18, alpha)
    line(img, cam.pts(j([(176, 291), (178, 318)])), LIVER[1], max(1, cam.s(1.5)), alpha)
    _blob(img, cam, j([(158, 326), (166, 324), (168, 338), (161, 344), (156, 336)]),
          ["#0f2a14", "#1e5426", "#35803a", "#5cab52", "#9ad880"], 6, alpha)
    _blob(img, cam, j([(188, 292), (199, 295), (214, 302), (219, 318), (210, 333), (192, 338), (178, 331),
                       (184, 324), (198, 323), (203, 314), (196, 307), (188, 304)], 1.2), STOMACH, 13, alpha)
    _blob(img, cam, j([(215, 292), (227, 296), (233, 310), (229, 325), (220, 322), (216, 309)], 1.4),
          r("spleen", SPLEEN), 9, alpha)


def kidneys(img, cam, alpha=1.0):
    """The kidneys and ureters drawn in front, for when they are pointed out."""
    if alpha <= 0.02:
        return
    for s in (-1, 1):
        line(img, cam.pts(spline([(180 + s * 24, 338), (180 + s * 17, 366), (180 + s * 6, 408)], 8, closed=False)),
             "#d8a860", max(1, cam.s(1.4)), alpha * 0.75)
        _blob(img, cam, [(180 + s * 20, 320), (180 + s * 31, 316), (180 + s * 39, 334), (180 + s * 33, 354),
                         (180 + s * 20, 351), (180 + s * 25, 336)], KIDNEY, 8, alpha)
        line(img, cam.pts(spline([(180 + s * 26, 326), (180 + s * 33, 335), (180 + s * 27, 346)], 6, closed=False)),
             KIDNEY[4], max(1, cam.s(1.2)), alpha)


# ------------------------------------------------------------------ nerves
NERVES = [
    [(180, 110), (180, 165), (180, 240), (180, 320), (180, 378)],
    [(180, 168), (214, 180), (244, 190), (256, 240), (268, 300), (279, 355), (288, 410), (292, 446)],
    [(266, 298), (274, 360), (279, 410), (278, 440)],
    [(180, 378), (197, 394), (206, 430), (205, 490), (204, 550), (206, 610), (203, 700), (214, 736)],
    [(205, 550), (214, 590), (215, 660), (222, 734)],
    [(180, 340), (194, 380), (214, 420), (221, 490), (212, 545)],
]
for _i in range(8):
    _y = 196 + _i * 17
    NERVES.append([(180, _y), (204, _y + 3), (224, _y + 14), (228, _y + 28)])
NERVES += [_m(n) for n in NERVES[1:]]


def nerves(img, cam, t, alpha=1.0, broken=0.0):
    """Electric-blue nervous system with pulses running outwards."""
    if alpha <= 0.02:
        return
    over = layer(img.width, img.height)
    d = ImageDraw.Draw(over)
    paths = [spline(p, 6, closed=False) for p in NERVES]
    for i, p in enumerate(paths):
        q = cam.pts(p)
        width = 3.4 if i == 0 else 1.6
        d.line(q, fill=rgb("#0f66ff", 150), width=max(2, int(cam.s(width * 2.4))))
        d.line(q, fill=rgb("#79e6ff", 255), width=max(1, int(cam.s(width))))
    if alpha < 1:
        over.putalpha(over.getchannel("A").point(lambda v: int(v * alpha)))
    img.alpha_composite(over)
    for i, p in enumerate(paths):
        for k in range(2):
            u = (t * 0.55 + noise(i) + k * 0.5) % 1.0
            if broken and noise(i * 3 + k) < broken * 0.5 and u > 0.45:
                continue
            x, y = cam.p(*p[int(u * (len(p) - 1))])
            glow(img, x, y, max(5, cam.s(9)), "#c8f8ff", 0.95 * alpha)
    # brain in the skull
    _blob(img, cam, _sym([(180, 52), (196, 55), (208, 68), (210, 86), (200, 95), (188, 93)]),
          ["#0b2a66", "#12489e", "#1e73d2", "#45a8f4", "#b6ecff"], 14, alpha)
    for k in range(9):
        y0 = 60 + (k % 4) * 8
        x0 = 156 + k * 5.5
        line(img, cam.pts(spline([(x0, y0), (x0 + 4, y0 + 5), (x0 - 1, y0 + 10), (x0 + 3, y0 + 15)], 5, closed=False)),
             "#0b3a86", max(1, cam.s(1.2)), alpha)
    line(img, cam.pts([(180, 54), (180, 94)]), "#0b2a66", max(1, cam.s(1.6)), alpha)
