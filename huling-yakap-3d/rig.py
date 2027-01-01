"""Original block-style characters: painted faces, jointed arms and legs."""
import math
import numpy as np
from PIL import Image, ImageDraw
from engine import T, S, Rx, Ry, Rz, norm

CH = {
    "pedro": dict(s=1.0, skin=(204, 142, 100), top=(46, 132, 146), pants=(92, 70, 56), shoe=(54, 92, 176),
                  hair=(38, 28, 30), head=1.34, kind="man", iris=(86, 50, 34)),
    "rosa": dict(s=0.95, skin=(228, 168, 122), top=(236, 172, 52), pants=(236, 172, 52), shoe=(170, 74, 92),
                 hair=(52, 32, 40), head=1.34, kind="woman", iris=(100, 58, 38)),
    "mika": dict(s=0.66, skin=(240, 182, 134), top=(232, 76, 118), pants=(232, 76, 118), shoe=(196, 48, 86),
                 hair=(44, 28, 36), head=1.18, kind="girl", iris=(94, 50, 40)),
}

# ---------------- face decals ----------------
def face_image(who, eyes, brows, mouth, tears, look=(0, 0)):
    c = CH[who]
    k = c["kind"]
    n = 1024
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    dark = (46, 24, 28, 255)
    ey = 470
    for side in (-1, 1):
        ex = 512 + side * 205
        rx, ry = (112, 128) if k != "man" else (105, 110)
        if eyes == "happy":
            d.arc([ex - rx, ey - 50, ex + rx, ey + 110], 200, 340, fill=dark, width=34)
        elif eyes == "closed":
            d.arc([ex - rx, ey - 100, ex + rx, ey + 60], 22, 158, fill=dark, width=30)
            if k != "man":
                for j in (-1, 0, 1):
                    d.line([(ex + j * 55, ey + 58 - abs(j) * 14), (ex + j * 70, ey + 96 - abs(j) * 16)], fill=dark, width=18)
        elif eyes == "squeeze":
            d.line([(ex - side * -rx * -1, ey - 62), (ex - side * 40, ey), (ex - side * -rx * -1, ey + 62)], fill=dark, width=34, joint="curve")
        else:
            if eyes == "wide":
                rx, ry = rx + 10, ry + 22
            box = [ex - rx, ey - ry, ex + rx, ey + ry]
            eye = Image.new("RGBA", (n, n), (0, 0, 0, 0))
            e = ImageDraw.Draw(eye)
            e.ellipse(box, fill=(253, 250, 246, 255))
            ix, iy = ex + look[0] * 60, ey + look[1] * 60 + 10
            r = 80 if eyes != "wide" else 66
            iris = c["iris"]
            e.ellipse([ix - r - 8, iy - r - 14, ix + r + 8, iy + r + 14], fill=tuple(int(v * 0.5) for v in iris) + (255,))
            e.ellipse([ix - r + 8, iy - r + 20, ix + r - 8, iy + r + 4], fill=tuple(min(255, int(v * 1.5)) for v in iris) + (255,))
            e.ellipse([ix - 38, iy - 44, ix + 38, iy + 36], fill=(22, 8, 12, 255))
            e.ellipse([ix - 56, iy - 70, ix - 6, iy - 20], fill=(255, 255, 255, 255))
            e.ellipse([ix + 24, iy + 22, ix + 50, iy + 48], fill=(255, 255, 255, 255))
            if tears:
                e.chord([ex - rx, ey + ry - 100, ex + rx, ey + ry + 30], 10, 170, fill=(150, 208, 255, 215))
                e.ellipse([ex - 50, ey + ry - 40, ex - 22, ey + ry - 20], fill=(255, 255, 255, 235))
            mask = Image.new("L", (n, n), 0)
            ImageDraw.Draw(mask).ellipse(box, fill=255)
            if eyes == "half":
                ImageDraw.Draw(mask).rectangle([ex - rx - 5, ey - ry - 5, ex + rx + 5, ey - 14], fill=0)
            im.paste(eye, (0, 0), Image.composite(eye.split()[3], Image.new("L", (n, n), 0), mask))
            d = ImageDraw.Draw(im)
            if eyes == "half":
                d.line([(ex - rx - 4, ey - 12), (ex + rx + 4, ey - 12)], fill=dark, width=28)
            else:
                d.arc([box[0] - 6, box[1] - 8, box[2] + 6, box[3] + 8], 200, 340, fill=dark, width=30)
                if k != "man":
                    d.line([(ex + side * (rx - 14), ey - ry * 0.55), (ex + side * (rx + 38), ey - ry * 0.86)], fill=dark, width=22)
        inner, outer = 512 + side * 95, 512 + side * 325
        by = 262 if eyes != "wide" else 230
        yi, yo = {"neutral": (by, by + 4), "sad": (by - 36, by + 40), "up": (by - 34, by - 14), "firm": (by + 30, by - 24)}[brows]
        d.line([(inner, yi), ((inner + outer) / 2, (yi + yo) / 2 - 24), (outer, yo)],
               fill=tuple(c["hair"]) + (255,), width=46 if k == "man" else 32, joint="curve")
    skin = c["skin"]
    d.line([(512, 590), (536, 630), (506, 642)], fill=tuple(int(v * 0.72) for v in skin) + (255,), width=18, joint="curve")
    if k == "girl":
        for side in (-1, 1):
            for j in range(3):
                x = 512 + side * (250 + j * 48)
                d.line([(x, 612), (x - 26, 668)], fill=(238, 100, 108, 230), width=18)
    my = 770
    lip = (160, 52, 62, 255)
    inside = (96, 26, 40, 255)
    if mouth == "smile":
        d.arc([396, my - 120, 628, my + 44], 35, 145, fill=lip, width=34)
    elif mouth == "flat":
        d.line([(440, my), (584, my)], fill=lip, width=30)
    elif mouth == "frown":
        d.arc([416, my - 14, 608, my + 130], 215, 325, fill=lip, width=30)
    elif mouth == "open1":
        d.ellipse([446, my - 38, 578, my + 48], fill=inside, outline=lip, width=20)
    elif mouth == "open2":
        d.ellipse([428, my - 66, 596, my + 88], fill=inside, outline=lip, width=22)
        d.chord([462, my + 8, 562, my + 82], 10, 170, fill=(224, 104, 116, 255))
    elif mouth == "laugh":
        d.chord([368, my - 160, 656, my + 100], 0, 180, fill=inside, outline=lip, width=22)
        d.rectangle([400, my - 30, 624, my + 6], fill=(252, 250, 244, 255))
        d.chord([440, my + 20, 584, my + 96], 10, 170, fill=(224, 104, 116, 255))
    elif mouth == "wail":
        d.ellipse([402, my - 82, 622, my + 128], fill=inside, outline=lip, width=24)
        d.rectangle([446, my - 70, 578, my - 38], fill=(252, 250, 244, 255))
        d.chord([442, my + 30, 582, my + 122], 10, 170, fill=(224, 104, 116, 255))
    if k == "man":
        rng = np.random.default_rng(5)
        for _ in range(420):
            x, y = rng.uniform(220, 804), rng.uniform(690, 930)
            if 380 < x < 644 and 690 < y < 860:
                continue
            d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(92, 58, 46, 95))
    if tears:
        for side in (-1, 1):
            x = 512 + side * 235
            pts = [(x, 570), (x + side * 14, 680), (x + side * 12, 790), (x - side * 8, 880)]
            d.line(pts, fill=(176, 220, 255, 150), width=34, joint="curve")
            d.line(pts, fill=(240, 250, 255, 200), width=8, joint="curve")
    return im.resize((512, 512), Image.LANCZOS)

# ---------------- poses ----------------
def hand(name, side, t=0.0):
    """hand target in torso space (origin at the hips, +z forward); side -1 / +1"""
    x, y, z = {
        "down": (1.34, -0.06, 0.08), "open": (2.25, 0.55, 0.45), "wave": (2.0, 2.75, 0.35), "flex": (1.75, 2.45, 0.25),
        "pray": (0.13, 1.08, 1.02), "chest": (0.12, 1.28, 0.72), "belly": (0.18, 0.5, 0.74), "face": (0.34, 2.32, 0.94),
        "mouth": (0.1, 2.08, 0.96), "head": (0.86, 2.95, 0.35), "reach": (0.6, 1.05, 1.75), "hold": (0.5, 0.72, 1.12),
        "table": (0.85, 0.86, 1.2), "lap": (0.55, 0.16, 0.95), "hug": (-0.55, 0.95, 1.72), "wipe": (0.4, 2.15, 0.96),
    }[name]
    if name == "wave":
        x += math.sin(t * 8) * 0.38
    return np.array([side * x, y, z])

def ik(a, target, l1, l2, pole):
    d = target - a
    dist = np.linalg.norm(d)
    u = d / max(dist, 1e-6)
    dist = min(max(dist, 0.05), l1 + l2 - 1e-3)
    x = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist)
    h = math.sqrt(max(l1 * l1 - x * x, 0))
    p = norm(np.asarray(pole, float) - u * np.dot(pole, u))
    return a + u * x + p * h, a + u * dist

def segment(eng, M, a, b, width, depth, color, front=(0, 0, 1), extra=0.14, **kw):
    y = norm(a - b)
    z = np.asarray(front, float) - y * np.dot(front, y)
    if np.linalg.norm(z) < 1e-3:
        z = np.array([0, 1, 0.0]) - y * y[1]
    z = norm(z)
    x = np.cross(y, z)
    R = np.eye(4)
    R[:3, 0], R[:3, 1], R[:3, 2], R[:3, 3] = x, y, z, (a + b) / 2
    length = round(float(np.linalg.norm(a - b)) + extra, 2)
    eng.box(M @ R, (width, length, depth), color, r=0.13, **kw)

def tpoint(M, p):
    return (M @ np.array([p[0], p[1], p[2], 1.0]))[:3]

def walk_feet(phase, stride=0.75, lift=0.5):
    feet = []
    for side in (-1, 1):
        p = phase + (0 if side < 0 else math.pi)
        feet.append(np.array([side * 0.44, 0.2 + max(0, math.cos(p)) * lift, math.sin(p) * stride]))
    return feet

def person(eng, who, pos, yaw=0.0, t=0.0, *, hip=2.0, lean=0.0, roll=0.0, head=(0, 0, 0), lh="down", rh="down", lf=None, rf=None,
           eyes="open", brows="neutral", mouth="smile", tears=0.0, look=(0, 0), legs=True, soak=False, breathe=True,
           base=None, arms=True, body=True, band=False):
    """pos = floor point under the character. base = extra matrix (for lying down)."""
    c = CH[who]
    s = c["s"]
    shade = 0.72 if soak else 1.0
    top = tuple(int(v * shade) for v in c["top"])
    pants = tuple(int(v * shade) for v in c["pants"])
    skin, hair, kind = c["skin"], c["hair"], c["kind"]
    root = T(*pos) @ Ry(yaw) @ S(s)
    if base is not None:
        root = base
    br = math.sin(t * 2.1 + len(who)) * 0.025 if breathe else 0.0
    torso = root @ T(0, hip + br, 0) @ Rx(lean) @ Rz(roll)
    dress = kind != "man"
    if body and legs:
        feet = [lf if lf is not None else np.array([-0.44, 0.2, 0.0]), rf if rf is not None else np.array([0.44, 0.2, 0.0])]
        for side, foot in zip((-1, 1), feet):
            a = np.array([side * 0.44, hip + br + 0.05, 0.0])
            knee, ft = ik(a, np.asarray(foot, float), 0.98, 0.98, (side * 0.08, 0, 1))
            segment(eng, root, a, knee, 0.76, 0.76, pants if kind == "man" else skin)
            segment(eng, root, knee, ft, 0.72, 0.72, pants if kind == "man" else skin)
            eng.box(root @ T(ft[0], ft[1] - 0.04, ft[2] + 0.17), (0.86, 0.3, 1.12), c["shoe"], r=0.12)
    if body:
        if dress:
            eng.box(torso @ T(0, 1.14, 0), (1.62, 1.6, 0.9), top, r=0.2)
            flare = 1.0 if kind == "woman" else 1.06
            hang = 1.16 if kind == "woman" else 0.86
            low = min(hang, max(0.3, hip - 0.1))
            eng.cyl(root @ T(0, hip + br + 0.5 - (low + 0.5) / 2, 0) @ S(1.0, low + 0.5, 0.68), 0.82, 0.86 + flare * 0.5, top, sides=16)
            dots = (255, 232, 170) if kind == "woman" else (255, 210, 224)
            for j, (dx, dy) in enumerate(((-.45, 1.55), (.4, 1.3), (-.2, .95), (.5, .65), (-.52, .45), (.08, .42), (.15, 1.62))):
                eng.ball(tpoint(torso, (dx, dy, 0.455)), 0.055 * s, dots, cast=False)
        else:
            eng.box(torso @ T(0, 0.99, 0), (1.86, 1.94, 0.96), top, r=0.2)
            eng.box(torso @ T(0, 0.08, 0), (1.8, 0.26, 0.99), tuple(int(v * 0.7) for v in pants), r=0.08)
            eng.box(torso @ T(0.42, 1.28, 0.49), (0.44, 0.4, 0.06), tuple(min(255, int(v * 1.18)) for v in top), r=0.02)
        eng.box(torso @ T(0, 1.94, 0), (0.58, 0.34, 0.54), tuple(int(v * 0.86) for v in skin), r=0.1)
        # ---- head ----
        hs = c["head"]
        hM = torso @ T(0, 1.96, 0) @ Ry(head[0]) @ Rx(head[1]) @ Rz(head[2]) @ T(0, hs / 2, 0)
        eng.box(hM, (hs, hs * 0.98, hs * 0.94), skin, r=0.27)
        key = ("face", who, eyes, brows, mouth, bool(tears > 0.2), (round(look[0], 1), round(look[1], 1)))
        tex = eng.texture(key, lambda: face_image(who, eyes, brows, mouth, tears > 0.2, look))
        eng.quad(hM @ T(0, -0.01, hs * 0.47 + 0.006) @ S(hs * 0.94, hs * 0.94, 1), tex)
        if tears > 0.2:
            for side in (-1, 1):
                for j in range(2):
                    ph = (t * 0.75 + j * 0.5 + (0.27 if side > 0 else 0)) % 1.0
                    p = tpoint(hM, (side * hs * (0.22 + 0.04 * ph), -0.1 * hs - ph * ph * 0.5 * hs, hs * 0.49))
                    rad = 0.032 * s * (0.7 + 0.5 * tears)
                    eng.ball(p, (rad, rad * 1.5, rad), (176, 222, 255), emis=0.5, cast=False, gloss=1.0)
        hr = lambda x, y, z, sx, sy, sz, r=0.16: eng.box(hM @ T(x * hs, y * hs, z * hs), (sx * hs, sy * hs, sz * hs), hair, r=r)
        hr(0, 0.45, -0.03, 1.07, 0.24, 1.05, 0.2)
        hr(0, 0.12, -0.44, 1.07, 0.7, 0.24, 0.18)
        if kind == "man":
            hr(-0.5, 0.27, -0.08, 0.12, 0.34, 0.76, 0.06)
            hr(0.5, 0.27, -0.08, 0.12, 0.34, 0.76, 0.06)
            hr(-0.22, 0.43, 0.45, 0.5, 0.17, 0.14, 0.07)
            hr(0.26, 0.45, 0.45, 0.46, 0.13, 0.14, 0.06)
            hr(0.06, 0.59, 0.05, 0.62, 0.16, 0.7, 0.1)
        else:
            hr(-0.24, 0.44, 0.44, 0.58, 0.17, 0.17, 0.08)
            hr(0.3, 0.44, 0.44, 0.46, 0.15, 0.17, 0.07)
            for side in (-1, 1):
                hr(side * 0.52, 0.08, -0.06, 0.15, 0.78 if kind == "woman" else 0.56, 0.72, 0.08)
        if kind == "woman":
            hr(0, -0.35, -0.47, 1.02, 1.0, 0.2, 0.12)
        if kind == "girl":
            sway = math.sin(t * 2.4) * 0.03
            for side in (-1, 1):
                eng.ball(tpoint(hM, (side * 0.66 * hs + sway, 0.05 * hs, -0.12 * hs)), (0.22 * s * hs, 0.3 * s * hs, 0.22 * s * hs), hair)
                eng.ball(tpoint(hM, (side * 0.56 * hs, 0.27 * hs, -0.1 * hs)), 0.1 * s * hs, (255, 214, 60))
    # ---- arms ----
    hands = []
    head_m = None
    if body:
        head_m = hM
        if band:
            eng.box(hM @ T(0, 0.31 * hs, 0), (hs * 1.12, hs * 0.19, hs * 1.1), (244, 242, 236), r=0.08)
    if arms:
        for side, spec in ((-1, lh), (1, rh)):
            if spec is None:
                continue
            target = hand(spec, side, t) if isinstance(spec, str) else np.asarray(spec, float)
            w = 0.62 if kind != "man" else 0.7
            sh = np.array([side * ((1.62 if dress else 1.86) / 2 + w / 2 - 0.08), 1.66, 0.0])
            pole = (side * 1.0, -0.55, -0.35) if not isinstance(spec, str) or spec not in ("flex", "wave") else (side * 0.4, -1, 0)
            elbow, end = ik(sh, target, 0.94, 0.96, pole)
            segment(eng, torso, sh, elbow, w + 0.08, w + 0.08, top, extra=0.24)
            mid = elbow + (end - elbow) * 0.78
            segment(eng, torso, elbow, mid, w - 0.08, w - 0.08, skin)
            eng.box(torso @ T(*end), (w, 0.56, w), skin, r=0.22)
            hands.append(tpoint(torso, end))
    return dict(torso=torso, root=root, hands=hands, head=head_m)
