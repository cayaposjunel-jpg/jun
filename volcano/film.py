"""Timeline: which scene is on screen, the transitions between them and captions."""
import numpy as np

from pixel import H, W, bayer, c, grid, puff, push, smooth, text, text_width
from scenes import DURATION, SCENES, rand, scene_4

FPS = 30

# The narrator. `start` is when the line begins (seconds); `captions` splits the
# same words into on-screen chunks.
NARRATION = [
    (0.6, "On a quiet island, something is waking. The ground shakes, and dark smoke rises from the peak.",
     ["ON A QUIET ISLAND,|SOMETHING IS WAKING.", "THE GROUND SHAKES, AND|DARK SMOKE RISES|FROM THE PEAK."]),
    (7.4, "Deep below lies a chamber of magma: molten rock, full of dissolved gas, slowly building pressure.",
     ["DEEP BELOW LIES A|CHAMBER OF MAGMA:", "MOLTEN ROCK, FULL OF|DISSOLVED GAS,", "SLOWLY BUILDING|PRESSURE."]),
    (14.3, "As magma rises, the pressure drops. Gas escapes into bubbles that swell, pushing it upward, faster.",
     ["AS MAGMA RISES,|THE PRESSURE DROPS.", "GAS ESCAPES INTO|BUBBLES THAT SWELL,", "PUSHING IT UPWARD,|FASTER."]),
    (22.0, "Then, it erupts! Expanding gas shatters the magma, blasting ash, rock and glowing lava high into the sky.",
     ["THEN, IT ERUPTS!", "EXPANDING GAS|SHATTERS THE MAGMA,", "BLASTING ASH, ROCK|AND GLOWING LAVA|HIGH INTO THE SKY."]),
    (30.6, "Lava pours down the slopes, burning forests and burying land. Where it meets the sea, the water boils into steam.",
     ["LAVA POURS DOWN|THE SLOPES,", "BURNING FORESTS|AND BURYING LAND.", "WHERE IT MEETS THE SEA,|THE WATER BOILS|INTO STEAM."]),
    (39.5, "Ash spreads on the wind. It is not soot, but tiny shards of rock and glass, darkening the sky and covering everything.",
     ["ASH SPREADS ON|THE WIND.", "IT IS NOT SOOT, BUT|TINY SHARDS OF|ROCK AND GLASS,", "DARKENING THE SKY AND|COVERING EVERYTHING."]),
    (48.8, "At last, the eruption calms. The lava cools and hardens into brand new rock.",
     ["AT LAST,|THE ERUPTION CALMS.", "THE LAVA COOLS AND|HARDENS INTO|BRAND NEW ROCK."]),
    (55.2, "Over the years, rain and roots turn it into rich soil. Life returns.",
     ["OVER THE YEARS,|RAIN AND ROOTS TURN IT|INTO RICH SOIL.", "LIFE RETURNS."]),
]


def _scene_at(index, t):
    start, fn = SCENES[index]
    return fn(t - start)


def _transition(i, t):
    """Frame near the cut into scene i (i >= 1)."""
    cut = SCENES[i][0]
    half = {3: 0.22}.get(i, 0.38)
    k = smooth(cut - half, cut + half, t)
    if i == 3:  # white-hot flash into the eruption
        flash = max(0.0, 1 - abs(t - cut) / half) if t < cut else max(0.0, 1 - (t - cut) / 0.55)
        img = _scene_at(2 if t < cut else 3, t)
        return img * (1 - flash) + c("#fff3c8") * flash
    a, b = _scene_at(i - 1, t), _scene_at(i, t)
    if i == 2:  # climbing from the chamber up into the conduit
        return push(b, a, 1 - k)
    if i == 4:  # tilt down the mountain
        return push(a, b, k)
    if i == 5:  # ash wipe
        out = (a if t < cut else b).copy()
        cover = 1 - abs(k - 0.5) * 2
        r = rand(171, 90, 3)
        for j in range(90):
            x = r[j, 0] * (W + 60) - 30 + (k - 0.5) * 120
            y = r[j, 1] * (H + 60) - 30
            puff(out, x, y, (26 + r[j, 2] * 40) * cover * 1.7, c("#1c1a20"), c("#7a6c6a"),
                 alpha=min(1.0, cover * 1.5), seed=j)
        return out
    xx, yy = grid()
    noise = (rand(173, W * H // 16, 1).reshape(H // 4, W // 4))
    noise = np.kron(noise, np.ones((4, 4)))
    mix = noise * 0.35 + (yy / H) * 0.65
    edge = k * 1.1 - mix
    out = np.where((edge > 0)[..., None], b, a)
    if i in (6, 7):
        out[(edge > 0) & (edge < 0.025)] += 70
    return out


def caption(img, t):
    for n, (start, _, chunks) in enumerate(NARRATION):
        length = CAPTION_LENGTHS[n]
        if not start <= t < start + length + 0.15:
            continue
        total = sum(len(s) for s in chunks)
        acc = start
        for k, chunk in enumerate(chunks):
            dur = length * len(chunk) / total
            if t < acc + dur or k == len(chunks) - 1:
                lines = chunk.split("|")
                wide = max(text_width(s, 2) for s in lines) + 20
                y0 = 548 - len(lines) * 10
                box = img[y0 - 8:y0 + len(lines) * 20 + 2, (W - wide) // 2:(W + wide) // 2]
                box *= 0.38
                for j, s in enumerate(lines):
                    text(img, s, W / 2, y0 + j * 20, 2)
                return
            acc += dur


# Spoken length of each line in seconds; audio.py overwrites these with the real ones.
CAPTION_LENGTHS = [5.8, 6.1, 6.3, 7.0, 6.4, 7.5, 4.7, 4.1]

_BAYER = None


COVER_HOLD, COVER_END = 0.4, 0.75  # the film opens on its thumbnail, then dissolves


def cover_art(t=0.0):
    """The thumbnail: the eruption with a big title. Animated, so it can open the film.

    Text stays inside the middle 3:4 of the frame, which profile grids keep.
    """
    img = np.array(scene_4(5.0 + t, boat=False), np.float32)
    rows = np.arange(H, dtype=np.float32)
    for mid, half in ((120, 74), (500, 66)):  # soft shade behind each block of text
        shade = np.clip(1.5 - 1.5 * np.abs(rows - mid) / half, 0, 1) * 0.62
        img *= (1 - shade)[:, None, None]
    text(img, "WHAT HAPPENS", W / 2, 84, 4)
    text(img, "WHEN A VOLCANO", W / 2, 124, 3)
    text(img, "ERUPTS?", W / 2, 474, 7, c("#ffd23a"))
    return img


def frame(t, captions=True):
    """The finished 360x640 uint8 RGB frame at time t."""
    global _BAYER
    index = max(i for i, (start, _) in enumerate(SCENES) if start <= t + 1e-9)
    img = None
    for i in range(1, len(SCENES)):
        cut = SCENES[i][0]
        if cut - 0.38 < t < cut + (0.56 if i == 3 else 0.38):
            img = _transition(i, t)
    if img is None:
        img = _scene_at(index, t)
    img = np.array(img, np.float32)
    if t < COVER_END:
        k = smooth(COVER_HOLD, COVER_END, t)
        img = cover_art(t) * (1 - k) + img * k
    # soft vignette
    xx, yy = grid()
    v = ((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2
    img *= (1 - np.clip(v - 0.12, 0, 1) * 0.75)[..., None]
    if captions:
        caption(img, t)
    fade = smooth(DURATION - 0.35, DURATION, t)
    img *= 1 - fade
    if _BAYER is None:
        _BAYER = bayer()[..., None]
    # ordered-dither colour quantisation keeps the whole film in one pixel-art style
    step = 7.0
    img = np.floor(img / step + _BAYER * 0.9 + 0.5) * step
    return np.clip(img, 0, 255).astype(np.uint8)
