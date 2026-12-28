"""65-75 s: the whole body turns, the glow dies away, and the closing words."""
import math

from PIL import Image

import timeline
from engine import stage, turntable
from engine.core import H, W, glow, shake, smooth, tint, vignette


def render(t):
    age = t - 65.0
    img = Image.new("RGBA", (W, H), (3, 2, 7, 255))
    life = 1 - smooth(70.2, 73.2, t)          # the light in the body going out
    phase, length = timeline.beat_phase(t)
    beat = math.exp(-phase / length * 6) if t < timeline.FINAL_HIT else 0.0
    glow(img, W / 2, H * 0.44, 430, "#781018", 0.8 * life * (0.85 + 0.15 * beat))
    angle = 2 * math.pi * smooth(0.0, 7.6, age) * 0.96 + 2 * math.pi * 0.04 * smooth(0.0, 10.0, age)
    view = turntable.Turn(angle, 1.19 + 0.012 * age, cy=H * 0.49)
    body = 1 - 0.9 * smooth(70.6, 73.6, t)
    turntable.halo(img, view, t, life)
    turntable.skin(img, view, body)
    turntable.organs(img, view, beat, body)
    turntable.nerves(img, view, t, 0.75 * body)
    glow(img, view.cx, view.p(0, 80)[1], 100, "#ff3a10", 0.42 * life)
    glow(img, view.cx, view.p(0, 270)[1], 150, "#ff2a08", 0.45 * life * (0.7 + 0.3 * beat))
    stage.embers(img, t, int(70 * life), seed=1200)
    tint(img, "#000000", smooth(71.6, 73.8, t) * 0.75)
    shown = smooth(timeline.FINAL_TEXT, timeline.FINAL_TEXT + 0.8, t)
    if shown > 0:
        band = Image.new("RGBA", (W, 250), (0, 0, 0, int(150 * shown)))
        img.alpha_composite(band, (0, 596))
        stage.title(img, ["YOUR BODY IS NOT", "BUILT TO SURVIVE"], 626, 5, alpha=shown, step=15)
        stage.title(img, ["*EXTREME HEAT.*"], 738, 6, alpha=smooth(timeline.FINAL_TEXT + 0.7, timeline.FINAL_TEXT + 1.3, t))
    hit = t - timeline.FINAL_HIT
    if 0 <= hit < 0.7:
        img = shake(img, t, 11 * (1 - hit / 0.7))
        tint(img, "#ff2a10", 0.35 * (1 - hit / 0.35) if hit < 0.35 else 0.0)
    stage.cut_flash(img, t, 65.0, "#000000", 0.6)
    return vignette(img, 0.45)
