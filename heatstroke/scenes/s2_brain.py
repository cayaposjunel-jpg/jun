"""10-22 s: through the skull to the brain, its neurons, and confusion outside."""
import math

from PIL import ImageDraw

import timeline
from engine import brain, desert, people, stage
from engine.core import Cam, Shape, flat, glow, lerp, noise, shake, smooth, tint, vignette
from engine.font import label

HALO = "#5a1018"


def _backdrop(t, heat):
    img = stage.backdrop(t, halo=HALO, mote="#a0403c", rise=26)
    brain.heat_aura(img, t, heat)
    return img


def _skull(t):
    img = _backdrop(t, 0.25)
    brain.skull_profile(img, t, smooth(10.5, 11.5, t))
    if t > 11.2:
        brain.vessel_flow(img, t, 0.84)
    stage.embers(img, t, 50)
    return stage.camera(img, 280, lerp(500, 430, smooth(10, 11.6, t)), 1.0 + 0.3 * smooth(10, 11.6, t))


def _brain(t, start, seizure=0.0):
    heat = 0.35 + 0.65 * smooth(timeline.S2_BRAIN, timeline.S2_NEURONS, t)
    img = _backdrop(t, heat)
    img.alpha_composite(brain.lateral_brain())
    brain.vessel_flow(img, t * (1 + heat))
    glow(img, 250, 390, 180, "#ff6a10", 0.35 * heat * (0.6 + 0.4 * math.sin(t * 7)))
    if seizure:
        d = ImageDraw.Draw(img)
        for b in range(7):
            k = int(t * 14) * 11 + b * 17
            x, y = 110 + noise(k) * 340, 290 + noise(k + 1) * 240
            pts = [(x, y)]
            for s in range(6):
                x, y = x + (noise(k + s * 3 + 2) - 0.5) * 80, y + (noise(k + s * 3 + 3) - 0.5) * 70
                pts.append((x, y))
            d.line(pts, fill=(255, 250, 190, 255), width=3)
            glow(img, pts[0][0], pts[0][1], 48, "#ffe070", 0.85)
    stage.embers(img, t, int(40 + 60 * heat), seed=200)
    zoom = 1.0 + 0.07 * (t - start)
    img = stage.camera(img, 275 + 26 * math.sin((t - start) * 0.5), 450, zoom)
    if start == timeline.S2_BRAIN:
        cam = Cam(275, 450, zoom, 275, 450)
        for i, (name, part, tag) in enumerate((("CEREBRAL CORTEX", (190, 300), (150, 186)),
                                               ("CEREBELLUM", (440, 596), (440, 700)),
                                               ("BRAINSTEM", (306, 690), (130, 700)))):
            label(img, cam.p(*part), tag, name, t - (start + 0.6 + i * 0.5), "#ffc0a0", 2)
    return img


def _neurons(t):
    chaos = smooth(timeline.S2_NEURONS + 0.6, timeline.S2_STUMBLE - 0.3, t)
    img = stage.backdrop(t, top="#0a0518", mid="#1c0a34", bottom="#08030f", halo="#4a1450", mote="#6a3c90", rise=10)
    glow(img, 270, 460, 420, "#ff3a10", 0.5 * chaos)
    brain.neurons(img, t, timeline.NEURON_FIRES, chaos)
    stage.embers(img, t, int(20 + 80 * chaos), seed=400)
    age = t - timeline.S2_NEURONS
    img = stage.camera(img, 270 + 40 * math.sin(age * 0.7), 470 + 30 * math.cos(age * 0.9), 1.25 - 0.08 * age,
                       angle=2.5 * math.sin(age * 0.8))
    img = shake(img, t, 7 * chaos)
    return stage.rim(img, "#ff2a10", 0.6 * chaos)


def _stumble(t):
    img = desert.landscape(t, scroll=900 + 30 * math.sin(t))
    sway = math.sin((t - timeline.S2_STUMBLE) * 4.6)
    fall = smooth(timeline.STUMBLES[-1], timeline.S2_SEIZE, t)
    cam = Cam(180, 390, 1.08, 270 + 46 * sway, 520 + 100 * fall)
    flat_shadow = Shape().oval(270 + 46 * sway, 915 + 40 * fall, 110, 20)
    flat(img, flat_shadow, "#2a0c0c", 0.45)
    people.figure(img, cam, t)
    img = img.rotate(-9 * sway * (0.5 + fall) - 20 * fall, center=(270, 920), fillcolor=(40, 12, 14, 255))
    desert.dust(img, t)
    img = stage.haze(img, t, 300, 640, 4)
    img = stage.double_vision(img, t, 0.35 + 0.45 * smooth(18.6, 20.0, t))
    img = stage.camera(img, 270, 470, 1.12 + 0.1 * (t - timeline.S2_STUMBLE))
    return stage.rim(img, "#ff1a08", 0.65 + 0.25 * sway)


def render(t):
    if t < timeline.S2_BRAIN:
        img = _skull(t)
        stage.subtitle(img, t, [(10.1, 11.6, ["INSIDE THE SKULL"])])
        stage.cut_flash(img, t, 10.0, "#ff5a20", 0.35)
    elif t < timeline.S2_NEURONS:
        img = _brain(t, timeline.S2_BRAIN)
        stage.subtitle(img, t, [(12.6, 15.6, ["THE BRAIN IS HIGHLY", "SENSITIVE TO *HEAT*"])], y=786)
    elif t < timeline.S2_STUMBLE:
        img = _neurons(t)
        stage.subtitle(img, t, [(15.8, 18.6, ["HEAT DISRUPTS THE", "BRAIN'S *SIGNALS*"])])
        stage.cut_flash(img, t, timeline.S2_NEURONS, "#ffffff", 0.2)
    elif t < timeline.S2_SEIZE:
        img = _stumble(t)
        stage.subtitle(img, t, [(18.6, 20.4, ["*CONFUSION*", "LOSS OF BALANCE"])])
        stage.cut_flash(img, t, timeline.S2_STUMBLE, "#ffffff", 0.2)
    else:
        seizing = 1.0 if t < 21.5 else 0.0
        img = _brain(t, timeline.S2_SEIZE, seizing)
        img = shake(img, t, 9 * seizing)
        img = stage.rim(img, "#ff2a10", 0.6)
        stage.subtitle(img, t, [(20.0, 22.0, ["SEIZURES, COLLAPSE", "AND POSSIBLE *LASTING*", "*BRAIN INJURY*"])], y=780)
        stage.cut_flash(img, t, timeline.S2_SEIZE, "#ffffff", 0.2)
        tint(img, "#000000", smooth(21.6, 22.0, t) * 0.9)
    stage.temperature_chip(img, t)
    return vignette(img, 0.4)
