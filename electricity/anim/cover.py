"""Cover photos: ../cover.jpg (with play button) and ../cover_clean.jpg (opens the video)."""
import os, numpy as np
from PIL import Image, ImageDraw, ImageFilter
import pixfont, scenes, render
from timeline import STARTS
from engine import W, H

film = render.Film()
def shot(eye, tgt, fov, t=82.0):
    env = dict(scenes.SUNSET); env.update(exposure=1.0, sat=1.24, fog=0.0015, disc_dir=(-0.32,0.15,-0.94))
    fr = dict(set="world", eye=np.array(eye,float), tgt=np.array(tgt,float), fov=fov, env=env, time=t, energy=1.0, front=1e6, city=1.3,
              parts=np.concatenate([scenes.mist(t), scenes.spray(t), scenes.smoke(t, film.A["chimneys"]), scenes.energy_stream(9.0)]),
              lights=[((-14,14,40), (1.8,1.1,0.3), 34), ((-8,14,112), (1.8,1.1,0.3), 34)], shadow_center=(0,8,60), shadow_radius=130)
    img, _ = film.raw(fr)
    return Image.fromarray(img).convert("RGBA")

def compose(im, button=True):
    if im.size != (W,H): im = im.resize((W,H), Image.LANCZOS)
    # darken top and bottom so lettering reads
    y = np.arange(H)/H
    a = np.clip((0.30-y)/0.30, 0, 1)*140 + np.clip((y-0.72)/0.28, 0, 1)*210
    shade = np.zeros((H,W,4), np.uint8); shade[...] = (8,10,30,0); shade[...,3] = a.astype(np.uint8)[:,None]
    im.alpha_composite(Image.fromarray(shade))
    ov = Image.new("RGBA", (W,H), (0,0,0,0))
    film.title(ov, dict(lines=["HOW ELECTRICITY","IS GENERATED"], a=1.0, y=0.115, size=128))
    im.alpha_composite(ov)
    d = ImageDraw.Draw(im)
    def chip(cx, cy, text, px, bg, fg):
        w = pixfont.width(text, px) + px*10; h = px*13
        d.rectangle([cx-w/2+6, cy-h/2+8, cx+w/2+6, cy+h/2+8], fill=(0,0,0,255))
        d.rectangle([cx-w/2, cy-h/2, cx+w/2, cy+h/2], fill=bg)
        d.rectangle([cx-w/2, cy+h/2-px, cx+w/2, cy+h/2], fill=tuple(int(c*0.72) for c in bg[:3])+(255,))
        pixfont.draw(d, (cx, cy-px//2), text, px, fg)
    chip(W/2, H-105, "FROM FLOWING WATER TO YOUR HOME", 7, (255,196,56,255), (22,26,52,255))
    chip(W/2, H-210, "3D VOXEL ADVENTURE - 90 SECONDS", 4, (20,34,76,255), (200,232,255,255))
    if not button: return im.convert("RGB")
    # play button, drawn as blocks
    cx, cy, p = W//2, int(H*0.565), 12
    glow = Image.new("RGBA", (W,H), (0,0,0,0)); g = ImageDraw.Draw(glow)
    g.ellipse([cx-150, cy-150, cx+150, cy+150], fill=(0,0,0,170)); im.alpha_composite(glow.filter(ImageFilter.GaussianBlur(28)))
    d = ImageDraw.Draw(im)
    R = 9
    for gy in range(-R, R):
        for gx in range(-R, R):
            r = np.hypot(gx+0.5, gy+0.5)
            if r > R: continue
            col = (255,255,255,255) if r > R-1.5 else ((232,52,58,255) if gy < 2 else (196,36,52,255))
            d.rectangle([cx+gx*p, cy+gy*p, cx+(gx+1)*p-1, cy+(gy+1)*p-1], fill=col)
    for row, n in enumerate((2,4,6,8,8,6,4,2)):          # triangle
        for c in range(n):
            x, yy = cx-3*p + c*p, cy-4*p + row*p
            d.rectangle([x, yy, x+p-1, yy+p-1], fill=(255,255,255,255))
    return im.convert("RGB")

if __name__ == "__main__":
    base = shot((43,43,115), (-7,21,19), 50)
    out = os.path.join(render.HERE, "..")
    compose(base.copy()).save(os.path.join(out, "cover.jpg"), quality=93)
    compose(base.copy(), button=False).save(os.path.join(out, "cover_clean.jpg"), quality=93)
    print("covers saved")
