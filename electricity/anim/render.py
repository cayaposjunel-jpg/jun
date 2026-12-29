"""Frame compositor + video writer.  python render.py stills t1 t2 ...  |  video out.mp4 [t0 t1]"""
import os, sys, subprocess, numpy as np
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from engine import Renderer, W, H, translate
import world, scenes, pixfont
from timeline import *

HERE = os.path.dirname(os.path.abspath(__file__))
FD = os.path.join(HERE, "..", "fonts", "")
SCALE = int(os.environ.get("SCALE", "1"))      # 1 = 1080p, 2 = 4K
@lru_cache(None)
def font(name, size): return ImageFont.truetype(FD+name, size)

class Film:
    def __init__(self):
        R = self.R = Renderer(W*SCALE, H*SCALE, SCALE)
        ws, info = world.build_world(R); hs, hd = world.build_hall(R); ps = world.build_pipe(R); us, ud = world.build_house(R)
        self.sets = dict(world=ws, hall=hs, pipe=ps, house=us)
        self.models = {**hd, **ud, "arrow_blue": world.build_arrow(R,(60,185,255)), "arrow_orange": world.build_arrow(R,(255,150,30),0.45)}
        self.A = info
        self.caps = caption_times(os.path.join(HERE, "..", "tts"))

    def raw(self, fr):
        fr = dict(fr)
        fr["dyn"] = [(self.models[m], M) for m, M in fr.get("dyn", [])]
        return self.R.render(self.sets[fr["set"]], fr)

    def project(self, VP, p):
        c = VP @ np.array([*p, 1.0])
        if c[3] <= 0.1: return None
        return ((c[0]/c[3]+1)/2*W, (1-c[1]/c[3])/2*H)

    def frame(self, t, captions=True, overlay=True):
        i = max(k for k in range(8) if STARTS[k] <= t + 1e-9)
        lt = t - STARTS[i]
        fr = scenes.SCENES[i](lt, self.A)
        fr["time"] = t
        img, VP = self.raw(fr)
        im = Image.fromarray(img).convert("RGBA")
        if fr.get("underwater", 0) > 0:
            u = fr["underwater"]
            tint = np.zeros((H, W, 4), np.uint8); tint[...,:3] = (10,84,128); 
            tint[...,3] = (np.linspace(0.30, 0.62, H)*255*u).astype(np.uint8)[:,None]
            im.alpha_composite(Image.fromarray(tint).resize(im.size))
        ov = Image.new("RGBA", (W,H), (0,0,0,0)); d = ImageDraw.Draw(ov)
        if overlay:
            for lb in fr.get("labels", []):
                if lb["a"] <= 0.01: continue
                p = self.project(VP, lb["anchor"])
                if p: self.label(ov, p, lb)
            if "inset" in fr and fr["inset"] > 0.01: self.inset(ov, fr["inset"], fr["inset_t"])
            if "meter" in fr and fr["meter"][1] > 0.01: self.meter(ov, *fr["meter"])
            if "volt" in fr and fr["volt"][1] > 0.01: self.volt(ov, *fr["volt"])
            if captions and 0 < i < 7: self.badge(ov, i, lt)
            for key in ("title", "title2"):
                tt = fr.get(key)
                if tt and tt["a"] > 0.01: self.title(ov, tt)
            if captions: self.caption(ov, t)
        im.alpha_composite(ov if SCALE == 1 else ov.resize(im.size, Image.NEAREST))
        # transitions
        fade = 0.0; col = (6,10,20)
        if i > 0 and lt < 0.38: fade = 1 - lt/0.38
        if i < 7 and DUR[i]-lt < 0.38: fade = 1 - (DUR[i]-lt)/0.38
        if i == 6 and abs(lt - scenes.HOUSE_AT) < 0.35: fade = 1 - abs(lt-scenes.HOUSE_AT)/0.35
        fade = max(fade, fr.get("fadeout", 0.0))
        out = im.convert("RGB")
        if fade > 0.002: out = Image.blend(out, Image.new("RGB", out.size, col), min(1.0, fade))
        return out

    # -------------------------------------------------------- overlay pieces
    def panel(self, d, box, a, edge=(90,205,255), fill=(10,18,36)):
        x0,y0,x1,y1 = [int(v) for v in box]; A = lambda v: int(v*a)
        d.rectangle([x0+6,y0+8,x1+6,y1+8], fill=(0,0,0,A(90)))
        d.rectangle([x0+6,y0,x1-6,y1], fill=(*fill,A(215))); d.rectangle([x0,y0+6,x1,y1-6], fill=(*fill,A(215)))
        d.rectangle([x0+6,y0,x1-6,y0+5], fill=(*edge,A(255)))

    def label(self, ov, p, lb):
        a = lb["a"]; f2 = font("pixelify-sans-500.ttf", 30)
        layer = Image.new("RGBA", (W,H), (0,0,0,0)); d = ImageDraw.Draw(layer)
        w1 = pixfont.width(lb["title"], 5); w2 = d.textlength(lb["sub"], font=f2) if lb["sub"] else 0
        bw = int(max(w1,w2)) + 48; bh = 104 if lb["sub"] else 70
        cx = np.clip(p[0]+lb["dx"], bw/2+30, W-bw/2-30); cy = np.clip(p[1]+lb["dy"], bh/2+120, H-bh/2-190)
        bx = (cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2)
        px, py = np.clip(p[0],10,W-10), np.clip(p[1],10,H-10)
        d.line([(px,py),(cx,cy)], fill=(255,255,255,230), width=5)
        d.rectangle([px-11,py-11,px+11,py+11], fill=(255,255,255,255)); d.rectangle([px-6,py-6,px+6,py+6], fill=(*lb["color"],255))
        self.panel(d, bx, 1.0, edge=lb["color"])
        pixfont.draw(d, (cx, bx[1]+39), lb["title"], 5, (255,255,255,255))
        if lb["sub"]: d.text((cx, bx[1]+78), lb["sub"], font=f2, fill=(186,214,240,255), anchor="mm")
        self.comp(ov, layer, a)

    def comp(self, ov, layer, a):
        if a < 0.999:
            al = np.asarray(layer.getchannel("A"), np.float32)*a
            layer.putalpha(Image.fromarray(al.astype(np.uint8)))
        ov.alpha_composite(layer)

    def badge(self, ov, i, lt):
        a = scenes.fade(lt, 0.3, 4.2)
        if a <= 0.01: return
        layer = Image.new("RGBA", (W,H), (0,0,0,0)); d = ImageDraw.Draw(layer)
        tw = pixfont.width(NAMES[i], 5)
        x = 54 - int((1-a)*60)
        self.panel(d, (x, 46, x+tw+150, 118), 1.0, edge=(255,200,70))
        d.rectangle([x+16,62,x+78,104], fill=(255,200,70,255))
        pixfont.draw(d, (x+47,83), str(i+1), 5, (20,24,40,255))
        pixfont.draw(d, (x+104,83), NAMES[i], 5, (255,255,255,255), "lm")
        self.comp(ov, layer, a)

    def caption(self, ov, t):
        for t0, t1, text in self.caps:
            if t0 <= t < t1:
                d = ImageDraw.Draw(ov); f = font("pixelify-sans-600.ttf", 46)
                w = d.textlength(text, font=f); cy = H-78
                d.rectangle([W/2-w/2-28, cy-40, W/2+w/2+28, cy+40], fill=(6,10,22,185))
                d.text((W/2, cy), text, font=f, fill=(255,255,255,255), anchor="mm", stroke_width=2, stroke_fill=(0,0,0,255))
                return

    def title(self, ov, tt):
        a = tt["a"]; px = max(4, tt["size"]//8)
        px = min(px, int((W-140)/max(pixfont.width(l, 1) for l in tt["lines"])))
        layer = Image.new("RGBA", (W,H), (0,0,0,0)); d = ImageDraw.Draw(layer)
        y = H*tt["y"] + (1-a)*30
        for n, line in enumerate(tt["lines"]):
            cy = y + n*px*9.4
            out = max(3, px//3); depth = max(3, int(px*0.55))
            for dx in (-out, 0, out):
                for dy in (-out, 0, out):
                    pixfont.draw(d, (W/2+dx, cy+dy), line, px, (10,16,42,255))
            for k in range(depth+out, 0, -1):           # extruded voxel letters
                pixfont.draw(d, (W/2+k*0.6, cy+k), line, px, (24,44,100,255) if k <= depth else (10,16,42,255))
            top, bot = np.array((255,255,255)), np.array((255,190,56) if n else (150,220,255))
            x0 = int(round(W/2 - pixfont.width(line, px)/2)); y0 = int(round(cy - 3.5*px))
            for gx, gy in pixfont.cells(line, px):      # per-voxel shading
                c = (top + (bot-top)*(gy/(6*px))).astype(int)
                bx, by = x0+gx, y0+gy; e = max(1, px//6)
                d.rectangle([bx, by, bx+px-1, by+px-1], fill=(*c,255))
                d.rectangle([bx, by+px-e, bx+px-1, by+px-1], fill=(*(c*0.82).astype(int),255))
                d.rectangle([bx+px-e, by, bx+px-1, by+px-1], fill=(*(c*0.90).astype(int),255))
        glow = layer.filter(ImageFilter.GaussianBlur(16))
        self.comp(ov, glow, a*0.55); self.comp(ov, layer, a)

    def inset(self, ov, a, t):
        """Cross-section: why stored water has potential energy."""
        layer = Image.new("RGBA", (W,H), (0,0,0,0)); d = ImageDraw.Draw(layer)
        x0, y0, x1, y1 = W-700, 50, W-50, 470
        self.panel(d, (x0,y0,x1,y1), 1.0)
        f2 = font("pixelify-sans-600.ttf", 30)
        pixfont.draw(d, ((x0+x1)/2, y0+40), "POTENTIAL ENERGY", 4, (255,255,255,255))
        B = 16
        base = y0+370
        def blk(cx, cy, col):
            d.rectangle([x0+40+cx*B, base-(cy+1)*B, x0+40+(cx+1)*B-2, base-cy*B-2], fill=col)
        for cx in range(12):
            for cy in range(3, 16): blk(cx, cy, (44,126,204,255) if (cx*3+cy+int(t*3))%7 else (86,166,232,255))
        for cy in range(0, 17):
            for cx in range(12, 14 + max(0,(12-cy)//3)): blk(cx, cy, (188,186,176,255))
        for cx in range(0, 36):
            for cy in range(-1, 3 if cx < 12 else 0): blk(cx, cy, (112,86,66,255))
        pts = [(x0+40+12.5*B, base-5*B), (x0+40+27*B, base-2*B)]
        d.line(pts, fill=(96,120,150,255), width=22)
        for k in range(6):
            u = (t*0.6 + k/6) % 1
            px = pts[0][0]+(pts[1][0]-pts[0][0])*u; py = pts[0][1]+(pts[1][1]-pts[0][1])*u
            d.rectangle([px-6,py-6,px+6,py+6], fill=(150,215,255,255))
        tx, ty = x0+40+29*B, base-2*B
        d.rectangle([tx-34,ty-34,tx+34,ty+34], fill=(70,82,104,255))
        for k in range(4):
            an = t*4 + k*np.pi/2
            d.line([(tx,ty),(tx+28*np.cos(an), ty+28*np.sin(an))], fill=(255,200,70,255), width=9)
        hx = x0+40+22*B; top, bot = base-16*B, base-2*B
        d.line([(hx,top),(hx,bot)], fill=(255,214,80,255), width=6)
        for yy, s in ((top,1),(bot,-1)): d.polygon([(hx,yy),(hx-13,yy+s*20),(hx+13,yy+s*20)], fill=(255,214,80,255))
        for xx in range(int(x0+40+12*B), int(hx), 24): d.line([(xx,top),(xx+12,top)], fill=(255,214,80,200), width=4)
        pixfont.draw(d, (hx+24, (top+bot)/2-24), "HEIGHT", 4, (255,214,80,255), "lm")
        d.text((hx+24, (top+bot)/2+16), "higher = more", font=f2, fill=(186,214,240,255), anchor="lm")
        d.text((hx+24, (top+bot)/2+48), "stored energy", font=f2, fill=(186,214,240,255), anchor="lm")
        d.text((tx, ty+58), "turbine", font=f2, fill=(255,255,255,255), anchor="mm")
        self.comp(ov, layer, a)

    def meter(self, ov, k, a):
        layer = Image.new("RGBA", (W,H), (0,0,0,0)); d = ImageDraw.Draw(layer)
        x0, y0 = W-590, 54
        self.panel(d, (x0, y0, x0+540, y0+200), 1.0)
        for row, (name, v, col) in enumerate((("POTENTIAL", 1-0.85*k, (255,200,70)), ("KINETIC", 0.12+0.88*k, (80,200,255)))):
            y = y0+38+row*84
            pixfont.draw(d, (x0+30, y), name+" ENERGY", 4, (255,255,255,255), "lm")
            n = int(round(v*20))
            for j in range(20):
                d.rectangle([x0+30+j*24, y+22, x0+30+j*24+19, y+48], fill=(*col,255) if j < n else (60,72,100,255))
        self.comp(ov, layer, a)

    def volt(self, ov, k, a):
        layer = Image.new("RGBA", (W,H), (0,0,0,0)); d = ImageDraw.Draw(layer)
        x0, y0 = W-590, 54
        self.panel(d, (x0, y0, x0+540, y0+186), 1.0, edge=(255,210,70))
        f2 = font("pixelify-sans-600.ttf", 30)
        pixfont.draw(d, (x0+30, y0+38), "VOLTAGE", 4, (255,255,255,255), "lm")
        n = int(round(3 + k*17))
        for j in range(20):
            hh = 14 + j*2.4
            col = (255, int(230-j*6), 60, 255) if j < n else (60,72,100,255)
            d.rectangle([x0+30+j*24, y0+118-hh, x0+30+j*24+19, y0+118], fill=col)
        d.text((x0+30, y0+150), "higher voltage  =  less energy lost", font=f2, fill=(186,214,240,255), anchor="lm")
        self.comp(ov, layer, a)

if __name__ == "__main__":
    film = Film()
    mode = sys.argv[1]
    if mode == "stills":
        for t in map(float, sys.argv[2:]):
            os.makedirs(os.path.join(HERE, "..", "stills"), exist_ok=True)
            film.frame(t).save(os.path.join(HERE, "..", "stills", f"{t:05.1f}.jpg"), quality=90)
    else:
        out = sys.argv[2]; t0 = float(sys.argv[3]); t1 = float(sys.argv[4])
        n0, n1 = int(round(t0*FPS)), int(round(t1*FPS))
        p = subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W*SCALE}x{H*SCALE}","-r",str(FPS),"-i","-",
                              "-c:v","libx264","-preset","fast","-crf","19","-pix_fmt","yuv420p","-threads","2",out], stdin=subprocess.PIPE)
        for n in range(n0, n1):
            p.stdin.write(film.frame(n/FPS).tobytes())
            if n % 150 == 0: print(n, flush=True)
        p.stdin.close(); p.wait()
