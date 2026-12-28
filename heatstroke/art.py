"""8-bit pixel-art frames for the 42C documentary. Canvas is 180x320, scaled 6x."""
import math
import numpy as np
from PIL import Image, ImageDraw

W, H = 180, 320
rng = np.random.default_rng(42)
BAYER = (np.array([[0,8,2,10],[12,4,14,6],[3,11,1,9],[15,7,13,5]]) + .5) / 16
BAYER_FULL = np.tile(BAYER, (H // 4 + 1, W // 4 + 1))[:H, :W]
YY, XX = np.mgrid[0:H, 0:W].astype(float)

FONT = {
 'A':"01110 10001 10001 11111 10001 10001 10001",'B':"11110 10001 11110 10001 10001 10001 11110",
 'C':"01110 10001 10000 10000 10000 10001 01110",'D':"11110 10001 10001 10001 10001 10001 11110",
 'E':"11111 10000 11110 10000 10000 10000 11111",'F':"11111 10000 11110 10000 10000 10000 10000",
 'G':"01110 10001 10000 10111 10001 10001 01110",'H':"10001 10001 11111 10001 10001 10001 10001",
 'I':"11111 00100 00100 00100 00100 00100 11111",'J':"00111 00010 00010 00010 00010 10010 01100",
 'K':"10001 10010 11100 10010 10001 10001 10001",'L':"10000 10000 10000 10000 10000 10000 11111",
 'M':"10001 11011 10101 10101 10001 10001 10001",'N':"10001 11001 10101 10011 10001 10001 10001",
 'O':"01110 10001 10001 10001 10001 10001 01110",'P':"11110 10001 10001 11110 10000 10000 10000",
 'Q':"01110 10001 10001 10001 10101 10010 01101",'R':"11110 10001 10001 11110 10100 10010 10001",
 'S':"01111 10000 01110 00001 00001 00001 11110",'T':"11111 00100 00100 00100 00100 00100 00100",
 'U':"10001 10001 10001 10001 10001 10001 01110",'V':"10001 10001 10001 10001 10001 01010 00100",
 'W':"10001 10001 10001 10101 10101 11011 10001",'X':"10001 01010 00100 00100 00100 01010 10001",
 'Y':"10001 01010 00100 00100 00100 00100 00100",'Z':"11111 00010 00100 01000 10000 10000 11111",
 '0':"01110 10011 10101 10101 11001 10001 01110",'1':"00100 01100 00100 00100 00100 00100 01110",
 '2':"01110 10001 00001 00110 01000 10000 11111",'3':"11110 00001 01110 00001 00001 10001 01110",
 '4':"00010 00110 01010 10010 11111 00010 00010",'5':"11111 10000 11110 00001 00001 10001 01110",
 '6':"01110 10000 11110 10001 10001 10001 01110",'7':"11111 00001 00010 00100 01000 01000 01000",
 '8':"01110 10001 01110 10001 10001 10001 01110",'9':"01110 10001 10001 01111 00001 00001 01110",
 '.':"00000 00000 00000 00000 00000 00000 00100",':':"00000 00100 00000 00000 00000 00100 00000",
 '?':"01110 10001 00001 00110 00100 00000 00100",'!':"00100 00100 00100 00100 00100 00000 00100",'-':"00000 00000 00000 01110 00000 00000 00000",
 '\'':"00100 00100 00000 00000 00000 00000 00000",'°':"01100 10010 01100 00000 00000 00000 00000",
 '+':"00000 00100 00100 11111 00100 00100 00000",' ':"00000 00000 00000 00000 00000 00000 00000"}

def text(d, s, y, col, scale=1, x=None, outline=(0,0,0)):
    w = len(s) * 6 * scale - scale
    x = (W - w) // 2 if x is None else x
    for off, c in [((-1,0),outline),((1,0),outline),((0,-1),outline),((0,1),outline),((1,1),outline),((0,0),col)]:
        for i, ch in enumerate(s):
            for r, row in enumerate(FONT.get(ch, FONT[' ']).split()):
                for k, b in enumerate(row):
                    if b == '1':
                        px, py = x + i*6*scale + k*scale + off[0], y + r*scale + off[1]
                        d.rectangle([px, py, px+scale-1, py+scale-1], fill=c)

def lerp(a, b, t):
    t = min(max(t, 0), 1)
    return tuple(int(a[i] + (b[i]-a[i])*t) for i in range(3))
def ramp(t, a, b): return min(max((t-a)/(b-a), 0), 1)

def gradient(stops):
    """Dithered vertical gradient through (y, colour) stops."""
    a = np.zeros((H, W, 3), np.uint8); a[:] = stops[-1][1]
    for (y0, c0), (y1, c1) in zip(stops, stops[1:]):
        for y in range(y0, y1):
            f = (y-y0)/(y1-y0)
            a[y] = np.where((BAYER_FULL[y] < f)[:, None], c1, c0)
    return Image.fromarray(a)

def shade(img, mask_fn, pal, light=(-.6,-.8), outline=(20,6,16), tex=None):
    """Fill a shape with 4 dithered shades and a 1px outline."""
    m = Image.new('1', (W, H), 0); mask_fn(ImageDraw.Draw(m))
    m = np.array(m, bool)
    if not m.any(): return m
    ys, xs = np.nonzero(m)
    nx = (XX - (xs.min()+xs.max())/2) / max(1, (xs.max()-xs.min())/2)
    ny = (YY - (ys.min()+ys.max())/2) / max(1, (ys.max()-ys.min())/2)
    v = 1.6 + (nx*light[0] + ny*light[1])*1.5 - (nx*nx+ny*ny)*.45
    if tex is not None: v = v + tex
    idx = np.clip(np.floor(v + BAYER_FULL), 0, 3).astype(int)
    a = np.array(img)
    a[m] = np.array(pal, np.uint8)[idx][m]
    inner = m & np.roll(m,1,0) & np.roll(m,-1,0) & np.roll(m,1,1) & np.roll(m,-1,1)
    a[m & ~inner] = outline
    img.paste(Image.fromarray(a))
    return m

def glow(img, x, y, r, col, k=1.0):
    d2 = ((XX-x)**2 + (YY-y)**2) / (r*r)
    f = np.clip(1-d2, 0, 1) * k
    f = np.floor(f*5 + BAYER_FULL) / 5
    a = np.array(img, float) + f[..., None]*np.array(col, float)
    img.paste(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)))

def bezier(p0, p1, p2, t):
    u = 1-t
    return (u*u*p0[0]+2*u*t*p1[0]+t*t*p2[0], u*u*p0[1]+2*u*t*p1[1]+t*t*p2[1])
def curve(p0,p1,p2,n=24): return [bezier(p0,p1,p2,i/n) for i in range(n+1)]

def cell(d, x, y, r, col, core):
    d.ellipse([x-r, y-r*.75, x+r, y+r*.75], fill=col, outline=(40,0,10))
    d.ellipse([x-r*.4, y-r*.3, x+r*.4, y+r*.3], fill=core)

def panel(d, x0, y0, x1, y1, edge=(120,230,255)):
    d.rectangle([x0,y0,x1,y1], fill=(8,6,18), outline=edge)
    d.rectangle([x0+2,y0+2,x1-2,y1-2], outline=(40,40,70))

def caption(d, t, items):
    """items: (start, end, line1, line2). Typed out like a game dialogue box."""
    for a, b, l1, l2 in items:
        if a <= t < b:
            panel(d, 6, 272, 173, 303)
            n = int((t-a)*36)
            for s, y, n0 in ((l1, 278, 0), (l2, 291, len(l1))):
                part = s[:max(0, n-n0)]
                if part: text(d, part, y, (255,240,200), x=(W-len(s)*6)//2)

def temp_value(t):
    for a, b, v0, v1 in [(0,2.5,37,37),(2.5,4,37,39),(4.8,5.8,39,40),(6.6,8,40,42)]:
        if a <= t < b: return v0 + (v1-v0)*ramp(t,a,b)
    return 37 if t < 2.5 else 39 if t < 4.8 else 40 if t < 6.6 else 42

def hud(d, v, t):
    panel(d, 6, 6, 173, 36, (255,200,80))
    col = (90,230,120) if v < 38.5 else (255,200,60) if v < 40 else (255,60,50)
    text(d, "CORE TEMP", 11, (200,200,230), x=12)
    text(d, f"{v:.0f}°C", 11, col, 2, x=122)
    for i in range(20):
        on = i < int((v-36)/6*20 + .001)
        d.rectangle([12+i*5, 25, 15+i*5, 31], fill=col if on else (40,30,50))

# ---------------------------------------------------------------- body figure
ORG = {'brain':(90,62),'heart':(96,124),'lungs':(78,120),'liver':(80,148),'kidneys':(101,162),'nerves':(90,190)}

def silhouette(d, dx=0, sx=1.0):
    X = lambda x: 90 + (x-90)*sx + dx
    def E(x0,y0,x1,y1): d.ellipse([X(x0),y0,X(x1),y1], fill=1)
    def L(pts, w):
        pts = [(X(x),y) for x,y in pts]; ww = max(2,int(w*max(sx,.5)))
        d.line(pts, fill=1, width=ww, joint='curve')
        for x,y in pts: d.ellipse([x-ww/2,y-ww/2,x+ww/2,y+ww/2], fill=1)
    E(72,42,108,88); d.rectangle([X(83),82,X(97),100], fill=1)
    d.polygon([(X(x),y) for x,y in [(62,98),(118,98),(112,140),(108,168),(114,188),(66,188),(72,168),(68,140)]], fill=1)
    L([(65,103),(52,145),(44,190)], 12); L([(115,103),(128,145),(136,190)], 12)
    L([(78,185),(75,230),(72,272)], 17); L([(102,185),(105,230),(108,272)], 17)

def organs(img, lit, t, sx=1.0):
    X = lambda x: 90 + (x-90)*sx
    def P(pts): return lambda d: d.polygon([(X(x),y) for x,y in pts], fill=1)
    def El(x0,y0,x1,y1): return lambda d: d.ellipse([X(x0),y0,X(x1),y1], fill=1)
    d = ImageDraw.Draw(img)
    for side in (-1,1):
        d.line([(X(90),112),(X(90+side*14),135),(X(90+side*16),185),(X(90+side*17),268)], fill=(190,40,70))
        d.line([(X(90),104),(X(90+side*26),108),(X(90+side*38),148),(X(90+side*44),186)], fill=(70,110,210))
    d.line([(X(90),74),(X(90),190)], fill=(230,220,110))
    for i in range(8):
        y = 100+i*11
        d.line([(X(90),y),(X(78),y+7)], fill=(150,140,80)); d.line([(X(90),y),(X(102),y+7)], fill=(150,140,80))
    shade(img, P([(86,106),(74,110),(68,132),(72,144),(86,138)]), [(110,40,80),(170,70,110),(225,110,140),(255,160,180)])
    shade(img, P([(94,106),(106,110),(112,132),(108,144),(96,138)]), [(110,40,80),(170,70,110),(225,110,140),(255,160,180)])
    beat = 1 + (1 if (t*2.2)%1 < .18 else 0)
    shade(img, El(89-beat,116-beat,103+beat,132+beat), [(100,0,20),(170,10,40),(230,40,60),(255,120,110)])
    shade(img, P([(68,143),(100,142),(96,152),(78,162),(70,158)]), [(70,20,15),(120,40,25),(165,65,40),(205,100,60)])
    for x in (76,98):
        shade(img, El(x,155,x+9,172), [(80,15,30),(135,30,50),(185,55,70),(230,100,100)])
    for i,y in enumerate(range(172,186,5)):
        d.line([(X(80),y),(X(100),y+(i%2)*3),(X(82),y+4)], fill=(235,150,120), width=3)
    shade(img, El(76,45,104,70), [(130,50,90),(195,90,125),(235,135,160),(255,190,200)])
    for k in range(4):
        d.arc([X(79+k*5),49+k%2*6,X(90+k*5),62+k%2*6], 180, 20, fill=(120,40,80))
    pos = {'lungs':[(78,124),(102,124)],'kidneys':[(80,164),(102,164)],'nerves':[(90,100),(90,185)]}
    for name, k in lit.items():
        if k > 0:
            for x,y in pos.get(name, [ORG[name]]):
                glow(img, X(x), y, 17, (170,120,30), k*(.75+.25*math.sin(t*5)))

def body(img, t, lit, sx=1.0, edge=(80,220,255), fill=(16,34,62)):
    m = shade(img, lambda d: silhouette(d, 0, sx), [fill]*4, outline=edge)
    a = np.array(img)
    scan = m & ((YY.astype(int) + int(t*20)) % 9 == 0)
    a[scan] = np.clip(a[scan].astype(int) + 22, 0, 255)
    img.paste(Image.fromarray(a))
    organs(img, lit, t, sx)

# ---------------------------------------------------------------- scenes
GRAINS = rng.random((140, 3))
SKY = gradient([(0,(120,30,60)),(70,(220,70,40)),(140,(250,130,40)),(212,(255,205,90))])

def walker(d, x, y, t, tired, phase):
    s = math.sin(phase); bob = int(abs(math.cos(phase))*2); lean = int(tired*9)
    hip = (x, y-22-bob); sh = (x+lean, y-40-bob+int(tired*4)); O = (30,14,24)
    def limb(a, b, c, col, w=4):
        d.line([a,b,c], fill=O, width=w+2); d.line([a,b,c], fill=col, width=w)
    for sg, col in ((-1,(40,50,110)),(1,(60,80,160))):
        ph = phase + (0 if sg > 0 else math.pi)
        foot = (x + math.sin(ph)*(10-tired*5), y - max(0, math.cos(ph))*(5-tired*3))
        limb(hip, ((hip[0]+foot[0])/2+3, (hip[1]+foot[1])/2), foot, col, 5)
        d.rectangle([foot[0]-2, foot[1]-2, foot[0]+4, foot[1]+1], fill=O)
    limb(sh, (sh[0]-6*s*(1-tired)-2, sh[1]+10), (sh[0]-9*s*(1-tired), sh[1]+19), (190,130,90), 3)
    limb(hip, hip, sh, (40,170,160), 10)
    limb(sh, (sh[0]+6*s*(1-tired)+2, sh[1]+10), (sh[0]+9*s*(1-tired)+3, sh[1]+19), (235,175,125), 3)
    hx, hy = sh[0]+2+int(tired*3), sh[1]-10+int(tired*3)
    d.ellipse([hx-8,hy-9,hx+8,hy+8], fill=(235,175,125), outline=O)
    d.chord([hx-9,hy-11,hx+9,hy+4], 160, 355, fill=(70,35,30), outline=O)
    d.rectangle([hx+3,hy-1,hx+4,hy if tired > .6 else hy+1], fill=O)
    if tired > .35: d.rectangle([hx+1,hy+3,hx+6,hy+4], fill=(240,90,80))
    d.line([hx+3,hy+5,hx+6,hy+5], fill=O)
    return hx, hy

def scene_desert(t):
    img = SKY.copy(); d = ImageDraw.Draw(img)
    glow(img, 132, 72, 52, (110,90,30))
    for i in range(12):
        a = i*math.pi/6 + t*.4
        d.line([132+math.cos(a)*20, 72+math.sin(a)*20, 132+math.cos(a)*(27+3*math.sin(t*6+i)), 72+math.sin(a)*(27+3*math.sin(t*6+i))], fill=(255,230,120))
    shade(img, lambda m: m.ellipse([117,57,147,87], fill=1), [(255,190,60),(255,215,90),(255,240,140),(255,252,210)], outline=(255,170,50))
    d = ImageDraw.Draw(img)
    for base, col, amp, spd in ((200,(150,55,70),34,3),(214,(110,40,55),20,8)):
        for x in range(W):
            u = x + t*spd
            y = base - amp*abs(math.sin(u/37)) - 8*abs(math.sin(u/11))
            d.line([x, y, x, 230], fill=col)
    ground = gradient([(214,(225,140,55)),(260,(190,95,40)),(319,(110,50,30))])
    img.paste(ground.crop((0,214,W,H)), (0,214)); d = ImageDraw.Draw(img)
    for k in range(5):
        x = (k*83 - t*18) % 260 - 40; y = 224 + (k*37) % 30
        for seg in [((x,y),(x,y-34)),((x,y-20),(x-12,y-32)),((x,y-27),(x+11,y-40)),((x-12,y-32),(x-13,y-41)),((x+11,y-40),(x+18,y-43))]:
            d.line(seg, fill=(70,30,25), width=2)
    for k in range(40):
        x = (k*47 - t*30) % 190 - 5; y = 232 + (k*29) % 85
        d.line([x,y,x+2+k%4,y], fill=(150,70,35))
    tired = ramp(t, 2, 8)
    phase = 2*math.pi*(1.7*t - .08*t*t)
    d.ellipse([52,254,110,262], fill=(130,60,35))
    hx, hy = walker(d, 78, 258, t, tired, phase)
    big = img.crop((hx-30, hy-12, hx+40, hy+58))  # trail of sweat
    for k in range(int(2+tired*8)):
        u = (t*1.3 + k*.37) % 1
        x = hx - 6 - (k%3)*4 + (14 if k%4 == 0 else 0); y = hy - 6 + u*u*46
        d.rectangle([x,y,x+1,y+2], fill=(150,230,255)); d.point((x,y-1), fill=(255,255,255))
    for g in GRAINS:
        x = (g[0]*W - t*(40+g[2]*90)) % W; y = 200 + g[1]*118 + math.sin(t*3+g[2]*9)*3
        d.point((x,y), fill=(255,225,150))
    a = np.array(img)                                   # heat shimmer
    for y in range(120, 246):
        a[y] = np.roll(a[y], int(round(math.sin(y*.35 + t*7)*(1 + tired))), axis=0)
    return Image.fromarray(a)

def scene_scan(t):
    """Zoom target: the transparent anatomical figure."""
    img = gradient([(0,(6,4,20)),(319,(22,8,40))]); d = ImageDraw.Draw(img)
    for y in range(40, H, 20): d.line([0,y,W,y], fill=(24,22,60))
    for x in range(10, W, 20): d.line([x,40,x,H], fill=(24,22,60))
    body(img, t, {'brain':ramp(t,9,10)})
    return img

BRAIN = [(34,150),(38,122),(52,104),(72,92),(98,90),(122,97),(140,112),(150,134),(148,158),(136,172),(118,176),(108,188),(92,186),(84,174),(64,178),(44,170)]
FOLDS = [[(rng.uniform(46,140), rng.uniform(100,166)) for _ in range(1)][0] for _ in range(30)]
NEUR = [(22,70),(60,56),(112,62),(160,80),(16,132),(166,150),(26,200),(70,214),(124,206),(158,224),(96,232)]
LINKS = [(0,1),(1,2),(2,3),(0,4),(3,5),(4,6),(6,7),(7,10),(10,8),(8,9),(5,9),(1,4)]

def scene_brain(t):
    u = t - 10; heat = ramp(u, 1, 9)
    img = gradient([(0,(14,4,30)),(160,lerp((30,12,60),(80,10,20),heat)),(319,(10,2,16))])
    d = ImageDraw.Draw(img)
    d.ellipse([14,66,166,226], outline=(150,140,190)); d.ellipse([17,69,163,223], outline=(80,70,120))
    for i,(a,b) in enumerate(LINKS):
        p0, p2 = NEUR[a], NEUR[b]; p1 = ((p0[0]+p2[0])/2+((i%3)-1)*16, (p0[1]+p2[1])/2+((i%2)*2-1)*14)
        d.line(curve(p0,p1,p2), fill=(70,60,140))
        q = (u*(.5+heat*1.6) + i*.31) % 1
        if heat > .4 and int(u*7+i) % 5 == 0: continue
        x,y = bezier(p0,p1,p2,q); d.rectangle([x-1,y-1,x+1,y+1], fill=(255,240,140) if heat<.6 else (255,150,80))
    for i,(x,y) in enumerate(NEUR):
        fire = math.sin(u*(3+i%4*2*(1+heat)) + i*2) > .8
        for k in range(6):
            a = k*1.05+i
            d.line([x,y,x+math.cos(a)*9,y+math.sin(a)*9,x+math.cos(a+.5)*13,y+math.sin(a+.5)*13], fill=(120,100,210) if not fire else (255,230,150))
        d.ellipse([x-3,y-3,x+3,y+3], fill=(255,255,220) if fire else (170,130,240))
    pal = [lerp((130,50,100),(130,20,20),heat), lerp((190,90,135),(215,50,20),heat), lerp((232,135,165),(255,120,30),heat), lerp((255,190,205),(255,215,90),heat)]
    pulse = 1 + .02*heat*math.sin(u*11)
    shp = lambda m: m.polygon([(90+(x-90)*pulse, 138+(y-138)*pulse) for x,y in BRAIN], fill=1)
    m = shade(img, shp, pal, tex=.7*np.sin(XX*.33+3*np.sin(YY*.17))*np.sin(YY*.31+2*np.sin(XX*.13)))
    d = ImageDraw.Draw(img)
    for i,(x,y) in enumerate(FOLDS):
        if m[int(y),int(x)]:
            a0 = (i*67)%360; d.arc([x-9,y-7,x+9,y+7], a0, a0+190, fill=lerp((110,35,85),(120,15,10),heat))
    for i,(p0,p1,p2) in enumerate([((96,186),(92,150),(52,120)),((96,186),(100,140),(132,116)),((94,170),(70,150),(46,150)),((97,160),(120,146),(142,148)),((95,150),(92,120),(82,100))]):
        d.line(curve(p0,p1,p2), fill=(200,20,50))
        for k in range(3):
            x,y = bezier(p0,p1,p2,(u*.6+k/3+i*.1)%1); d.rectangle([x-1,y-1,x,y], fill=(255,110,110))
    shade(img, lambda q: q.ellipse([104,166,142,192], fill=1), pal, tex=.8*(YY.astype(int)%4<1))
    shade(img, lambda q: q.polygon([(90,180),(106,182),(102,216),(94,216)], fill=1), pal)
    glow(img, 90, 138, 80, (120,35,0), heat*(.55+.25*math.sin(u*8)))
    d = ImageDraw.Draw(img)
    for s, at, y in (("CONFUSION",3,232),("SEIZURES",5.5,244),("NEUROLOGICAL DAMAGE",8,256)):
        if u > at:
            x = int((1-ramp(u,at,at+.35))*-180) + (W-len(s)*6)//2
            text(d, s, y, (255,90,70) if u-at < .5 else (255,220,120), x=x)
    a = np.array(img)
    if u > 6:                                            # distorted vision
        k = ramp(u, 6, 10)
        for y in range(40, 228):
            a[y] = np.roll(a[y], int(round(math.sin(y*.12+u*6)*3*k)), axis=0)
        r = np.roll(a[40:228,:,0], int(3*k), axis=1); a[40:228,:,0] = r
    if int(u*9) % 13 == 0 and u > 2:
        y = (int(u*9)*53) % 180 + 50; a[y:y+5] = np.roll(a[y:y+5], 14, axis=1)
    return Image.fromarray(a)

def heart_rate(u): return 1.5 + 1.4*ramp(u, 0, 11)

def beats(u):
    n = 0.0
    for i in range(int(u*100)): n += heart_rate(i/100)/100
    return n

_HB = np.concatenate([[0], np.cumsum([heart_rate(i/100)/100 for i in range(2000)])])

def ecg_y(ph, wild):
    p = ph % 1
    v = 0
    if .10 < p < .18: v = 3*math.sin((p-.10)/.08*math.pi)
    elif .28 < p < .31: v = -4
    elif .31 <= p < .36: v = 20
    elif .36 <= p < .40: v = -7
    elif .55 < p < .70: v = 6*math.sin((p-.55)/.15*math.pi)
    return v + wild*3*math.sin(ph*37)

def monitor(d, u_now, y0, col, phase_of, wild=0, label="", val=""):
    panel(d, 10, y0-24, 169, y0+16, col)
    for x in range(20, 169, 14): d.line([x,y0-21,x,y0+13], fill=(20,40,30))
    pts = []
    for x in range(14, 166):
        tt = u_now - (165-x)/70
        pts.append((x, y0 - ecg_y(phase_of(max(tt,0)), wild)*.8))
    d.line(pts, fill=col)
    text(d, label, y0-20, col, x=15); text(d, val, y0-20, col, x=165-len(val)*6)

def scene_heart(t):
    u = t - 22
    img = gradient([(0,(30,0,14)),(150,(70,6,30)),(319,(18,0,10))]); d = ImageDraw.Draw(img)
    for i in range(7):
        d.arc([-20,44+i*26,200,120+i*26], 200, 340, fill=(110,40,55), width=2)
    ph = _HB[min(int(u*100), 1999)]
    sq = max(0, math.sin((ph%1)*math.pi*2.4)) if ph%1 < .42 else 0
    s = 1.04 - .09*sq
    S = lambda pts: [(90+(x-90)*s, 118+(y-118)*s) for x,y in pts]
    red = [(95,0,25),(165,12,42),(222,40,58),(255,125,105)]; blue = [(20,20,80),(40,50,140),(70,90,200),(130,160,240)]
    for pts, pal, w in (([(100,90),(100,56),(128,50),(140,76)],red,13),([(72,90),(68,48)],blue,11),([(88,88),(84,62),(50,58)],blue,10)):
        shade(img, lambda m: m.line(S(pts), fill=1, width=w, joint='curve'), pal)
    shade(img, lambda m: m.polygon(S([(56,94),(76,80),(96,88),(116,80),(134,96),(138,120),(126,148),(104,170),(88,176),(68,158),(52,128),(50,108)]), fill=1), red)
    d = ImageDraw.Draw(img)
    for poly, col in (([(60,98),(76,90),(86,100),(84,114),(62,114)],(70,60,170)),([(96,100),(110,90),(128,100),(128,114),(98,116)],(215,45,60)),
                      ([(62,120),(86,120),(88,162),(72,148),(60,130)],(85,75,190)),([(96,121),(126,120),(118,144),(100,160),(94,144)],(235,60,65))):
        cx = sum(p[0] for p in poly)/len(poly); cy = sum(p[1] for p in poly)/len(poly)
        k = 1 - .25*sq
        d.polygon(S([(cx+(x-cx)*k, cy+(y-cy)*k) for x,y in poly]), fill=col, outline=(60,0,20))
        for j in range(4):
            x, y = S([(cx+math.cos(u*3+j*1.6)*6*k, cy+math.sin(u*3+j*1.6)*5*k)])[0]
            cell(d, x, y, 3, (255,80,80) if col[0]>150 else (130,120,240), (150,10,30))
    glow(img, 90, 120, 70, (60,0,10), .4+sq)
    d = ImageDraw.Draw(img)
    wide = ramp(u, 5, 9)
    h = int(7 + 8*wide)
    d.rectangle([0,194-h,W,194+h], fill=(120,8,30))
    d.line([0,194-h,W,194-h], fill=(255,110,110), width=2); d.line([0,194+h,W,194+h], fill=(255,110,110), width=2)
    for i in range(16):
        x = (i*29 + ph*46 + u*10) % 200 - 10; y = 194 + ((i*7)%3-1)*(h-5) + math.sin(u*5+i)*1.5
        cell(d, x, y, 6, (235,45,55), (140,8,30))
    if u > 5:
        text(d, "SKIN VESSELS WIDEN" , 213, (255,190,140))
        for x in (24, 90, 156):
            y = 172 - (u*14 + x) % 10
            d.line([x-3,y+4,x,y,x+3,y+4], fill=(255,180,60))
    wild = ramp(u, 8, 11)
    irr = lambda tt: _HB[min(int(tt*100),1999)] + wild*.22*math.sin(tt*7.3)
    monitor(d, u, 248, (255,80,70) if wild > .5 else (90,255,140), irr, wild, "ECG", f"{int(95+75*ramp(u,0,11))} BPM")
    if wild > .5 and int(u*3)%2 == 0: text(d, "IRREGULAR RHYTHM", 44, (255,90,70))
    return img

def cells_grid(img, u, dmg):
    d = ImageDraw.Draw(img)
    for r in range(5):
        for c in range(5):
            i = r*5+c
            x = 24 + c*34 + (r%2)*16 + math.sin(u*2+i)*1.5; y = 78 + r*33 + math.cos(u*2.3+i)*1.5
            k = ramp(dmg, (i*7%25)/30, (i*7%25)/30+.25)
            body_col = lerp((200,110,150),(120,60,60),k); rad = 15 + int(2*k*math.sin(u*9+i))
            pts = [(x+math.cos(a/10*6.283)*(rad+(k*4*((a*i)%3-1))), y+math.sin(a/10*6.283)*(rad+(k*3*((a+i)%3-1)))) for a in range(10)]
            d.polygon(pts, fill=body_col, outline=lerp((255,190,210),(255,120,40),k))
            d.ellipse([x-5,y-4,x+5,y+4], fill=lerp((90,50,150),(50,20,30),k))
            for j in range(3): d.point((x+math.cos(j*2+i)*9, y+math.sin(j*2+i)*8), fill=(255,230,160))
            if k > .5:
                d.line([x-8,y-6,x-2,y+1,x-6,y+8], fill=(30,0,10))
                for j in range(3):
                    q = (u*.8+j/3+i*.13)%1
                    d.point((x+math.cos(j*2.1+i)*(12+q*12), y+math.sin(j*2.1+i)*(12+q*12)), fill=(255,170,60))

def scene_organs(t):
    u = t - 35
    img = gradient([(0,(26,6,30)),(180,(60,14,30)),(319,(14,4,18))]); d = ImageDraw.Draw(img)
    for i in range(50):
        x = (i*37)%W; y = 40+(i*53 - u*9)%280
        d.point((x,y), fill=(130,60,90))
    names = []
    title = names.append
    if u < 3:                                             # liver + stomach
        title("LIVER")
        shade(img, lambda m: m.polygon([(20,100),(60,78),(128,80),(164,98),(150,120),(104,128),(76,158),(38,160),(20,132)], fill=1),
              [(60,16,14),(112,34,22),(160,58,36),(205,100,58)], tex=.5*np.sin(XX*.7)*np.sin(YY*.6))
        shade(img, lambda m: m.polygon([(96,142),(116,134),(146,146),(154,178),(140,206),(102,218),(74,208),(84,196),(108,194),(112,172),(96,160)], fill=1),
              [(120,40,60),(180,75,90),(225,115,120),(255,170,160)])
        d = ImageDraw.Draw(img)
        for k in range(5):
            d.line(curve((96,128),(60+k*14,100+k*5),(36+k*27,96+(k%2)*40)), fill=(90,10,30))
        glow(img, 72, 116, 44, (90,40,0), .5+.5*math.sin(u*7)); glow(img, 118, 182, 34, (90,30,0), .5+.5*math.sin(u*7+2))
        text(ImageDraw.Draw(img), "STOMACH", 224, (255,180,170))
    elif u < 5.5:                                         # intestines
        title("INTESTINES")
        path = []
        for r in range(7):
            xs = range(34,147,4) if r%2==0 else range(146,33,-4)
            path += [(x, 90+r*22+math.sin(x*.18+u*5+r)*4) for x in xs]
        for w, col in ((17,(70,20,40)),(14,(205,100,105)),(7,(240,150,140))):
            d = ImageDraw.Draw(img); d.line(path, fill=col, width=w, joint='curve')
        for k in range(14):
            x,y = path[int((u*30+k*14)%len(path))]; glow(img, x, y, 7, (80,70,0))
    elif u < 9:                                           # kidneys
        title("KIDNEYS")
        v = u - 5.5; slow = v - v*v*.1
        kid = [(52,86),(84,74),(116,86),(128,120),(122,158),(98,178),(66,174),(46,156),(68,138),(70,116),(46,108)]
        shade(img, lambda m: m.polygon(kid, fill=1), [(75,12,28),(130,28,48),(182,54,68),(228,100,98)])
        d = ImageDraw.Draw(img)
        for k in range(6):
            end = (84+math.cos(k*1.05-1.8)*32, 126+math.sin(k*1.05-1.8)*40)
            p = curve((52,128),(84,128),end); d.line(p, fill=(255,150,110))
            d.ellipse([end[0]-5,end[1]-5,end[0]+5,end[1]+5], outline=(255,220,120))
            x,y = p[int((slow*.9+k*.17)%1*24)]; d.rectangle([x-1,y-1,x+1,y+1], fill=(255,255,200))
        d.line([(0,122),(52,126)], fill=(220,30,50), width=7); d.line([(0,138),(52,132)], fill=(60,90,210), width=7)
        d.line([(56,134),(70,190),(62,226)], fill=(240,200,110), width=5)
        panel(d, 14, 196, 166, 262, (255,220,120))
        for k in range(7):                                # nephron close-up
            a = k*.9 + slow*3
            d.arc([28+math.cos(a)*8,214+math.sin(a)*7,54+math.cos(a)*8,240+math.sin(a)*7], 0, 300, fill=(230,50,60), width=2)
        d.line([(56,226),(74,210),(86,248),(100,212),(112,248),(130,214),(158,222)], fill=(240,200,110), width=3)
        for k in range(8):
            x = 58 + (slow*25+k*14)%100; cell(d, x, 204+(k%2)*52, 4, (235,45,55), (140,8,30))
        text(d, "BLOOD FLOW FALLS" , 184, (255,120,100))
    elif u < 12:                                          # cells
        title("CELLS"); cells_grid(img, u, ramp(u, 9.3, 11.8))
    else:                                                 # muscle
        title("MUSCLE")
        v = u - 12
        for r in range(8):
            y = 76 + r*24
            tw = math.sin(v*23+r*1.7) if math.sin(v*5+r*2.3) > .2 else 0
            pts_top = [(x, y - 8 - tw*4*math.sin(x/W*math.pi)) for x in range(0,W+9,9)]
            pts_bot = [(x, y + 8 + tw*4*math.sin(x/W*math.pi)) for x in range(W,-10,-9)]
            d.polygon(pts_top+pts_bot, fill=(170,40,55), outline=(70,8,24))
            for x in range(4, W, 9): d.line([x+tw*3,y-6,x+tw*3,y+6], fill=(235,110,110), width=3)
            for x in ((r*41+30)%150, (r*67+100)%160):
                if v > .4 + r*.2:
                    d.polygon([(x,y-10),(x+9,y-2),(x+4,y),(x+11,y+10),(x-1,y+3),(x+3,y)], fill=(30,4,14), outline=(255,150,50))
    if u >= 9:
        glow(img, 90, 160, 120, (50,8,0), .5+.5*math.sin(u*6))
    for b in range(4):
        if u > 3:
            x = (b*51+u*7)%170+5; y = 262 - (u*26+b*61)%200
            ImageDraw.Draw(img).ellipse([x-2,y-2,x+2,y+2], outline=(255,200,180))
    for s in names: text(ImageDraw.Draw(img), s, 44, (255,210,130), 2)
    return img

def scene_hospital(t):
    u = t - 50
    if u < 4:                                             # whole body overview
        img = scene_scan(t)
        names = ['brain','heart','lungs','liver','kidneys']
        organs(img, {n: ramp(u, i*.4, i*.4+.4) for i,n in enumerate(names)}, t)
        d = ImageDraw.Draw(img)
        glow(img, 90, 170, 110, (90,0,0), .5+.4*math.sin(u*6))
        text(ImageDraw.Draw(img), "EMERGENCY", 284, (255,70,60), 2)
        return img
    v = u - 4
    img = gradient([(0,(40,70,90)),(206,(70,120,135)),(319,(30,50,65))]); d = ImageDraw.Draw(img)
    for x in range(0,W,18): d.line([x,40,x,214], fill=(62,104,122))
    for y in range(52,214,18): d.line([0,y,W,y], fill=(62,104,122))
    d.rectangle([0,240,W,H], fill=(36,48,66))
    for x in range(-60,W+60,30): d.line([x,H,90+(x-90)*.6,240], fill=(52,68,90))
    temp = 42 - 3.2*ramp(v, 1.5, 10.5)
    hr = lambda tt: tt*(2.6 - 1.1*ramp(tt, 2, 11))
    monitor(d, v+2, 74, (90,255,140), hr, 0, "VITALS", f"{int(160-58*ramp(v,1,10))} BPM")
    lamp = (255,60,50) if int(v*2)%2 == 0 else (90,20,20)
    for x in (6,166): d.rectangle([x,96,x+8,104], fill=lamp, outline=(10,10,10))
    panel(d, 108, 100, 168, 128, (255,200,80))
    text(d, "TEMP", 104, (200,200,230), x=126); text(d, f"{temp:.1f}°C", 116, (255,90,70) if temp>40 else (255,200,60), x=120)
    d.line([30,104,30,226], fill=(200,210,220), width=2); d.rectangle([22,108,38,132], fill=(190,230,255), outline=(30,40,60))
    d.line([30,132,48,180,64,206], fill=(190,230,255))
    def medic(x, y, scrub, pour):
        d.rectangle([x-11,y-36,x+11,y+20], fill=scrub, outline=(12,30,40))
        d.ellipse([x-9,y-56,x+9,y-37], fill=(230,170,125), outline=(12,30,40))
        d.chord([x-10,y-59,x+10,y-42], 180, 360, fill=(230,245,250), outline=(12,30,40))
        d.rectangle([x-7,y-46,x+7,y-39], fill=(150,215,225))
        for ex in (x-4,x+3): d.rectangle([ex,y-50,ex+1,y-49], fill=(20,20,30))
        d.rectangle([x-2,y-30,x+1,y-21], fill=(255,255,255)); d.rectangle([x-5,y-27,x+4,y-24], fill=(255,255,255))
    bob = math.sin(v*6)*2
    medic(58, 188+bob, (40,150,140), False); medic(132, 188-bob, (60,110,180), True)
    shade(img, lambda m: m.polygon([(16,204),(164,204),(152,252),(28,252)], fill=1), [(120,140,165),(165,185,205),(205,222,235),(240,248,255)])
    d = ImageDraw.Draw(img)
    d.ellipse([46,183,66,203], fill=(235,165,130), outline=(30,14,24))
    d.chord([45,181,67,197], 150, 340, fill=(70,35,30))
    d.line([52,193,56,193], fill=(30,14,24)); d.line([60,193,63,193], fill=(30,14,24))
    water = [(18,204+math.sin(v*5)*1.5)] + [(x, 204+math.sin(x*.2+v*7)*2) for x in range(22,162,4)] + [(162,204), (153,246),(27,246)]
    d.polygon(water, fill=(50,150,220))
    d.line(water[:-3], fill=(200,240,255))
    for k in range(9):
        x = 30 + (k*31 + v*7)%116; y = 210 + (k*13)%28 + math.sin(v*4+k)*2
        d.rectangle([x,y,x+6,y+5], fill=(190,235,255), outline=(240,255,255))
    d.line([66,200,86,208,98,200], fill=(235,165,130), width=5)
    d.line([138,166,128,184,118,188], fill=(230,170,125), width=4)
    d.line([56,172,70,188,80,200], fill=(230,170,125), width=4)
    d.polygon([(104,178),(122,182),(118,198),(103,192)], fill=(180,190,200), outline=(20,30,40))
    for k in range(22):
        q = (v*1.8 + k/22)%1
        x = 104 - q*20 + math.sin(k*5)*2; y = 185 + q*q*22
        d.rectangle([x,y,x+1,y+2], fill=(170,230,255))
        if q > .85:
            d.point((x-4-(q-.85)*30, 204-(q-.85)*40), fill=(255,255,255)); d.point((x+4+(q-.85)*30, 204-(q-.85)*40), fill=(255,255,255))
    for x in (40,138): d.rectangle([x,252,x+6,262], fill=(90,100,120))
    return img

def scene_final(t):
    u = t - 65
    img = Image.new('RGB', (W,H), (0,0,0))
    a = u*.9
    sx = .55 + .45*abs(math.cos(a)) if u < 6.5 else 1.0 - .45*(1-abs(math.cos(6.5*.9)))*(1-ramp(u,6.5,7))
    red = ramp(u, 4.5, 6.5)
    lit = {n: ramp(u, .3+i*.6, .8+i*.6) for i,n in enumerate(['brain','heart','lungs','kidneys','liver','nerves'])}
    d = ImageDraw.Draw(img)
    for k in range(36):                                   # orbit ring sells the rotation
        q = k/36*6.283 + a*1.6
        d.point((90+math.cos(q)*70, 270+math.sin(q)*9), fill=(90,200,255) if math.sin(q)>0 else (40,80,120))
    body(img, t, lit, sx, lerp((80,220,255),(255,50,40),red), lerp((12,26,50),(70,6,10),red))
    glow(img, 90, 165, 130, (150,0,0), red*(.7+.3*math.sin(u*7)))
    fade = ramp(u, 6.6, 8)
    img = Image.fromarray((np.array(img)*(1-fade)).astype(np.uint8))
    d = ImageDraw.Draw(img)
    if u >= 7:
        text(d, "42°C CAN", 96, (255,60,45), 3)
        text(d, "BE DEADLY.", 124, (255,60,45), 3)
    if u >= 8:
        for i,s in enumerate(["YOUR BODY","HAS ITS","LIMITS."]):
            text(d, s, 170+i*22, (255,240,220), 2)
    return img

# ---------------------------------------------------------------- assembly
CAPS = [(.6,4.5,"A HOT DAY. SWEAT","TRIES TO COOL YOU"),(4.6,8.4,"HEAT BUILDS FASTER","THAN IT CAN ESCAPE"),
 (10.5,16,"THE BRAIN IS VERY","SENSITIVE TO HEAT"),(16.2,21.8,"SIGNALS MISFIRE.","DAMAGE CAN FOLLOW."),
 (22.5,28,"THE HEART RACES TO","MOVE HEAT TO SKIN"),(28.2,34.8,"HEAT + DEHYDRATION","CAN UPSET RHYTHM"),
 (35.4,40.4,"INFLAMMATION CAN","SPREAD EVERYWHERE"),(40.6,44,"KIDNEYS GET LESS","BLOOD AND STRUGGLE"),
 (44.2,49.8,"SEVERE HEAT CAN","DAMAGE MANY ORGANS"),(54.2,58.5,"HEATSTROKE: CALL","EMERGENCY SERVICES"),
 (58.7,64.8,"COOL FAST! COLD","WATER. DON'T WAIT.")]
SCENES = [(0,8.6,scene_desert),(8.6,10,scene_scan),(10,22,scene_brain),(22,35,scene_heart),(35,50,scene_organs),(50,65,scene_hospital),(65,75,scene_final)]
DURATION = 75.0
CUTS = [8.6,10,22,35,38,40.5,44,47,50,54,65]

def zoom(img, k, cx=90, cy=160):
    w, h = W/k, H/k
    x = min(max(cx-w/2, 0), W-w); y = min(max(cy-h/2, 0), H-h)
    return img.resize((W,H), Image.NEAREST, box=(x,y,x+w,y+h))

def frame(t):
    for a, b, fn in SCENES:
        if a <= t < b: break
    img = fn(t)
    if fn is scene_desert: img = zoom(img, 1+.12*ramp(t,0,7)+5*ramp(t,7.8,8.6)**2, 86, 225 - 10*ramp(t,7.8,8.6))
    elif fn is scene_scan: img = zoom(img, 1+9*ramp(t,9.3,10)**2, 90, 58) if t > 9.3 else zoom(img, 2.5-1.5*ramp(t,8.6,9.2))
    elif fn is scene_brain: img = zoom(img, 1.3-.3*ramp(t,10,11.5) + 3*ramp(t,21.3,22)**2, 90, 140)
    elif fn is scene_heart: img = zoom(img, 1.8-.8*ramp(t,22,23.2) + 2.5*ramp(t,34.3,35)**2, 90, 130)
    elif fn is scene_organs: img = zoom(img, 1.0+.04*((t-35)%3)/3 + 2*ramp(t,43.4,44)**2 + 2*ramp(t,49.4,50)**2, 90, 150)
    elif fn is scene_hospital and t >= 54: img = zoom(img, 1.6-.6*ramp(t,54,55.5), 90, 190)
    d = ImageDraw.Draw(img)
    if t < 8.6:
        v = temp_value(t); hud(d, v, t)
        if t > 6.8:                                       # slow red pulse (under 3 per second)
            k = .42*(.5+.5*math.sin((t-6.8)*2*math.pi*1.5))
            img = Image.blend(img, Image.new('RGB',(W,H),(255,0,0)), k); d = ImageDraw.Draw(img)
            text(d, "DANGER!", 52, (255,255,255), 3)
    elif t < 50: hud(d, 42, t)
    caption(d, t, CAPS)
    for c in CUTS:                                        # pixelate across cuts
        k = 1 - abs(t-c)/.25
        if k > 0 and c != 65:
            n = 1 + int(k*9)
            img = img.resize((W//n, H//n), Image.NEAREST).resize((W,H), Image.NEAREST)
    return img
