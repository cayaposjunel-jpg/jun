"""All voxel geometry: valley + dam + city, machine hall, penstock tunnel, house."""
import numpy as np
from engine import Boxes, voxel_mesh, norm, FLOATS

PAL = {
 1:((98,172,60),0,1), 2:((136,98,64),0,0), 3:((124,126,130),0,0), 4:((96,98,108),0,0), 5:((242,247,253),0,6),
 6:((192,189,178),0,2), 7:((150,148,142),0,2), 8:((62,64,72),0,0), 9:((200,182,130),0,0), 10:((108,76,46),0,4),
 11:((38,108,56),0,1), 12:((58,136,62),0,1), 14:((76,146,56),0,1), 15:((218,207,180),0,2), 16:((86,100,120),0,4),
 17:((74,126,176),0,3), 18:((52,66,86),0,3), 19:((140,156,172),0,3), 20:((206,150,72),0,3), 21:((66,76,92),0,2),
 22:((92,100,116),0,2), 23:((232,190,60),0,3), 24:((168,94,70),0,4), 25:((80,120,150),0,3),
}

X0,X1,Z0,Z1,NY = -96,96,-96,200,72
DAM_TOP = 26
def dam_z(y): return int(round(3 + (DAM_TOP - y)*0.48))
def river_c(z): return 13 + 5*np.sin((z-18)/25.0)
def river_h(z): return np.interp(z, [10,30,60,200], [11,6,4.6,4.6])
BAYS = [(4,8),(11,15),(18,22)]
SUB = (-8, 112)

def vnoise(x, z, s, seed):
    rng = np.random.default_rng(seed); L = rng.random((256,256))
    fx, fz = x/s, z/s; ix, iz = np.floor(fx).astype(int), np.floor(fz).astype(int)
    tx, tz = fx-ix, fz-iz; tx = tx*tx*(3-2*tx); tz = tz*tz*(3-2*tz)
    g = lambda a,b: L[a%256, b%256]
    return (g(ix,iz)*(1-tx)+g(ix+1,iz)*tx)*(1-tz) + (g(ix,iz+1)*(1-tx)+g(ix+1,iz+1)*tx)*tz

def water_quad(q, p0, p1, p2, p3, d=(0,0), kind=0):
    for p in (p0,p1,p2,p0,p2,p3): q.append((*p, *d, kind))

# ================================================================ WORLD
def build_world(R):
    g = np.zeros((X1-X0, NY, Z1-Z0), np.uint8)
    xs, zs = np.meshgrid(np.arange(X0,X1)+0.5, np.arange(Z0,Z1)+0.5, indexing="ij")
    w = np.interp(zs, [-96,-72,-45,-8,40,80,105,180,200], [3,24,42,30,31,36,52,54,32])
    d = np.abs(xs) - w
    n1, n2, n3 = vnoise(xs,zs,23,1), vnoise(xs,zs,9,2), vnoise(xs,zs,4,5)
    rise = np.where(d>0, d*1.15 + (n1*22-7 + n2*9-4)*np.clip(d/10,0,1), 0)
    rise += np.clip(-70-zs,0,None)*1.5
    h = np.floor(2 + np.clip(rise,0,54) + np.where(d>2, n3*2.2, 0)).astype(int)
    res = (zs < -2)
    h = np.where(res, np.maximum(3, h+1), h)
    # river channel
    riv = (zs > 12) & (np.abs(xs - river_c(zs)) < river_h(zs))
    h = np.where(riv, 1, h)
    bank = (zs > 12) & (np.abs(xs - river_c(zs)) < river_h(zs)+1.6) & ~riv & (h <= 3)
    Y = np.arange(NY)[None,:,None]; H = h[:,None,:]
    solid = Y < H
    g[solid] = 3
    g[solid & (n2[:,None,:] > 0.68)] = 4
    top = np.full(h.shape, 1, np.uint8)
    top[h > 24] = 14
    top[h + (n2*8).astype(int) > 45] = 3
    top[h + (n2*8).astype(int) > 56] = 5
    top[bank] = 9
    top[res & (h < 25)] = 9
    T = np.broadcast_to(top[:,None,:], g.shape)
    soft = np.isin(T, [1,14])
    g[solid & soft & (Y >= H-3)] = 2
    m = (Y == H-1); g[m] = T[m]
    g[solid & (T==5) & (Y >= H-3)] = 5

    def put(x0,x1,y0,y1,z0,z1,mat):
        g[x0-X0:x1-X0, y0:y1, z0-Z0:z1-Z0] = mat
    # ---- dam
    for y in range(0, DAM_TOP):
        zm = dam_z(y)
        put(-31,31, y,y+1, -2,zm, 6 if (y % 6) else 7)
        for side in (slice(-37-X0,-31-X0), slice(31-X0,37-X0)):
            s = g[side, y, -2-Z0:zm-Z0]; s[s==0] = 6
    put(-37,37, DAM_TOP-1,DAM_TOP, -1,2, 8)
    for a,b in BAYS: put(a,b, 22,DAM_TOP, -2, dam_z(22)+1, 0)
    for a,b in BAYS: put(a,b, 21,22, -2, dam_z(21), 7)
    # ---- intake tower
    put(-21,-5, 4,29, -7,-2, 6); put(-22,-4, 29,30, -8,-1, 16)
    # ---- penstocks (chunky voxel pipes)
    def pipe(a, b, rad, mat, ring):
        a, b = np.array(a,float), np.array(b,float); ab = b-a; L2 = ab@ab
        lo = np.floor(np.minimum(a,b)-rad-1).astype(int); hi = np.ceil(np.maximum(a,b)+rad+1).astype(int)
        I,J,K = np.meshgrid(*[np.arange(lo[i],hi[i]) for i in range(3)], indexing="ij")
        P = np.stack([I+.5,J+.5,K+.5],-1)
        t = np.clip(((P-a)@ab)/L2, 0, 1); dist = np.linalg.norm(P - (a+t[...,None]*ab), axis=-1)
        inside = dist < rad
        mats = np.where((t*np.sqrt(L2)) % 5.0 < 1.0, ring, mat)
        sub = g[lo[0]-X0:hi[0]-X0, lo[1]:hi[1], lo[2]-Z0:hi[2]-Z0]
        sub[inside] = mats[inside]
    for px in (-17.0,-9.0):
        pipe((px,18.5,5.0), (px,9.5,19.0), 2.0, 17, 18)
    # ---- powerhouse
    put(-23,-3, 2,10, 15,26, 15); put(-24,-2, 10,11, 14,27, 16); put(-22,-4, 11,12, 17,24, 16)
    for px in (-17.0,-9.0): pipe((px,13.0,13.5), (px,10.0,18.0), 2.0, 17, 18)
    # ---- transformer pad and substation pad
    put(-26,-3, 1,2, 30,43, 7)
    put(-17,1, 1,2, 105,118, 7)
    # ---- city roads
    for rx in (-27,-3,28):
        put(rx,rx+3, 1,2, 119,186, 8)
    for rz in (120,141,162):
        sub = g[-47-X0:47-X0, 1, rz-Z0:rz+3-Z0]; sub[sub>0] = 8
    # ---- trees
    rng = np.random.default_rng(11); placed = 0; taken = set()
    def tree(x,z):
        hh = h[x-X0, z-Z0]; th = int(rng.integers(2,4)); leaf = 11 if rng.random()<0.6 else 12
        put(x,x+1, hh,hh+th, z,z+1, 10)
        for k,(r,dy) in enumerate([(2,th),(2,th+1),(1,th+2),(1,th+3),(0,th+4)]):
            sub = g[x-r-X0:x+r+1-X0, hh+dy, z-r-Z0:z+r+1-Z0]
            sub[:] = leaf
            if r==2:
                for i in (0,-1):
                    for j in (0,-1): sub[i,j] = 0
    for _try in range(40000):
        if placed >= 1350: break
        x = int(rng.integers(X0+3, X1-3)); z = int(rng.integers(Z0+3, Z1-3))
        hh = h[x-X0, z-Z0]
        if hh > 42 or (x//4, z//4) in taken: continue
        if z < -2 and hh < 25: continue
        if -11 <= z <= 20 and abs(x) < 40: continue
        if -30 <= x <= 1 and 10 < z < 122: continue
        if abs(x-river_c(z)) < river_h(z)+4 and z > 10: continue
        if abs(x) < 50 and 100 < z < 190: continue
        tree(x,z); taken.add((x//4, z//4)); placed += 1
    meshes = [R.mesh(voxel_mesh(g, PAL, 1.0, (X0,0,Z0)))]

    # ---- far ring of big-block mountains
    S = 8
    fx, fz = np.meshgrid(np.arange(-320,320,S)+4, np.arange(-320,424,S)+4, indexing="ij")
    out = (np.abs(fx) > 96) | (fz < -96) | (fz > 200)
    dist = np.maximum.reduce([np.abs(fx)-96, -96-fz, fz-200, np.zeros_like(fx)])
    fh = (np.clip(dist*0.35+10,0,56) + vnoise(fx,fz,55,7)*44 - 14).clip(2,88)
    fh = np.where(out, fh//S, 0).astype(int)
    far = np.where(np.arange(12)[None,:,None] < fh[:,None,:], 4, 0).astype(np.uint8)
    for i,k in zip(*np.nonzero(fh)):
        t = fh[i,k]; far[i,t-1,k] = 5 if t >= 9 else (3 if t >= 7 else 14)
    meshes.append(R.mesh(voxel_mesh(far, PAL, S, (-320,0,-320))))

    # ================= fine details
    B = Boxes()
    steel, dsteel, rail = (150,164,180), (70,80,96), (214,218,222)
    # ground skirt so no gaps at the horizon
    B.add((0,-1.2,40), (900,1.0,900), (70,116,58))
    # crest rails and lamps
    for z in (-1.8, 2.6):
        B.add((0,27.0,z), (74,0.18,0.18), rail)
        for x in range(-36,37,2): B.add((x,26.5,z), (0.2,1.0,0.2), rail)
    B.add((13,25.7,0.3), (20,0.6,4.6), (168,165,156), mat=2)
    for x in range(-32,36,8):
        B.add((x,28.0,-1.6), (0.25,3.0,0.25), dsteel); B.add((x,29.6,-1.6), (0.7,0.45,0.7), (255,226,150), emis=0.35, lit=0.02)
    # spillway piers, gates
    for x in (3.4, 9.5, 16.5, 22.6):
        B.add((x,24.0,3.2), (1.6,8.0,6.4), (182,179,168), mat=2)
        B.add((x,28.3,1.0), (2.0,0.7,3.0), (92,104,122), mat=4)
    for a,b in BAYS:
        B.add(((a+b)/2,27.2,0.6), (b-a+0.2,1.4,0.5), (198,70,52), mat=3)
    # intake grates
    for gx in (-17.0,-9.0):
        B.add((gx,13.5,-7.05), (5.2,7.4,0.2), (16,28,40))
        for i in range(7): B.add((gx-2.4+i*0.8,13.5,-7.25), (0.22,7.4,0.22), steel, mat=3)
        for yy in (10,13.5,17): B.add((gx,yy,-7.3), (5.4,0.25,0.2), steel, mat=3)
    # powerhouse windows / door
    for i,x in enumerate(np.arange(-21,-3.5,3.4)):
        B.add((x+0.3,6.2,26.04), (1.9,3.4,0.12), (255,214,130), emis=0.42)
        B.add((x+0.3,6.2,26.14), (0.14,3.4,0.08), dsteel); B.add((x+0.3,6.6,26.14), (1.9,0.14,0.08), dsteel)
    for z in (18,22):
        B.add((-2.95,6.2,z), (0.12,3.2,2.0), (255,214,130), emis=0.42)
    B.add((-13,3.4,26.1), (2.2,2.8,0.16), (96,66,50))
    # ---- transformers
    for tx in (-19.0,-10.0):
        B.add((tx,4.1,36), (5.2,4.2,3.6), (118,132,146), mat=3)
        B.add((tx,6.35,36), (5.6,0.35,4.0), dsteel, mat=3)
        for i in range(6):
            B.add((tx-2.1+i*0.84,4.0,38.1), (0.36,3.4,0.6), (86,98,112), mat=3)
            B.add((tx-2.1+i*0.84,4.0,33.9), (0.36,3.4,0.6), (86,98,112), mat=3)
        for bx in (-1.7,0,1.7):
            for k in range(4):
                B.add((tx+bx,6.75+k*0.46,36), (0.78-k*0.07,0.24,0.78-k*0.07), (236,232,222), mat=6)
                B.add((tx+bx,6.98+k*0.46,36), (0.34,0.22,0.34), (190,180,160))
            B.add((tx+bx,8.75,36), (0.36,0.36,0.36), (214,130,60), mat=3)
        B.add((tx,4.4,37.86), (1.4,1.4,0.12), (250,205,50), emis=0.2)
        B.add((tx+0.1,4.55,37.95), (0.22,0.6,0.08), (30,30,30)); B.add((tx-0.1,4.15,37.95), (0.22,0.6,0.08), (30,30,30))
    for x in np.arange(-25.5,-3,2.2):
        for z in (30.3,42.7): B.add((x,2.9,z), (0.18,1.8,0.18), steel)
    for z in np.arange(30.3,43,2.0):
        for x in (-25.5,-3.5): B.add((x,2.9,z), (0.18,1.8,0.18), steel)
    for z in (30.3,42.7):
        for y in (2.9,3.7): B.add((-14.5,y,z), (22,0.1,0.1), steel)
    # cables powerhouse -> transformers
    for a,b in (((-16,7.5,26.2),(-19,8.8,36)), ((-9,7.5,26.2),(-10,8.8,36))):
        mid = ((a[0]+b[0])/2, 10.4, 31)
        L = B.beam(a, mid, 0.34, (60,44,30), flow0=0); B.beam(mid, b, 0.34, (60,44,30), flow0=L)
    # ---- transmission towers and lines
    towers = [(-16,54),(-19,75),(-15,95)]
    TH = 21
    for tx,tz in towers:
        base = 2.0
        def corner(y, sx, sz):
            hw = np.interp(y, [0,TH-5,TH], [3.0,1.0,0.8]); return (tx+sx*hw, base+y, tz+sz*hw)
        lv = [0,4.5,8.5,12,16,19,TH]
        for sx,sz in ((-1,-1),(1,-1),(1,1),(-1,1)):
            for a,b in zip(lv[:-1],lv[1:]): B.beam(corner(a,sx,sz), corner(b,sx,sz), 0.36, steel, mat=3)
        ring = [(-1,-1),(1,-1),(1,1),(-1,1)]
        for a,b in zip(lv[:-1],lv[1:]):
            for i in range(4):
                p, q = ring[i], ring[(i+1)%4]
                B.beam(corner(a,*p), corner(b,*q), 0.16, steel); B.beam(corner(a,*q), corner(b,*p), 0.16, steel)
                B.beam(corner(b,*p), corner(b,*q), 0.18, steel)
        B.add((tx,base+TH-1.0,tz), (13,0.45,0.6), steel, mat=3); B.add((tx,base+TH+1.2,tz), (0.4,2.6,0.4), steel)
        for ox in (-6,6,-2.6):
            for k in range(3): B.add((tx+ox,base+TH-1.45-k*0.34,tz), (0.55,0.2,0.55), (120,200,190))
    # wires with sag
    def span(p, q, flow, sag, n=12):
        p, q = np.array(p,float), np.array(q,float)
        pts = [p + (q-p)*t - np.array([0, sag*4*t*(1-t), 0]) for t in np.linspace(0,1,n+1)]
        for a,b in zip(pts[:-1],pts[1:]): flow += B.beam(a, b, 0.26, (52,50,54), flow0=flow)
        return flow
    y_w = 2+TH-2.35
    for off_i, ox in enumerate((-6,-2.6,6)):
        f = 22.0
        prev = (-14.5+ox*0.5, 9.0, 36)
        for tx,tz in towers:
            f = span(prev, (tx+ox, y_w, tz), f, 1.6); prev = (tx+ox, y_w, tz)
        span(prev, (SUB[0]+ox*0.8, 11.0, SUB[1]-3), f, 1.6)
    # ---- substation in the city (steps voltage down)
    for z in (109,115):
        for x in (-15,-8,-1): B.add((x,6.5,z), (0.4,9.0,0.4), steel, mat=3)
        B.add((-8,11.0,z), (14.4,0.4,0.4), steel, mat=3)
    for x in (-12,-4):
        B.add((x,3.7,112), (3.6,3.4,3.0), (118,132,146), mat=3)
        for bx in (-1,0,1):
            B.add((x+bx,5.9,112), (0.4,1.0,0.4), (236,232,222))
    # ---- road markings and bridges
    for rx in (-27,-3,28):
        for z in range(121,185,4): B.add((rx+1.5,2.03,z), (0.25,0.06,1.8), (235,215,100), emis=0.1)
    for rz in (120,141,162):
        c = river_c(rz+1.5)
        B.add((c,2.15,rz+1.5), (13.0,0.5,3.6), (120,118,112), mat=2)
        for sz in (-1.8,1.8):
            B.add((c,3.1,rz+1.5+sz), (13.0,0.18,0.18), rail)
            for x in np.arange(c-6,c+6.5,2): B.add((x,2.75,rz+1.5+sz), (0.2,0.8,0.2), rail)

    city = Boxes(); rng = np.random.default_rng(5)
    chimneys = []
    def lit_t(x,z): return float(0.04 + 0.80*np.hypot(x-SUB[0], z-SUB[1])/90 + rng.random()*0.07)
    def windows(cx,cz,wd,dp,hgt,t0, dx=2.0, dy=2.4, ws=(1.0,1.2)):
        rows = max(1, int((hgt-0.6)//dy))
        for r in range(rows):
            y = 2 + 1.7 + r*dy
            for face in range(4):
                length = wd if face<2 else dp
                n = max(1, int((length-0.8)//dx))
                for i in range(n):
                    o = (i - (n-1)/2)*dx
                    t = t0 + r*0.012 + rng.random()*0.05
                    if face<2:
                        p = (cx+o, y, cz + (dp/2+0.05)*(1 if face else -1)); s = (ws[0], ws[1], 0.12)
                    else:
                        p = (cx + (wd/2+0.05)*(1 if face==3 else -1), y, cz+o); s = (0.12, ws[1], ws[0])
                    city.add(p, s, (46,70,104), mat=3, lit=t)
    def house(cx,cz):
        wall = [(232,200,150),(208,112,90),(148,184,204),(236,228,208),(172,204,142)][rng.integers(5)]
        roof = [(172,68,56),(78,92,124),(150,96,60)][rng.integers(3)]
        city.add((cx,3.8,cz), (5,3.6,5), wall)
        for k in range(4): city.add((cx,5.9+k*0.7,cz), (5.8-k*1.4,0.7,5.6), roof, mat=4)
        city.add((cx+1.4,7.8,cz+1), (0.8,1.8,0.8), (120,110,104))
        city.add((cx-1.2,3.0,cz-2.55), (1.1,2.0,0.14), (108,74,52))
        t = lit_t(cx,cz)
        for p,s in (((cx+1.0,3.8,cz-2.56),(1.3,1.2,0.12)), ((cx-2.56,3.8,cz),(0.12,1.2,1.4)), ((cx+2.56,3.8,cz),(0.12,1.2,1.4)), ((cx,3.8,cz+2.56),(1.3,1.2,0.12))):
            city.add(p, s, (46,70,104), mat=3, lit=t)
    def tower(cx,cz,hgt):
        wall = [(128,146,170),(196,174,152),(160,120,112),(110,128,140)][rng.integers(4)]
        city.add((cx,2+hgt/2,cz), (7,hgt,7), wall, mat=2)
        city.add((cx,2+hgt+0.3,cz), (7.4,0.6,7.4), (80,88,104))
        city.add((cx-1.5,2+hgt+1.3,cz), (2.4,1.4,2.4), (104,112,126))
        city.add((cx+2,2+hgt+2.4,cz), (0.2,3.6,0.2), steel); city.add((cx+2,2+hgt+4.4,cz), (0.5,0.5,0.5), (255,70,60), emis=1.0)
        windows(cx,cz,7,7,hgt, lit_t(cx,cz))
    def hospital(cx,cz):
        city.add((cx,8.5,cz), (13,13,9), (236,240,245), mat=2); city.add((cx,15.3,cz), (13.6,0.6,9.6), (90,150,190))
        city.add((cx,13.0,cz-4.6), (3.4,3.4,0.2), (40,110,210), emis=0.5, lit=0.2)
        for ox in (-0.8,0.8): city.add((cx+ox,13.0,cz-4.75), (0.5,2.4,0.1), (255,255,255), emis=0.6)
        city.add((cx,13.0,cz-4.75), (1.6,0.5,0.1), (255,255,255), emis=0.6)
        windows(cx,cz,13,9,10, lit_t(cx,cz))
        city.add((cx,3.4,cz-4.62), (3.0,2.8,0.16), (80,170,220), emis=0.3)
    def school(cx,cz):
        city.add((cx,6.0,cz), (16,8,7), (240,206,126), mat=2); city.add((cx,10.4,cz), (17,0.8,8), (170,70,56), mat=4)
        city.add((cx,11.9,cz), (4,2.4,4), (240,206,126)); city.add((cx,13.4,cz), (5,0.7,5), (170,70,56))
        city.add((cx,12.0,cz-2.05), (1.3,1.3,0.1), (250,250,240), emis=0.3)
        windows(cx,cz,16,7,8, lit_t(cx,cz), dx=2.3, dy=3.0, ws=(1.4,1.6))
        city.add((cx+9.5,6.5,cz-3), (0.2,9,0.2), steel); city.add((cx+10.7,10.2,cz-3), (2.2,1.3,0.12), (60,130,220))
    def factory(cx,cz):
        city.add((cx,5.0,cz), (15,6,11), (170,92,70), mat=4)
        for i in range(3):
            x = cx-5+i*5
            for k in range(3): city.add((x-0.6+k*0.7,8.3+k*0.6,cz), (3.6-k*1.2,0.6,11), (112,118,132), mat=3)
        for ox in (-5.5,-2.0):
            city.add((cx+ox,11,cz+4), (2,12,2), (150,84,68), mat=4)
            for yy in (15.6,16.6): city.add((cx+ox,yy,cz+4), (2.3,0.5,2.3), (230,228,220))
            chimneys.append((cx+ox,17.4,cz+4))
        windows(cx,cz,15,11,6, lit_t(cx,cz), dx=2.6, dy=3.0, ws=(1.6,1.6))
    # layout (camera arrives from low z)
    for x in (-44,-36): house(x,128); house(x,136)
    school(-15,130)
    hospital(-16,151)
    for x,z,hh in ((-39,152,18),(-41,171,14),(-30,174,20)): tower(x,z,hh)
    for x,z in ((-17,169),(-9,176),(-21,180),(-9,158)): house(x,z)
    factory(39,130)
    for x,z,hh in ((37,151,16),(45,156,12),(37,173,22)): tower(x,z,hh)
    for x,z in ((5,171),(22,176),(24,131),(45,171),(20,154),(6,154),(34,111),(43,113),(-36,112),(-44,110)): house(x,z)
    tower(6,183,17); tower(17,186,13)
    # streetlights
    for rx in (-27,-3,28):
        for z in range(124,186,9):
            city.add((rx+3.4,4.2,z), (0.22,4.6,0.22), dsteel); city.add((rx+2.9,6.6,z), (1.2,0.2,0.4), dsteel)
            city.add((rx+2.5,6.35,z), (0.6,0.35,0.6), (255,230,160), emis=0.0, lit=float(0.04+0.8*np.hypot(rx-SUB[0],z-SUB[1])/90))
    meshes.append(R.mesh(B.data())); meshes.append(R.mesh(city.data()))

    # ================= water
    q = []
    water_quad(q, (-80,22.8,-96), (-80,22.8,-2), (80,22.8,-2), (80,22.8,-96), (0,0.5), 0)
    for a,b in BAYS:
        water_quad(q, (a,22.25,-2), (a,22.25,dam_z(21)+0.1), (b,22.25,dam_z(21)+0.1), (b,22.25,-2), (0,2.0), 0)
        for y in range(21,0,-1):
            z0, z1 = dam_z(y)+0.14, dam_z(y-1)+0.14
            water_quad(q, (a,y+0.2,z0), (b,y+0.2,z0), (b,y-0.8,z0), (a,y-0.8,z0), kind=1)
            if z1 > z0: water_quad(q, (a,y-0.8,z0), (b,y-0.8,z0), (b,y-0.8,z1), (a,y-0.8,z1), kind=1)
    foot = dam_z(0)
    water_quad(q, (2,1.7,foot-2), (2,1.7,22), (24,1.7,22), (24,1.7,foot-2), (0,1.5), 2)
    for z in range(22,200,2):
        a, b = river_c(z), river_c(z+2); ha, hb = river_h(z)+0.6, river_h(z+2)+0.6
        water_quad(q, (a-ha,1.7,z), (b-hb,1.7,z+2), (b+hb,1.7,z+2), (a+ha,1.7,z), (0,1.6), 0)
    water = [R.water_mesh(np.array(q, np.float32))]
    st = dict(meshes=meshes, water=water, tex=4.0)
    info = dict(chimneys=chimneys)
    return st, info

# ================================================================ MACHINE HALL
CAS_R = 9.6
def tube_r(phi): return 3.2 - 1.7*(phi/(2*np.pi))

def vox_field(xr, yr, zr, s):
    ax = [np.arange(a, b, s) + s/2 for a, b in (xr, yr, zr)]
    X,Y,Z = np.meshgrid(*ax, indexing="ij")
    return X,Y,Z, np.zeros(X.shape, np.uint8), (xr[0], yr[0], zr[0])

def build_hall(R):
    s = 0.4
    X,Y,Z,g,o = vox_field((-30,30), (-8.4,22), (-18,13), s)
    rad = np.hypot(X,Z); ang = np.arctan2(Z,X)
    g[(Y < -7.6)] = 21
    g[(Y < -7.6) & (((np.floor(X/4)+np.floor(Z/4))%2)==0)] = 22
    wall = Z < -16.8
    g[wall] = 21
    g[wall & (np.abs((X % 10)-5) < 0.6) & (Z > -17.4)] = 22
    g[wall & (np.abs(Y-10.4) < 0.5)] = 23
    g[(X < -28.6) & (Z < 2)] = 21
    # spiral casing (top half open)
    phi = (ang + np.pi/2) % (2*np.pi)
    tr = tube_r(phi)
    dt = np.hypot(rad - CAS_R, Y)
    shell = (dt < tr+0.55) & (dt > tr-0.25) & (Y < 0.45)
    band = (np.floor(phi/(2*np.pi)*16) != np.floor((phi+0.07)/(2*np.pi)*16))
    g[shell] = 25
    g[shell & (band | (Y > 0.0))] = 19
    # inlet pipe from the left
    dp = np.hypot(Y, Z + CAS_R)
    pipe = (X < 0) & (dp < 3.75) & (dp > 2.95) & ((X < -17) | (Y < 0.45))
    g[pipe] = 25
    g[pipe & (((X % 3.6) < 0.5) | ((X > -17) & (Y > 0.0)))] = 19
    g[(X < 0) & (dp < 2.95) & (g != 0)] = 0
    g[(dt < tr-0.25) & (g == 19)] = 0
    # guide vanes
    k = np.round(ang/(2*np.pi)*20); a0 = k*(2*np.pi/20)
    local = (ang - a0) - (rad-6.6)*0.22
    g[(rad > 6.25) & (rad < 7.1) & (np.abs(local*rad) < 0.28) & (np.abs(Y) < 1.3)] = 17
    g[(rad > 6.2) & (rad < 7.2) & (Y > -2.0) & (Y < -1.3)] = 18
    # draft tube (front cut away)
    g[(rad > 4.7) & (rad < 5.5) & (Y < -1.7) & (Z < 0.3)] = 18
    g[(rad > 4.7) & (rad < 5.9) & (Y < -1.7) & (Y > -2.3) & (Z < 0.3)] = 19
    # stator with front sector removed
    cut = np.abs(((ang - np.pi/2 + np.pi) % (2*np.pi)) - np.pi) < 1.02
    st_ = (rad > 8.3) & (rad < 10.5) & (Y > 12.4) & (Y < 17.6) & ~cut
    g[st_] = 19
    g[st_ & ((Y % 0.8) < 0.4)] = 22
    g[(rad > 8.3) & (rad < 11.0) & (((Y > 12.0) & (Y < 12.5)) | ((Y > 17.5) & (Y < 18.1))) & ~cut] = 17
    for a in (np.pi+0.35, -np.pi/2-0.6, -np.pi/2+0.6, -0.35):
        cx, cz = 11.2*np.cos(a), 11.2*np.sin(a)
        g[(np.abs(X-cx) < 0.42) & (np.abs(Z-cz) < 0.42) & (Y < 12.5)] = 18
        g[(np.abs(X-cx) < 1.1) & (np.abs(Z-cz) < 1.1) & (Y < -6.8)] = 23
    # top bracket
    g[(Y > 20.2) & (Y < 20.9) & (np.abs(Z) < 0.7) & (np.abs(X) < 11) & (rad > 1.5)] = 17
    g[(Y > 20.2) & (Y < 20.9) & (np.abs(X) < 0.7) & (Z < -1.5) & (Z > -11)] = 17
    meshes = [R.mesh(voxel_mesh(g, PAL, s, o, jitter=0.05))]

    B = Boxes()
    for x in range(-25,30,10):
        B.add((x,5.0,-16.7), (0.5,13,0.2), (130,205,255), emis=0.55)
        B.add((x+5,17.0,-16.6), (4.2,0.6,0.25), (255,232,180), emis=0.6)
    for x in range(-29,30,3):
        B.add((x,11.9,-13.2), (0.2,2.4,0.2), (240,190,60))
    B.add((0,13.1,-13.2), (60,0.2,0.2), (240,190,60)); B.add((0,10.6,-15), (60,0.35,3.8), (86,96,112), mat=3)
    # bus bars carrying the power away
    pts = [(9.4,18.2,-3.6), (13,20.0,-4.5), (17,20.0,-6), (30,20.0,-6)]
    for dz in (-0.9,0,0.9):
        f = 0.0
        for a,b in zip(pts[:-1],pts[1:]):
            f += B.beam((a[0],a[1],a[2]+dz), (b[0],b[1],b[2]+dz), 0.32, (190,104,48), mat=3, flow0=f)
    meshes.append(R.mesh(B.data()))
    st = dict(meshes=meshes, tex=2.5)

    # ---- runner
    X,Y,Z,g,o = vox_field((-6.3,6.3), (-2.1,2.1), (-6.3,6.3), 0.21)
    rad = np.hypot(X,Z); ang = np.arctan2(Z,X)
    n = 11; per = 2*np.pi/n
    twist = 0.20*(rad-2.0) + 0.10*Y
    local = ((ang + twist + per/2) % per) - per/2
    blade = (rad >= 1.8) & (rad < 5.9) & (np.abs(local*rad) < 0.27) & (np.abs(Y) < 1.5)
    g[blade] = 24
    g[blade & (Y > 0.6)] = 20
    g[blade & (Y > 1.05)] = 23
    g[blade & (rad > 5.35) & (Y > 0.6)] = 42
    g[(rad < 2.2) & (np.abs(Y) < 1.6)] = 17
    g[(rad < 1.5) & (Y < -1.3)] = 20
    g[(rad < 2.7) & (Y > 1.35) & (Y < 1.75)] = 18
    g[(rad > 5.5) & (rad < 6.15) & (Y < -1.3) & (Y > -1.8)] = 20
    runner = R.mesh(voxel_mesh(g, {**PAL, 42:((255,250,225),0.18,3)}, 0.21, o, jitter=0.03))
    # ---- shaft
    X,Y,Z,g,o = vox_field((-1.8,1.8), (1.6,21), (-1.8,1.8), 0.3)
    rad = np.hypot(X,Z); ang = np.arctan2(Z,X)
    g[rad < 1.15] = 19
    g[(rad < 1.15) & (np.abs(np.sin(ang*1.5 + Y*0.0)) > 0.93)] = 23
    for yy in (2.0, 6.5, 11.2, 19.4):
        g[(rad < 1.75) & (np.abs(Y-yy) < 0.35)] = 17
        g[(rad < 1.75) & (rad > 1.2) & (np.abs(Y-yy) < 0.35) & (np.abs(np.sin(ang*3)) > 0.85)] = 20
    shaft = R.mesh(voxel_mesh(g, PAL, 0.3, o, jitter=0.03))
    # ---- rotor with magnets
    pal = dict(PAL); pal[40] = ((214,48,44),0.07,3); pal[41] = ((36,96,224),0.09,3); pal[42] = ((255,255,255),0.42,6)
    X,Y,Z,g,o = vox_field((-7.4,7.4), (12.6,17.4), (-7.4,7.4), 0.22)
    rad = np.hypot(X,Z); ang = np.arctan2(Z,X)
    g[(rad < 5.0) & (np.abs(Y-15) < 0.7)] = 18
    g[(rad < 5.3) & (rad > 4.3) & (np.abs(Y-15) < 1.5)] = 19
    g[(rad < 2.0) & (np.abs(Y-15) < 1.6)] = 17
    spoke = (np.abs(((ang + np.pi/8) % (np.pi/4)) - np.pi/8)*rad < 0.35)
    g[spoke & (rad < 4.6) & (np.abs(Y-15) < 1.0)] = 19
    per = 2*np.pi/12
    idx = np.floor((ang % (2*np.pi))/per).astype(int)
    local = (ang % per) - per/2
    mag = (rad >= 5.2) & (rad < 6.9) & (np.abs(local) < per*0.40) & (np.abs(Y-15) < 2.0)
    g[mag & (idx % 2 == 0)] = 40; g[mag & (idx % 2 == 1)] = 41
    # white N / S letters on the magnet faces
    glyph = {0:["1...1","11..1","1.1.1","1..11","1...1"], 1:[".1111","1....",".111.","....1","1111."]}
    t = local*rad
    for pole in (0,1):
        for row, line in enumerate(glyph[pole]):
            for colm, ch in enumerate(line):
                if ch != "1": continue
                tc = (colm-2)*0.3     # +angle runs right-to-left as seen from outside
                yc = 15 + (2-row)*0.42
                sel = mag & (idx % 2 == pole) & (rad > 6.62) & (np.abs(-t - tc) < 0.16) & (np.abs(Y-yc) < 0.22)
                g[sel] = 42
    rotor = R.mesh(voxel_mesh(g, pal, 0.22, o, jitter=0.03))
    return st, dict(runner=runner, shaft=shaft, rotor=rotor)

# ================================================================ PENSTOCK TUNNEL
def pipe_curve(z):
    u = np.clip((z-30)/150.0, 0, 1); return -22*u*u*(3-2*u)

def build_pipe(R):
    s = 0.7
    X,Y,Z,g,o = vox_field((-8.4,8.4), (-8.4,8.4), (-14,224), s)
    rad = np.hypot(X,Y); ang = np.arctan2(Y,X)
    zz = Z % 14
    g[(rad > 6.6) & (rad < 8.2)] = 25
    g[(rad > 6.6) & (rad < 8.2) & ((np.floor(Z/3.5)+np.floor(ang*4))%2 == 0)] = 17
    g[(rad > 5.9) & (rad < 8.2) & (zz < 1.2)] = 18
    g[(rad > 5.9) & (rad < 6.8) & (zz < 1.2) & (np.abs(np.sin(ang*8)) > 0.9)] = 20
    pal = dict(PAL); pal[43] = ((90,200,255),0.9,6)
    for a in (0.62, np.pi-0.62, np.pi/2):
        g[(rad > 6.3) & (rad < 7.0) & (np.abs(ang-a) < 0.055) & (zz > 4) & (zz < 11)] = 43
    d = voxel_mesh(g, pal, s, o, jitter=0.08)
    d[:,1] += pipe_curve(d[:,2])
    q = []
    for z in range(-14,224,2):
        water_quad(q, (-5.4,-3.6+pipe_curve(z),z), (-5.4,-3.6+pipe_curve(z+2),z+2), (5.4,-3.6+pipe_curve(z+2),z+2), (5.4,-3.6+pipe_curve(z),z), (0,1.0), 3)
    B = Boxes()
    B.add((0,pipe_curve(230),226), (18,18,1), (170,230,255), emis=0.9)
    return dict(meshes=[R.mesh(d), R.mesh(B.data())], water=[R.water_mesh(np.array(q, np.float32))], tex=2.8)

# ================================================================ HOUSE
def person(B, x, z, shirt, pants, skin, hair, h=1.0, arm_l=True, arm_r=True, long_hair=False):
    a = lambda p, sz, c, **kw: B.add((x+p[0]*h, p[1]*h, z+p[2]*h), tuple(v*h for v in sz), c, **kw)
    for sx in (-0.42,0.42):
        a((sx,1.0,0), (0.72,2.0,0.8), pants); a((sx,0.18,0.12), (0.76,0.36,1.05), (50,40,38))
    a((0,3.05,0), (1.75,2.15,0.98), shirt); a((0,4.0,0.5), (0.7,0.2,0.04), skin)
    if arm_l:
        a((-1.18,3.35,0), (0.52,1.55,0.66), shirt); a((-1.18,2.3,0), (0.46,0.62,0.56), skin)
    if arm_r:
        a((1.18,3.35,0), (0.52,1.55,0.66), shirt); a((1.18,2.3,0), (0.46,0.62,0.56), skin)
    a((0,4.92,0), (1.55,1.55,1.35), skin)
    a((0,5.82,-0.02), (1.72,0.36,1.52), hair); a((0,5.2,-0.72), (1.72,1.3,0.22), hair)
    for sx in (-0.82,0.82): a((sx,5.38,-0.1), (0.16,0.9,1.3), hair)
    a((-0.3,5.6,0.66), (0.95,0.24,0.12), hair)
    if long_hair:
        a((0,4.3,-0.78), (1.9,1.9,0.3), hair)
        for sx in (-0.9,0.9): a((sx,4.55,-0.2), (0.24,1.7,1.0), hair)
    for sx in (-0.34,0.34):
        a((sx,5.04,0.69), (0.24,0.26,0.06), (38,30,40)); a((sx+0.05,5.11,0.73), (0.08,0.08,0.02), (255,255,255), emis=0.3)
        a((sx*1.55,4.7,0.69), (0.22,0.14,0.04), (236,140,130))
    a((0,4.5,0.69), (0.5,0.12,0.05), (150,70,70))

def build_house(R):
    B = Boxes()
    for i in range(24):
        B.add((-11.5+i,-0.25,0), (0.96,0.5,18), (158,110,70) if i%2 else (176,126,80), mat=5)
    B.add((0,7,-8.3), (25,14,0.6), (116,164,168), mat=6)
    B.add((-12.3,7,0), (0.6,14,18), (214,178,132), mat=6)
    B.add((0,0.55,-7.9), (25,1.1,0.2), (236,228,210))
    for i in range(-11,12,2): B.add((i,7.6,-7.98), (0.16,13,0.04), (132,180,182))
    # window with dusk town outside
    B.add((-6,7.2,-7.95), (6.2,5.4,0.1), (40,62,120), emis=0.35)
    B.add((-6,5.3,-7.86), (6.2,1.6,0.08), (22,30,62), emis=0.25)
    rng = np.random.default_rng(4)
    for i in range(26):
        B.add((-8.8+rng.random()*5.6, 4.75+rng.random()*1.5, -7.78), (0.2,0.2,0.04), (255,212,120), emis=1.2)
    for x in (-9.15,-6,-2.85): B.add((x,7.2,-7.7), (0.3,5.6,0.3), (242,236,222))
    for y in (4.4,7.2,10.0): B.add((-6,y,-7.7), (6.6,0.3,0.3), (242,236,222))
    for x in (-9.9,-2.1): B.add((x,7.0,-7.5), (1.2,6.4,0.4), (196,84,70))
    # rug, sofa, table, plant, picture, switch
    B.add((0,0.04,0.8), (9,0.08,6), (170,62,70)); B.add((0,0.09,0.8), (7.6,0.08,4.6), (226,190,130))
    B.add((-8.4,1.0,-4.6), (5.6,1.4,2.8), (72,104,160)); B.add((-8.4,2.4,-5.9), (5.6,2.6,0.8), (72,104,160))
    for x in (-11.0,-5.8): B.add((x,1.9,-4.6), (0.7,2.0,2.8), (62,90,140))
    B.add((-9.3,2.0,-4.6), (1.8,0.6,1.6), (240,196,80))
    B.add((8.2,2.3,-4.6), (3.8,0.35,2.6), (140,92,56), mat=5)
    for x in (6.6,9.8):
        for z in (-5.6,-3.6): B.add((x,1.1,z), (0.3,2.2,0.3), (110,72,46))
    B.add((8.8,3.0,-4.8), (0.9,1.1,0.9), (230,120,80)); 
    for p,sz in (((8.8,4.1,-4.8),(1.8,1.1,1.6)), ((9.2,4.9,-4.8),(1.0,0.8,1.0)), ((8.3,4.6,-4.6),(0.8,0.7,0.8))):
        B.add(p, sz, (70,150,70))
    B.add((1.8,8.3,-7.9), (3.0,2.2,0.2), (120,80,52)); B.add((1.8,8.3,-7.76), (2.6,1.8,0.06), (150,208,240))
    B.add((1.4,7.9,-7.7), (1.4,0.9,0.04), (90,160,80)); B.add((2.4,8.8,-7.7), (0.55,0.55,0.04), (255,220,90))
    B.add((5.65,4.7,-7.85), (1.1,1.6,0.2), (246,242,232))
    B.add((0,13.2,-1), (0.14,7.0,0.14), (40,40,46)); B.add((0,9.55,-1), (0.75,0.55,0.75), (150,150,160), mat=3)
    person(B, -3.6, 0.2, (150,86,176), (70,70,110), (222,168,122), (58,36,30), h=0.95, long_hair=True)
    person(B, -0.4, 2.0, (244,178,54), (60,120,190), (232,180,134), (80,50,34), h=0.66)
    person(B, 4.15, -6.0, (50,150,120), (78,66,60), (200,142,100), (30,24,24), h=1.0, arm_r=False)
    # outer ground so nothing shows through
    B.add((0,-1.2,0), (80,1,60), (40,30,30))
    st = dict(meshes=[R.mesh(B.data())], tex=4.0)
    arm = Boxes()                       # pivot at the shoulder
    arm.add((0,-0.7,0), (0.52,1.55,0.66), (50,150,120)); arm.add((0,-1.75,0), (0.46,0.62,0.56), (200,142,100))
    def bulb(on):
        b = Boxes(); col = (255,226,130) if on else (150,170,190); e = 1.15 if on else 0.05
        b.add((0,9.0,-1), (0.8,0.6,0.8), col, emis=e); b.add((0,8.25,-1), (1.35,1.0,1.35), col, emis=e)
        b.add((0,7.55,-1), (0.95,0.45,0.95), col, emis=e)
        for x in (-0.22,0.22): b.add((x,8.35,-0.30), (0.09,0.6,0.06), (255,120,10) if on else (90,80,70), emis=0.35 if on else 0)
        b.add((0,8.65,-0.30), (0.55,0.09,0.06), (255,120,10) if on else (90,80,70), emis=0.35 if on else 0)
        return b
    lever_off = Boxes(); lever_off.add((5.65,4.42,-7.66), (0.36,0.5,0.24), (120,126,140))
    lever_on = Boxes(); lever_on.add((5.65,4.98,-7.66), (0.36,0.5,0.24), (90,220,110), emis=0.8)
    return st, dict(arm=R.mesh(arm.data()), bulb_off=R.mesh(bulb(False).data()), bulb_on=R.mesh(bulb(True).data()),
                    lever_off=R.mesh(lever_off.data()), lever_on=R.mesh(lever_on.data()))

def build_arrow(R, col, e=1.1):
    B = Boxes()
    B.add((0,0,-0.9), (0.55,0.55,1.6), col, emis=e)
    for k,wd in enumerate((1.7,1.2,0.75,0.35)):
        B.add((0,0,0.1+k*0.36), (wd,0.55,0.36), col, emis=e)
    return R.mesh(B.data())
