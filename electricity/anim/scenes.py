"""Camera moves, animation and labels for each of the eight scenes."""
import numpy as np
from engine import translate, rot_y, rot_x, rot_z, norm
import world
from timeline import *

# ---------------------------------------------------------------- helpers
def ss(a, b, x):
    u = np.clip((x-a)/(b-a), 0, 1); return float(u*u*(3-2*u))

def path(t, keys):
    """keys: (time, eye, target[, fov]) -> Catmull-Rom with soft start/stop."""
    T = np.array([k[0] for k in keys], float)
    V = np.array([[*k[1], *k[2], k[3] if len(k)>3 else 50] for k in keys], float)
    t = float(np.clip(t, T[0], T[-1]))
    i = int(np.clip(np.searchsorted(T, t, "right")-1, 0, len(T)-2))
    def m(j):
        if j == 0 or j == len(T)-1: return np.zeros(V.shape[1])
        d = (V[j+1]-V[j-1])/(T[j+1]-T[j-1])
        for c in range(V.shape[1]):   # no overshoot
            a, b = V[j,c]-V[j-1,c], V[j+1,c]-V[j,c]
            if a*b <= 0: d[c] = 0
        return d
    h = T[i+1]-T[i]; u = (t-T[i])/h
    p0, p1, m0, m1 = V[i], V[i+1], m(i)*h, m(i+1)*h
    r = (2*u**3-3*u**2+1)*p0 + (u**3-2*u**2+u)*m0 + (-2*u**3+3*u**2)*p1 + (u**3-u**2)*m1
    return r[:3], r[3:6], float(r[6])

def parts(pos, size, col, emis=0.0, alpha=1.0, yaw=0.0):
    pos = np.atleast_2d(pos); n = len(pos); a = np.zeros((n,12), np.float32)
    a[:,0:3] = pos; a[:,3:6] = size; a[:,6:9] = np.asarray(col, float)/255
    a[:,9] = emis; a[:,10] = alpha; a[:,11] = yaw
    return a

def env(**kw):
    base = dict(sun_dir=(0.5,0.72,0.5), sun_col=(2.0,1.82,1.52), sun_disc=(1.0,0.85,0.55), amb_sky=(0.42,0.54,0.78), amb_gnd=(0.30,0.26,0.20),
                fog_col=(0.42,0.62,0.86), fog=0.0015, zen=(0.06,0.22,0.62), hor=(0.52,0.74,0.93), cloud=1.0, stars=0.0,
                exposure=0.90, bloom=0.65, sat=1.20)
    base.update(kw); return base
DAY = env()
GOLD = env(sun_dir=(-0.72,0.40,0.46), sun_col=(2.9,1.75,0.85), amb_sky=(0.40,0.40,0.62), amb_gnd=(0.28,0.20,0.16), fog_col=(0.80,0.50,0.36),
           fog=0.0021, zen=(0.09,0.16,0.46), hor=(0.98,0.56,0.30), exposure=0.9, bloom=0.95)
DUSK = env(sun_dir=(-0.6,0.2,-0.25), sun_col=(0.62,0.36,0.34), sun_disc=(0.9,0.35,0.2), amb_sky=(0.20,0.26,0.54), amb_gnd=(0.10,0.09,0.13),
           fog_col=(0.10,0.09,0.22), fog=0.0022, zen=(0.006,0.014,0.07), hor=(0.36,0.13,0.20), cloud=0.6, stars=0.8, bloom=1.15, exposure=1.08)
SUNSET = env(sun_dir=(-0.78,0.34,0.42), disc_dir=(0.10,0.17,-0.98), sun_col=(2.5,1.22,0.62), sun_disc=(0.9,0.40,0.15), amb_sky=(0.36,0.30,0.58),
             amb_gnd=(0.20,0.13,0.14), fog_col=(0.62,0.28,0.28), fog=0.0019, zen=(0.035,0.05,0.24), hor=(1.0,0.38,0.17), stars=0.15, bloom=1.1, exposure=0.95)
HALL = env(sun_dir=(0.35,0.75,0.6), sun_col=(1.25,1.15,1.05), amb_sky=(0.34,0.42,0.62), amb_gnd=(0.16,0.14,0.14), fog_col=(0.010,0.016,0.035),
           fog=0.0065, zen=(0.002,0.004,0.012), hor=(0.012,0.02,0.04), cloud=0, bloom=0.65, exposure=0.98)
PIPE = env(sun_dir=(0.3,0.8,-0.4), sun_col=(0.25,0.35,0.5), amb_sky=(0.42,0.56,0.78), amb_gnd=(0.20,0.28,0.40), fog_col=(0.012,0.07,0.14),
           fog=0.0105, zen=(0.0,0.02,0.05), hor=(0.01,0.07,0.14), cloud=0, bloom=1.2, exposure=1.05)
HOUSE_DIM = env(sun_dir=(-0.5,0.55,0.66), sun_col=(0.10,0.15,0.30), amb_sky=(0.10,0.14,0.30), amb_gnd=(0.06,0.07,0.12), fog=0.0, cloud=0,
                zen=(0.004,0.006,0.02), hor=(0.01,0.012,0.03), bloom=0.8, exposure=1.15, sat=1.0)
HOUSE_LIT = env(sun_dir=(-0.3,0.6,0.74), sun_col=(0.55,0.45,0.34), amb_sky=(0.42,0.34,0.27), amb_gnd=(0.28,0.20,0.15), fog=0.0, cloud=0,
                zen=(0.004,0.006,0.02), hor=(0.01,0.012,0.03), bloom=0.85, exposure=0.95)

# ---------------------------------------------------------------- shared effects
def mist(t):
    rng = np.random.default_rng(21); n = 520
    r = rng.random((n,5))
    life = (t*(0.45+0.4*r[:,3]) + r[:,4]) % 1.0
    bay = np.array([(6,),(13,),(20,)])[rng.integers(0,3,n),0]
    x = bay + (r[:,0]-0.5)*6 + np.sin(t+r[:,1]*9)*0.6*life
    y = 1.9 + life*(2.0+5.0*r[:,1]**2)
    z = world.dam_z(1) + 0.3 + r[:,2]*3 + life*3.5
    s = (0.28+0.55*r[:,3])*(0.4+life)
    p = parts(np.stack([x,y,z],1), np.stack([s,s,s],1), (228,240,250), emis=0.18)
    p[:,10] = 0.55*(1-life)**1.3
    return p

def spray(t):
    rng = np.random.default_rng(22); n = 420
    r = rng.random((n,4))
    ys = 22 - ((t*(9+5*r[:,1]) + r[:,2]*22) % 21)
    a = np.array([4,11,18])[rng.integers(0,3,n)] + r[:,0]*4
    z = np.array([world.dam_z(int(v)) for v in ys]) + 0.35 + r[:,3]*0.5
    return parts(np.stack([a,ys,z],1), (0.16,0.55,0.16), (225,242,255), emis=0.25, alpha=0.75)

def smoke(t, chimneys):
    out = []
    for k,(x,y,z) in enumerate(chimneys):
        rng = np.random.default_rng(40+k); r = rng.random((26,3))
        life = (t*0.17 + r[:,0]) % 1
        p = np.stack([x + life*5 + (r[:,1]-0.5)*life*3, y + life*11, z + (r[:,2]-0.5)*life*3], 1)
        s = 0.8+2.0*life
        a = parts(p, np.stack([s,s,s],1), (205,208,218), emis=0.05); a[:,10] = 0.6*(1-life)
        out.append(a)
    return np.concatenate(out)

def birds(t):
    out = []
    for i in range(9):
        x = 34 - t*4.0 + (i%3)*3.4 + i*0.8; y = 41 + np.sin(i*2.1)*2.5 + np.sin(t*1.3+i)*0.5; z = -14 - (i//3)*6 - i*0.7
        f = np.sin(t*11+i*1.7)*0.42
        out.append(parts([(x,y,z)], (0.7,0.25,0.3), (52,56,74)))
        out.append(parts([(x,y+f,z-0.62),(x,y+f,z+0.62)], (0.36,0.14,0.75), (86,90,112)))
    return np.concatenate(out)

def L(anchor, title, sub=None, a=1.0, dx=0, dy=-110, color=(90,205,255)):
    return dict(anchor=anchor, title=title, sub=sub, a=a, dx=dx, dy=dy, color=color)
def fade(t, a, b, f=0.35): return ss(a, a+f, t)*(1-ss(b-f, b, t))

# ---------------------------------------------------------------- scenes
def scene1(t, A):
    eye,tgt,fov = path(t, [(0,(46,82,235),(-2,18,40),46), (4.5,(30,58,138),(0,19,6),48), (10.2,(9,37,58),(2,16,-4),52)])
    p = np.concatenate([mist(t), spray(t), birds(t)])
    return dict(set="world", eye=eye, tgt=tgt, fov=fov, env=DAY, parts=p, shadow_center=(0,8,30), shadow_radius=105,
                title=dict(lines=["HOW ELECTRICITY","IS GENERATED"], a=fade(t,0.4,5.2,0.6), y=0.17, size=118) if t<5.3 else None)

def scene2(t, A):
    eye,tgt,fov = path(t, [(0,(34,52,-62),(-8,20,0),52), (3.4,(18,44,-44),(-10,21,-8),52), (6.6,(-2,34,-34),(-14,20,-7),52),
                           (8.2,(-13,23.8,-19),(-16,17,-7),56), (9.3,(-16.5,15.5,-12.5),(-17,13.5,-6),58)])
    dyn = []
    lanes = [((14,-52),(-9,-9)), ((-1,-56),(-13,-9)), ((-22,-50),(-18,-9)), ((24,-30),(-6,-10))]
    for i,((x0,z0),(x1,z1)) in enumerate(lanes):
        for k in range(4):
            u = (t*0.19 + k/4 + i*0.11) % 1
            x, z = x0+(x1-x0)*u, z0+(z1-z0)*u
            y = 24.0 + np.sin(t*3+k+i)*0.18
            a = np.arctan2(x1-x0, z1-z0)
            sc = 1.45*min(1, u*6, (1-u)*6+0.15)
            dyn.append(("arrow_blue", translate(x,y,z) @ rot_y(a) @ np.diag([sc,sc,sc,1])))
    for gx in (-17,-9):                      # arrows diving into the intake
        for k in range(3):
            u = (t*0.55 + k/3) % 1
            dyn.append(("arrow_blue", translate(gx, 14.5-u*1.0, -13+u*5.2) @ np.diag([0.8,0.8,0.8,1])))
    labels = [L((6,23,-26), "RESERVOIR", "stored water", fade(t,0.7,6.0), dx=60),
              L((-13,29.5,-7), "WATER INTAKE", "gates open here", fade(t,5.6,8.3), dx=-260, dy=60)]
    return dict(set="world", eye=eye, tgt=tgt, fov=fov, env=DAY, dyn=dyn, parts=mist(t), labels=labels,
                shadow_center=(0,8,-10), shadow_radius=80, inset=fade(t,3.0,7.4,0.4), inset_t=t,
                underwater=float(np.clip((22.8-eye[1])/3,0,1)), flow_speed=2.2)

def pipe_cam_z(t): return 2 + 17.0*t + 0.16*t*t*t*0.6 if t < 10.6 else 2+17.0*10.6+0.096*10.6**3

def scene3(t, A):
    z = 2 + 9.5*t + 0.85*t*t
    z = min(z, 196.0)
    c = lambda q: float(world.pipe_curve(q))
    eye = np.array((np.sin(t*0.9)*1.1, c(z)+1.5+np.sin(t*1.7)*0.25, z))
    tgt = np.array((np.sin(t*0.9+0.8)*0.5, c(z+16)-0.6, z+16))
    rng = np.random.default_rng(31); n = 2600
    r = rng.random((n,5))
    travel = 9.5*t + 0.85*t*t
    pz = -10 + (r[:,0]*232 + travel*1.0 + 34*t*(0.7+0.6*r[:,1])) % 232
    ang = r[:,2]*2*np.pi
    rad = 2.2 + 3.6*r[:,3]**0.6
    py = np.sin(ang)*rad
    py = np.where(py > 1.5, py - 4.5*r[:,4], py)
    px = np.cos(ang)*rad
    py = py + world.pipe_curve(pz)
    s = 0.09+0.14*r[:,4]
    cols = np.where((r[:,1] > 0.72)[:,None], np.array([235,248,255]), np.array([70,170,235]))
    p = parts(np.stack([px,py,pz],1), np.stack([s,s,s*(5+9*ss(0,9,t))],1), (0,0,0), emis=0.55, alpha=0.8)
    p[:,6:9] = cols/255
    lights = [((0, c(z+d)+3.5, z+d), col, 24) for d,col in ((4,(0.55,0.75,1.1)),(24,(0.2,0.55,1.2)),(52,(0.15,0.5,1.1)))]
    lights.append(((0, c(196)+1, 214), (1.2,2.4,3.0), 80))
    k = ss(1.5, 8.5, t)
    labels = [L((-6.0, c(z+19)+1.0, z+19), "PENSTOCK", "giant pressure pipe", fade(t,0.8,6.0), dx=-60, dy=-70)]
    return dict(set="pipe", eye=eye, tgt=tgt, fov=66, env=PIPE, parts=p, lights=lights, labels=labels, meter=(k, fade(t,1.0,10.0)), flow_speed=16.0,
                shadow_center=eye, shadow_radius=40)

OMEGA = 2.5
def water_parts(T, gate=1.0):
    rng = np.random.default_rng(41); n = 2100
    r = rng.random((n,6)); R = world.CAS_R
    u = (T*0.30*(0.85+0.3*r[:,0]) + r[:,1]) % 1.0
    jr, jy = (r[:,2]-0.5), r[:,3]
    pos = np.zeros((n,3))
    a = u < 0.2                                   # inlet pipe
    pos[a,0] = -28 + u[a]/0.2*28; pos[a,1] = -0.2 - jy[a]*2.2; pos[a,2] = -R + jr[a]*4.0
    phie = 0.3 + r[:,4]*5.6
    b = (u >= 0.2) & (u < 0.62)                   # around the spiral
    phi = (u[b]-0.2)/0.42*phie[b]; tr = world.tube_r(phi)
    th = -np.pi/2 + phi; rr = R + jr[b]*tr*1.5
    pos[b,0] = np.cos(th)*rr; pos[b,1] = -0.2 - jy[b]*tr*0.75; pos[b,2] = np.sin(th)*rr
    c = (u >= 0.62) & (u < 0.84)                  # spiralling into the runner
    k = (u[c]-0.62)/0.22
    th = -np.pi/2 + phie[c] + k*1.5; rr = R + jr[c]*2.0*(1-k) - (R-3.6)*k
    pos[c,0] = np.cos(th)*rr; pos[c,1] = -0.3 - jy[c]*1.4 - k*0.6; pos[c,2] = np.sin(th)*rr
    d = u >= 0.84                                 # out through the draft tube
    k = (u[d]-0.84)/0.16
    th = -np.pi/2 + phie[d] + 1.5 + k*3.0; rr = 3.6 + jr[d]*1.6
    pos[d,0] = np.cos(th)*rr; pos[d,1] = -1.8 - k*5.8 - jy[d]; pos[d,2] = np.sin(th)*rr
    s = 0.13+0.18*r[:,5]
    cols = np.where((r[:,5] > 0.78)[:,None], np.array([225,245,255]), np.array([50,150,235]))
    p = parts(pos, np.stack([s,s,s],1), (0,0,0), emis=0.45, alpha=0.78); p[:,6:9] = cols/255
    return p

def machine(T):
    a = -OMEGA*T
    return [("runner", rot_y(a)), ("shaft", rot_y(a)), ("rotor", rot_y(a))], a

def coil_parts(T, glow):
    out = []
    for k in range(24):
        th = k*2*np.pi/24 + np.pi/24
        if abs(((th - np.pi/2 + np.pi) % (2*np.pi)) - np.pi) < 0.98: continue
        yaw = np.arctan2(np.cos(th), np.sin(th))
        rad = np.array((np.cos(th),0,np.sin(th))); tan = np.array((np.sin(th),0,-np.cos(th)))
        e = 0.08 + glow*1.15*abs(np.cos(6*(th - OMEGA*T)))**6
        col = (236,132,62)
        for side in (-0.55,0.55):
            out.append(parts([rad*7.75 + tan*side + (0,15,0)], (0.34,5.4,0.62), col, emis=e, yaw=yaw))
        for yy in (12.45,17.55):
            out.append(parts([rad*7.75 + (0,yy,0)], (1.44,0.4,0.62), col, emis=e, yaw=yaw))
    return np.concatenate(out)

def induction_parts(T, glow):
    out = []
    a = OMEGA*T
    for k in range(12):
        t0 = a + (k+0.5)*2*np.pi/12; t1 = t0 + 2*np.pi/12
        for j in range(7):
            u = (j/7 + T*0.9) % 1
            th = t0 + (t1-t0)*u
            rr = 6.95 + np.sin(np.pi*u)*0.55
            yy = 17.3 + np.sin(np.pi*u)*0.55
            out.append(parts([(np.cos(th)*rr, yy, np.sin(th)*rr)], (0.17,0.17,0.17), (90,225,255), emis=1.6*glow, alpha=min(1,glow+0.01)))
    return np.concatenate(out)

def electron_parts(T, glow):
    if glow <= 0: return np.zeros((0,12), np.float32)
    pts = np.array([(9.4,18.2,-3.6),(13,20.0,-4.5),(17,20.0,-6),(30,20.0,-6)], float)
    seg = np.linalg.norm(np.diff(pts,axis=0),axis=1); cum = np.r_[0,np.cumsum(seg)]; total = cum[-1]
    out = []
    for dz in (-0.9,0,0.9):
        for k in range(14):
            d = ((T*7 + k*total/14 + dz) % total)
            i = min(np.searchsorted(cum, d, "right")-1, len(seg)-1); u = (d-cum[i])/seg[i]
            p = pts[i] + (pts[i+1]-pts[i])*u + (0,0.32,dz)
            out.append(parts([p], (0.42,0.42,0.42), (255,226,70), emis=2.2*glow))
    return np.concatenate(out)

def hall_lights(T, glow):
    fl = 0.9+0.1*np.sin(T*31)
    return [((-12,14,9), (1.1,0.85,0.55), 34), ((13,6,8), (0.35,0.6,1.0), 28), ((0,3.5,0), (0.15,0.45,0.9), 14),
            ((0,19,9), (1.0*glow*fl+0.25, 0.65*glow*fl+0.2, 0.25*glow+0.15), 16), ((-14,8,-8), (0.5,0.55,0.7), 26), ((16,18,-6), (1.4*glow,1.0*glow,0.2*glow), 14)]

def hall_common(T, dyn, glow):
    md, a = machine(T)
    p = np.concatenate([water_parts(T), coil_parts(T, glow), induction_parts(T, glow), electron_parts(T, glow)])
    return md + dyn, p

def scene4(t, A):
    T = STARTS[3] + t
    if t < 3.6:
        eye,tgt,fov = path(t, [(0,(3.5,5.2,9.8),(1.2,0,3.2),52), (3.6,(0.0,8.4,14.5),(0,1.2,0),52)])
    else:
        u = ss(3.6, 11.5, t)
        th = np.pi/2 - u*2*np.pi
        R = 14.5 + 0.8*abs(np.cos(th))
        eye = np.array((np.cos(th)*R, 8.4+0.9*np.sin(u*np.pi*2), np.sin(th)*R)); tgt = np.array((0,1.6,0)); fov = 52
    dyn = []
    for k in range(3):                          # rotation arrows around the shaft
        th = OMEGA*T*0.8 + k*2*np.pi/3
        dyn.append(("arrow_orange", translate(np.cos(th)*2.7, 6.4, np.sin(th)*2.7) @ rot_y(-th) @ np.diag([0.95,0.95,0.95,1])))
    for k in range(4):                          # water arrows in the inlet
        u = (t*0.45 + k/4) % 1
        dyn.append(("arrow_blue", translate(-26+u*22, 1.3, -world.CAS_R) @ rot_y(np.pi/2) @ np.diag([1.1,1.1,1.1,1])))
    dyn, p = hall_common(T, dyn, 0.0)
    ca = np.arctan2(eye[2], eye[0]) + 0.75      # a point on the blades that stays in view
    labels = [L((np.cos(ca)*4.6, 1.5, np.sin(ca)*4.6), "TURBINE", "water pushes the blades", fade(t,0.6,11.2), dx=-260, dy=60),
              L((0,8.6,0), "SHAFT", "carries the spin upward", fade(t,3.9,11.2), dx=260, dy=-60, color=(255,170,60))]
    return dict(set="hall", eye=eye, tgt=tgt, fov=fov, env=HALL, dyn=dyn, parts=p, lights=hall_lights(T,0.0), labels=labels,
                shadow_center=(0,6,0), shadow_radius=28)

def scene5(t, A):
    T = STARTS[4] + t
    eye,tgt,fov = path(t, [(0,(0.0,8.4,15.3),(0,1.6,0),52), (3.0,(10,23.5,19),(0,14.5,0),50), (7.0,(2.5,21.5,17),(0,15.2,2),48),
                           (9.6,(-7,22.5,17),(0.5,15.4,1),50), (13.2,(1,31,27),(4,16,-2),50)])
    glow = ss(2.2, 4.5, t)
    dyn, p = hall_common(T, [], glow)
    rot = -OMEGA*T
    labels = [L((np.sin(0.1)*5.8, 17.1, np.cos(0.1)*5.8), "ROTOR", "spinning magnets  N / S", fade(t,2.6,7.0), dx=-60, dy=-190, color=(255,110,100)),
              L((np.cos(np.pi/2+1.15)*7.8, 17.6, np.sin(np.pi/2+1.15)*7.8), "STATOR", "copper wire coils", fade(t,4.4,9.6), dx=-250, dy=-60, color=(255,160,80)),
              L((np.cos(np.pi/2-1.2)*7.9, 14.5, np.sin(np.pi/2-1.2)*7.9), "ELECTROMAGNETIC INDUCTION", "moving magnetic field + coil = current", fade(t,6.8,11.4), dx=90, dy=170, color=(255,220,70)),
              L((15,20.4,-5), "ELECTRICITY OUT", None, fade(t,9.4,12.6), dx=-40, dy=-90, color=(255,220,70))]
    return dict(set="hall", eye=eye, tgt=tgt, fov=fov, env=HALL, dyn=dyn, parts=p, lights=hall_lights(T,glow), labels=labels,
                energy=glow, front=60*ss(3.0,9.0,t), shadow_center=(0,12,0), shadow_radius=28)

def scene6(t, A):
    eye,tgt,fov = path(t, [(0,(3,13.5,54),(-15,7,34),48), (3.4,(-2,14.5,52),(-14,9,36),46), (6.4,(8,30,50),(-14,18,60),52),
                           (9.6,(13,37,62),(-14,16,92),52), (13.2,(17,36,88),(-10,10,122),52)])
    front = float(np.interp(t, [0.2,2.0,3.2,6.0,9.0,12.2], [0,18,26,55,100,175]))
    labels = [L((-19,9.2,36), "TRANSFORMER", "steps the voltage UP", fade(t,0.6,6.2), dx=-190, dy=-110, color=(255,210,70)),
              L((-13,22.4,54), "HIGH-VOLTAGE LINES", "long distance, low loss", fade(t,6.0,10.4), dx=250, dy=-70, color=(255,210,70))]
    return dict(set="world", eye=eye, tgt=tgt, fov=fov, env=GOLD, parts=np.concatenate([mist(STARTS[5]+t), spray(STARTS[5]+t), smoke(t, A["chimneys"])]),
                labels=labels, energy=1.0, front=front, volt=(ss(1.0,4.6,t), fade(t,0.8,9.0)),
                lights=[((-14,9,38), (1.4,0.9,0.25), 16)], shadow_center=(-8,6,70), shadow_radius=75)

def scene7(t, A):
    if t < HOUSE_AT:
        eye,tgt,fov = path(t, [(0,(12,44,70),(-6,6,130),50), (4.0,(18,42,78),(3,4,140),51), (HOUSE_AT+0.4,(27,37,94),(3,5,150),52)])
        city = float(np.interp(t, [0.5,5.8], [0.0,1.15]))
        lb = lambda a,title,s,dx,dy: L(a, title, None, fade(t,s,HOUSE_AT-0.2), dx=dx, dy=dy, color=(255,214,90))
        labels = [lb((-40,9,128),"HOMES",2.0,40,-90), lb((-15,14,130),"SCHOOL",3.0,-10,-150), lb((-16,16,151),"HOSPITAL",3.8,110,-120), lb((37,13,130),"FACTORY",4.8,-30,-120)]
        return dict(set="world", eye=eye, tgt=tgt, fov=fov, env=DUSK, parts=smoke(t, A["chimneys"]), labels=labels, energy=1.0, city=city,
                    lights=[((-8,9,112), (1.6,1.0,0.3), 22)], shadow_center=(0,5,145), shadow_radius=70)
    u = t - HOUSE_AT
    on = (STARTS[6] + t) >= CLICK
    click_t = CLICK - STARTS[6]
    eye,tgt,fov = path(t, [(HOUSE_AT,(1.5,7.6,23),(0,5.2,-2),44), (click_t,(1.2,7.3,20.5),(0.4,5.2,-2),44), (click_t+0.7,(1.0,7.3,20),(0.3,5.4,-2),44),
                           (click_t+2.6,(0.7,8.2,6.8),(0,8.35,-1),42), (13.2,(0.3,8.3,4.6),(0,8.4,-1),42)])
    raise_ = ss(click_t-1.1, click_t-0.08, t)
    arm = translate(5.33, 3.35, -6.0) @ rot_y(-0.0) @ rot_x(2.05*raise_) @ rot_z(0.10*raise_)
    dyn = [("arm", arm), ("bulb_on" if on else "bulb_off", np.eye(4)), ("lever_on" if on else "lever_off", np.eye(4))]
    flash = max(0, 1-(t-click_t)*3) if on else 0
    lights = [((0,8.0,0.5), (3.0+4*flash,2.1+3*flash,1.0+1.5*flash), 26), ((0,9.6,-6), (0.9,0.6,0.3), 12)] if on else [((-6,7,-5), (0.15,0.28,0.7), 16)]
    labels = [L((5.65,4.7,-7.6), "CLICK!", None, fade(t,click_t-0.05,click_t+1.3,0.12), dx=120, dy=-80, color=(120,240,140))]
    return dict(set="house", eye=eye, tgt=tgt, fov=fov, env=HOUSE_LIT if on else HOUSE_DIM, dyn=dyn, lights=lights, labels=labels,
                shadow_center=(0,5,0), shadow_radius=24)

def energy_stream(t):
    """Golden flow from the dam, along the lines, fanning out into the city."""
    main = [(-13,11,26),(-14,13,37),(-16,27,54),(-19,27,75),(-15,27,95),(-8,17,111)]
    ends = [(-40,7,134),(-16,19,152),(-30,24,172),(38,13,132),(40,21,160),(-2,8,178)]
    out = []
    reach = ss(0.4, 3.6, t)*2.0
    def along(pts, n, lo, hi):
        pts = np.array(pts, float); seg = np.linalg.norm(np.diff(pts,axis=0),axis=1); cum = np.r_[0,np.cumsum(seg)]
        for k in range(n):
            u = (k/n + t*11/cum[-1]) % 1
            if lo + (hi-lo)*u > reach: continue
            d = u*cum[-1]; i = min(np.searchsorted(cum,d,"right")-1, len(seg)-1); v = (d-cum[i])/seg[i]
            p = pts[i] + (pts[i+1]-pts[i])*v + (np.sin(k*2.3+t*4)*0.5, 1.2+np.sin(k*1.7+t*5)*0.5, 0)
            s = 0.55 + 0.55*((k*7) % 5 == 0)
            out.append(parts([p], (s,s,s), (255,205,60), emis=2.2))
    along(main, 120, 0.0, 1.0)
    for j,e in enumerate(ends):
        mid = ((e[0]-8)/2, max(e[1],17)+9, (e[2]+111)/2)
        along([(-8,17,111), mid, e], 34, 1.0, 2.0)
    return np.concatenate(out) if out else np.zeros((0,12), np.float32)

def scene8(t, A):
    eye,tgt,fov = path(t, [(0,(34,62,268),(-6,27,70),50), (5.0,(16,55,236),(-6,31,48),50), (12.6,(2,50,208),(-6,33,30),50)])
    T = STARTS[7]+t
    titles = []
    return dict(set="world", eye=eye, tgt=tgt, fov=fov, env=SUNSET, parts=np.concatenate([mist(T), spray(T), smoke(t, A["chimneys"]), energy_stream(t)]),
                lights=[((-14,14,40), (1.8,1.1,0.3), 34), ((-8,14,112), (1.8,1.1,0.3), 34)],
                energy=1.0, front=1e6, city=1.3, shadow_center=(0,8,60), shadow_radius=130,
                title=dict(lines=["FROM FLOWING WATER","TO ELECTRICITY!"], a=ss(0.6,1.4,t), y=0.09, size=96),
                title2=dict(lines=["POWERING A BRIGHTER FUTURE."], a=ss(4.2,5.0,t), y=0.36, size=50),
                fadeout=ss(10.9,12.0,t))

SCENES = [scene1,scene2,scene3,scene4,scene5,scene6,scene7,scene8]
