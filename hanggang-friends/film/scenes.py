"""The nine scenes. build(t, talk) -> gl.Scene. talk = dict(boy=level, girl=level)."""
import math, random
import numpy as np
from gl import Scene, T, S, Rx, Ry, Rz
from chars import BOY, GIRL, character, pose, walk, draw_rose

SC=[0.0,2.6,9.0,16.0,23.0,31.0,40.0,47.0,54.6,60.0]

def clamp(x,a=0.0,b=1.0): return max(a,min(b,x))
def ramp(t,a,b):
    k=clamp((t-a)/(b-a)); return k*k*(3-2*k)
def lerp(a,b,k): return a+(b-a)*k
def lerp3(a,b,k): return tuple(lerp(x,y,k) for x,y in zip(a,b))
def outback(k):
    k=clamp(k); c=1.9; return 1+(c+1)*(k-1)**3+c*(k-1)**2
def cam(sc,eye,tgt,fov=36,roll=0.0,focus=None,shake=0.0):
    if shake:
        t=sc.time
        d=(math.sin(t*47)*shake, math.sin(t*59+1)*shake, 0)
        eye=tuple(e+x for e,x in zip(eye,d)); tgt=tuple(e+x*0.5 for e,x in zip(tgt,d))
    sc.cam=dict(eye=eye,tgt=tgt,fov=fov,roll=roll,focus=focus)
def move(sc,k,e0,t0,e1,t1,fov0=36,fov1=None,**kw):
    cam(sc,lerp3(e0,e1,k),lerp3(t0,t1,k),lerp(fov0,fov1 or fov0,k),**kw)

# ---------- environments ----------
ENV={
 'day':   dict(sun_dir=(0.55,0.75,0.60),sun_col=(2.0,1.68,1.22),amb_sky=(0.40,0.54,0.82),amb_gnd=(0.30,0.24,0.18),rim=(0.9,0.7,0.45),
               top=(0.05,0.20,0.70),hor=(0.50,0.66,0.90),glow=(1.0,0.75,0.45),fog=(0.62,0.70,0.85),clouds=0.85,cloud_col=(1.05,1.0,0.98),sky_sun=(-0.5,0.35,-0.75),fog_k=0.011),
 'morning':dict(sun_dir=(0.8,0.45,0.5),sun_col=(2.4,1.7,1.1),amb_sky=(0.55,0.60,0.90),amb_gnd=(0.30,0.20,0.16),rim=(1.0,0.65,0.4),
               top=(0.22,0.35,0.72),hor=(1.0,0.66,0.45),glow=(1.0,0.6,0.25),fog=(0.85,0.62,0.52),clouds=0.6,cloud_col=(1.15,0.85,0.7),sky_sun=(0.35,0.12,-0.9)),
 'evening':dict(sun_dir=(-0.75,0.42,0.55),sun_col=(2.2,1.15,0.75),amb_sky=(0.42,0.38,0.75),amb_gnd=(0.24,0.14,0.16),rim=(1.0,0.45,0.35),
               top=(0.07,0.06,0.28),hor=(0.95,0.36,0.30),glow=(1.0,0.45,0.2),fog=(0.55,0.26,0.32),clouds=0.7,cloud_col=(0.95,0.45,0.5),sky_sun=(-0.35,0.08,-0.92)),
 'sad':   dict(sun_dir=(0.3,0.8,0.55),sun_col=(1.0,1.05,1.2),amb_sky=(0.42,0.52,0.82),amb_gnd=(0.18,0.19,0.24),rim=(0.35,0.55,0.9),
               top=(0.13,0.19,0.36),hor=(0.42,0.50,0.66),glow=(0.3,0.4,0.6),fog=(0.30,0.37,0.52),clouds=0.9,cloud_col=(0.55,0.62,0.78),sky_sun=(0.3,0.3,-0.9)),
 'hook':  dict(sun_dir=(-0.6,0.45,0.65),sun_col=(2.0,0.85,0.75),amb_sky=(0.28,0.16,0.52),amb_gnd=(0.14,0.04,0.10),rim=(1.6,0.25,0.55),
               top=(0.015,0.004,0.06),hor=(0.42,0.03,0.13),glow=(0.9,0.1,0.2),fog=(0.16,0.015,0.08),clouds=0.6,cloud_col=(0.45,0.05,0.18),stars=0.7,sky_sun=(0,0.05,-1)),
 'night': dict(sun_dir=(-0.45,0.65,0.60),sun_col=(0.55,0.75,1.35),amb_sky=(0.16,0.22,0.55),amb_gnd=(0.07,0.07,0.14),rim=(0.45,0.7,1.6),
               top=(0.004,0.010,0.055),hor=(0.045,0.085,0.24),glow=(0.25,0.35,0.6),fog=(0.035,0.065,0.18),stars=1.0,moon=1.0,sky_sun=(0.10,0.27,-0.96)),
 'sunset':dict(sun_dir=(0.65,0.38,0.66),sun_col=(2.6,1.35,0.80),amb_sky=(0.55,0.40,0.78),amb_gnd=(0.30,0.16,0.16),rim=(1.5,0.65,0.35),
               top=(0.12,0.07,0.34),hor=(1.0,0.42,0.22),glow=(1.3,0.6,0.2),fog=(0.75,0.32,0.28),clouds=0.7,cloud_col=(1.1,0.45,0.45),sky_sun=(-0.08,0.085,-1.0)),
 'rich':  dict(sun_dir=(0.45,0.7,0.6),sun_col=(2.5,1.95,1.15),amb_sky=(0.65,0.62,0.85),amb_gnd=(0.42,0.30,0.14),rim=(1.3,1.0,0.4),
               top=(0.20,0.40,0.85),hor=(1.0,0.82,0.45),glow=(1.3,0.95,0.35),fog=(0.95,0.78,0.48),clouds=0.6,cloud_col=(1.2,1.0,0.75),sky_sun=(-0.3,0.25,-0.9)),
}
def env(sc,name,**over):
    sc.env=dict(ENV[name]); sc.env.update(over)

# ---------- scenery ----------
def ground(sc,col=(0.36,0.62,0.27),path=True,pcol=(0.80,0.70,0.58)):
    sc.box(T(0,-0.5,-20),(120,1,90),col,r=0.02,mat=1,rim=0.0,spec=0.0)
    if path: sc.box(T(0,0.012,0.6),(60,0.02,4.4),pcol,r=0.005,mat=2,rim=0.0,spec=0.05)

def tree(sc,x,z,leaf,h=1.0,seed=0):
    r=random.Random(seed)
    M=T(x,0,z)@S(h)
    sw=math.sin(sc.time*1.3+seed)*0.02
    sc.box(M@T(0,1.4,0),(0.65,2.8,0.65),(0.42,0.27,0.18),r=0.2)
    sc.box(M@T(0.35,2.5,0)@Rz(-0.7),(0.28,1.2,0.28),(0.42,0.27,0.18),r=0.1)
    C=M@T(0,3.5,0)@Rz(sw)
    for dx,dy,dz,s in ((0,0.25,0,2.3),(-1.0,-0.2,0.2,1.55),(1.05,-0.1,-0.1,1.65),(0.15,1.2,-0.1,1.45),(-0.45,0.75,0.6,1.2),(0.6,-0.4,0.75,1.1)):
        k=1+r.uniform(-0.08,0.08)
        col=tuple(clamp(c*k) for c in leaf)
        sc.box(C@T(dx,dy,dz)@Ry(r.uniform(-0.4,0.4)),(s,s*0.86,s),col,r=s*0.30,rim=0.55,spec=0.03)

def bush(sc,x,z,seed=0,flower=(1.0,0.45,0.6)):
    r=random.Random(seed)
    for i in range(3):
        sc.ball(T(x+(i-1)*0.45,0.25+0.08*(i==1),z),(0.45,0.36,0.4),(0.22,0.50,0.22),rim=0.5,spec=0.02)
    for i in range(7):
        sc.ball(T(x+r.uniform(-0.8,0.8),r.uniform(0.35,0.66),z+r.uniform(0.15,0.42)),0.085,flower,emis=0.2)

def lamp(sc,x,z,on=False):
    sc.cyl(T(x,1.7,z),0.09,3.4,(0.14,0.14,0.19),spec=0.6)
    sc.box(T(x,3.55,z),(0.42,0.46,0.42),(1.0,0.86,0.52),r=0.09,emis=1.6 if on else 0.0)
    sc.box(T(x,3.86,z),(0.62,0.14,0.62),(0.14,0.14,0.19),r=0.06)
    if on: sc.glow((x,3.55,z+0.25),1.1,(1.0,0.66,0.28),0.55)

def bench(sc,x,z,yaw=0.0):
    M=T(x,0,z)@Ry(yaw); wood=(0.60,0.37,0.20)
    for i in range(3): sc.box(M@T(0,0.80,-0.28+i*0.28),(2.6,0.12,0.24),wood,r=0.04)
    for i in range(2): sc.box(M@T(0,1.25+i*0.34,-0.52)@Rx(-0.15),(2.6,0.24,0.10),wood,r=0.04)
    for s in (-1,1): sc.box(M@T(s*1.1,0.40,-0.1),(0.16,0.80,0.72),(0.16,0.16,0.2),r=0.05)

def backdrop(sc,hill=(0.30,0.52,0.34),houses=True,lit=False):
    for i,(x,z,rx,ry) in enumerate(((-17,-34,14,7),(8,-40,18,9),(24,-32,12,6),(-2,-48,22,12))):
        sc.ball(T(x,-1.0,z),(rx,ry,6),tuple(c*(0.85+0.08*i) for c in hill),rim=0.2,spec=0.0)
    if houses:
        cols=((0.95,0.62,0.50),(0.60,0.75,0.95),(0.98,0.84,0.55),(0.75,0.62,0.90),(0.62,0.88,0.75))
        for i,x in enumerate((-13,-8.2,7.4,12.6,-2.6,2.8)):
            z=-19-(i%3)*2.0; h=2.6+(i*7%3)*0.8
            sc.box(T(x,h/2,z),(3.2,h,2.6),cols[i%5],r=0.15,spec=0.02)
            sc.add(('cyl',1,0.0),T(x,h+0.75,z)@Ry(math.pi/4)@S(2.55,1.5,2.2),(0.55,0.24,0.26),spec=0.05)
            for wx in (-0.75,0.75):
                sc.box(T(x+wx,h*0.62,z+1.32),(0.62,0.70,0.06),(1.0,0.85,0.5) if lit else (0.32,0.45,0.66),r=0.02,emis=1.2 if lit else 0.0,spec=0.8)

def park(sc,lit=False,leaf=(0.24,0.55,0.28),cherry=(0.98,0.62,0.74),hill=(0.30,0.52,0.34),gcol=(0.36,0.62,0.27),fountain_on=True):
    ground(sc,gcol); backdrop(sc,hill,True,lit)
    tree(sc,4.6,-4.5,cherry,1.15,1); tree(sc,-5.2,-6.0,leaf,1.2,2); tree(sc,-9.5,-3.5,cherry,1.0,3)
    tree(sc,9.0,-8.0,leaf,1.3,4); tree(sc,1.0,-12.0,leaf,1.2,5); tree(sc,-2.8,-11.0,cherry,0.95,6)
    for i,x in enumerate((-7,-4.2,3.0,6.3,9.4)): bush(sc,x,-2.6-(i%2)*0.5,i,(1.0,0.45,0.6) if i%2==0 else (1.0,0.88,0.35))
    lamp(sc,-3.4,-2.3,lit); lamp(sc,6.2,-2.3,lit)
    bench(sc,-6.0,-1.9,0.15)
    r=random.Random(9)
    for i in range(70):
        x=r.uniform(-11,11); z=r.choice((r.uniform(-8,-2.0),r.uniform(3.2,9)))
        sc.ball(T(x,0.07,z),0.07,r.choice(((1,0.95,0.95),(1.0,0.8,0.25),(0.95,0.45,0.65),(0.65,0.6,1.0))),emis=0.15)
        sc.box(T(x+0.12,0.09,z),(0.04,0.18,0.04),(0.24,0.55,0.22),r=0.01)
    if fountain_on:
        stone=(0.82,0.80,0.84)
        sc.cyl(T(0,0.30,-7.0),2.0,0.6,stone); sc.cyl(T(0,0.62,-7.0),1.8,0.06,(0.30,0.65,0.95),mat=3,spec=1.0)
        sc.cyl(T(0,1.15,-7.0),0.3,1.1,stone); sc.cyl(T(0,1.75,-7.0),0.85,0.18,stone)
        for i in range(36):
            k=(sc.time*0.9+i/36)%1.0; a=i*2.4
            sc.ball(T(math.sin(a)*k*1.2,1.85+2.2*k-3.3*k*k,-7.0+math.cos(a)*k*1.2),0.07,(0.75,0.90,1.0),emis=0.4,spec=1.0)

# ---------- particles ----------
def petals(sc,n,speed=1.0,area=(9,7,6),col=(1.0,0.66,0.76),tt=None,seed=3,center=(0,0,0)):
    r=random.Random(seed); t=sc.time if tt is None else tt
    for i in range(n):
        x0=r.uniform(-area[0],area[0]); z0=r.uniform(-area[2],area[2]*0.6); y0=r.uniform(0,area[1]); v=r.uniform(0.5,1.0)
        y=(y0-t*v*speed)%area[1]; x=((x0+t*0.6*speed+area[0])%(2*area[0]))-area[0]+math.sin(t*1.7+i)*0.25
        sc.ball(T(center[0]+x,center[1]+y,center[2]+z0)@Ry(t*2*speed+i)@Rx(t*1.6*speed+i*2),(0.11,0.025,0.075),col,emis=0.25,rim=0.6)

def sparkles(sc,center,n,rad,col=(1.0,0.9,0.55),size=0.22,seed=5):
    r=random.Random(seed); t=sc.time
    for i in range(n):
        a=r.uniform(0,6.28); y=r.uniform(-1,1); d=r.uniform(0.55,1.0)*rad; ph=r.random()
        k=(t*0.9+ph)%1.0
        sc.glow((center[0]+math.cos(a)*d,center[1]+y*rad*0.8+k*0.4,center[2]+math.sin(a)*d*0.3+0.5),size*(0.4+math.sin(k*math.pi)),col,math.sin(k*math.pi),True)

def fireflies(sc,n,seed=8,center=(0,0,0),spread=(7,4,4)):
    r=random.Random(seed); t=sc.time
    for i in range(n):
        x=r.uniform(-spread[0],spread[0]); y=r.uniform(0.4,spread[1]); z=r.uniform(-spread[2],spread[2]*0.5)
        p=(center[0]+x+math.sin(t*0.7+i)*0.5,center[1]+y+math.sin(t*1.1+i*2)*0.3,center[2]+z)
        sc.glow(p,0.14,(1.0,0.9,0.35),0.5+0.5*math.sin(t*3+i*1.7))

def rising_hearts(sc,center,t0,n=12,spread=1.6,size=0.2,seed=2,life=1.6):
    r=random.Random(seed)
    for i in range(n):
        a=sc.time-t0-i*life/n
        if a<0: continue
        k=(a%life)/life; dx=r.uniform(-spread,spread); dz=r.uniform(-0.4,0.6)
        s=size*outback(k*4)*(1-ramp(k,0.75,1.0))
        if s>0.01:
            sc.heart(T(center[0]+dx+math.sin(k*7+i)*0.18,center[1]+k*2.2,center[2]+dz)@Ry(math.sin(sc.time*3+i)*0.6),s,(1.0,0.16,0.38),emis=0.45,spec=0.8)

def burst(sc,center,t0,n=50,speed=4.5,life=1.4,kind='heart',seed=4):
    a=sc.time-t0
    if a<0 or a>life: return
    r=random.Random(seed)
    cols=((1.0,0.2,0.4),(1.0,0.6,0.75),(1.0,0.85,0.25),(0.4,0.8,1.0),(0.6,1.0,0.6))
    for i in range(n):
        th=r.uniform(0,6.28); ph=r.uniform(-0.3,1.3); v=r.uniform(0.4,1.0)*speed
        d=(1-math.exp(-3*a))/3*v*1.6
        p=(center[0]+math.cos(th)*math.cos(ph)*d, center[1]+math.sin(ph)*d-1.3*a*a, center[2]+math.sin(th)*math.cos(ph)*d*0.5)
        fade=1-ramp(a,life*0.6,life)
        if kind=='heart':
            sc.heart(T(*p)@Ry(th+a*3),0.17*fade+0.001,cols[i%2],emis=0.5)
        else:
            sc.box(T(*p)@Ry(th+a*7)@Rx(ph+a*9),(0.20,0.035,0.12),cols[i%5],r=0.012,emis=0.35)

def fireworks(sc,t0,t1):
    r=random.Random(21)
    cols=((1.0,0.35,0.5),(1.0,0.82,0.3),(0.35,0.75,1.0),(0.6,1.0,0.5),(0.85,0.5,1.0))
    t=sc.time; k=0; s=t0
    while s<t1:
        x=r.uniform(-7,7); y=r.uniform(6.0,11.5); z=r.uniform(-20,-13); col=cols[k%5]
        a=t-s
        if -0.55<a<0:
            q=1+a/0.55; sc.glow((x,y*q,z),0.35,(1.0,0.85,0.6),0.9)
            for j in range(1,6): sc.glow((x,y*q-j*0.3,z),0.22,(1.0,0.6,0.3),0.5-j*0.08)
        if 0<=a<1.5:
            fade=(1-a/1.5)**1.3
            for ring,n,rv in ((0,46,4.2),(1,24,2.3)):
                for i in range(n):
                    th=i*2.39996+ring; yy=1-2*(i+0.5)/n; rr=math.sqrt(1-yy*yy)
                    for tr in range(3):
                        aa=max(a-tr*0.07,0); d=rv*(1-math.exp(-3.2*aa))
                        sc.glow((x+math.cos(th)*rr*d, y+yy*d-0.9*aa*aa, z+math.sin(th)*rr*d),0.30-tr*0.07,col,fade*(1-tr*0.3))
            if a<0.2: sc.glow((x,y,z),5.0*(1-a*3),col,0.5)
            sc.lights.append(((x*0.4,y*0.6,2.0,18.0),tuple(c*fade*1.3 for c in col)))
        s+=0.55; k+=1

def rose_arch(sc,x,z):
    wood=(0.95,0.92,0.95)
    for s in (-1,1): sc.box(T(x+s*2.3,2.5,z),(0.28,5.0,0.28),wood,r=0.08)
    r=random.Random(31)
    for i in range(46):
        a=math.pi*i/45
        px,py=x+math.cos(a)*2.3,5.0+math.sin(a)*1.5
        sc.ball(T(px,py,z),0.30,(0.20,0.46,0.22),rim=0.5,spec=0.02)
        sc.ball(T(px+r.uniform(-0.2,0.2),py+r.uniform(-0.2,0.2),z+0.27),r.uniform(0.11,0.19),r.choice(((0.90,0.06,0.18),(1.0,0.55,0.68),(1,0.94,0.95))),emis=0.18,rim=0.8)
    for s in (-1,1):
        for i in range(16):
            y=0.3+i*0.31
            sc.ball(T(x+s*2.3+math.sin(i*2.1)*0.2,y,z+0.2),0.19,(0.20,0.46,0.22),spec=0.02)
            if i%2==0: sc.ball(T(x+s*2.3+math.cos(i*1.7)*0.2,y+0.1,z+0.36),0.12,(0.95,0.20,0.34),emis=0.18,rim=0.8)

def candles(sc,z=2.3):
    for i,x in enumerate((-4.2,-3.1,3.1,4.2,-5.2,5.2)):
        sc.cyl(T(x,0.22,z-0.5*(i%2)),0.13,0.44,(1.0,0.96,0.90))
        f=1+0.15*math.sin(sc.time*17+i)
        sc.ball(T(x,0.55,z-0.5*(i%2)),(0.06,0.11*f,0.06),(1.0,0.72,0.25),emis=3.0)
        sc.glow((x,0.56,z-0.5*(i%2)+0.1),0.55*f,(1.0,0.6,0.2),0.6)

# ================= SCENE 1: hook =================
def s1(sc,t,talk):
    env(sc,'hook')
    ground(sc,(0.14,0.06,0.16),True,(0.28,0.14,0.24))
    for i,x in enumerate((-8,-4.5,5.0,8.5)): tree(sc,x,-9-(i%2)*3,(0.20,0.05,0.18),1.1,i)
    k=ramp(t,0.0,2.45)
    boom=math.exp(-t*3.5)
    shock=ramp(t,1.15,1.35)
    p=pose(pos=(0,0,0),mouth='frown' if shock<0.5 else 'o',eyes='normal' if shock<0.5 else 'wide',brow=-0.8,
           nod=lerp(0.22,-0.02,ramp(t,0.6,1.3)),tear=1.0 if t>1.5 else 0.0,talk=0,blush=0.6)
    character(sc,BOY,p)
    # giant heart that cracks in two
    beat=1+0.07*max(0,math.sin(t*7.5))**6+0.03*math.sin(t*7.5)
    crack=ramp(t,1.7,2.5)
    for h in (-1,1):
        sc.heart(T(h*(0.04+crack*0.85),5.6-crack*0.35,-2.2)@Rz(-h*crack*0.28),1.95*beat*outback(t*2.6),(0.92,0.03,0.18),half=h,emis=0.45,spec=1.0,rim=0.9)
    sc.glow((0,5.6,-3.4),5.5,(1.0,0.05,0.2),0.38*beat)
    sc.lights.append(((2.6,4.0,1.2,8.0),(2.2,0.2,0.6)))
    sc.lights.append(((-2.8,2.0,2.0,8.0),(0.25,0.35,1.4)))
    petals(sc,60,0.7,(7,9,4),(0.85,0.08,0.22))
    move(sc,k,(2.4,3.4,17.5),(0,3.9,0),(0.0,3.95,7.6),(0,3.9,0),40,36,shake=0.12*boom+(0.05 if 1.7<t<2.0 else 0),focus=None)
    sc.post=dict(flash=0.9*math.exp(-t*9),bloom=0.75,sat=1.15,vig=0.6,aperture=9,aber=0.012*boom+0.004,thr=0.7,
                 fade=0.0)

# ================= SCENE 2: first meeting =================
def s2(sc,t,talk):
    T0=SC[1]; u=t-T0
    slow=ramp(t,6.45,6.8)
    pt=u*(1.0) if t<6.5 else (6.5-T0)+(t-6.5)*0.22
    env(sc,'day')
    park(sc,fountain_on=True)
    # girl
    gx,gz=2.3,0.3
    tuck=ramp(t,7.0,7.5)
    gp=pose(pos=(gx,0,gz),yaw=-0.35,arm_r=lerp3((0.0,0.1,0.15),(0.9,0.45,2.2),tuck),
            tilt=0.12*tuck+0.03*math.sin(t),mouth='smile',eyes='happy' if t>7.6 and t<8.05 else 'normal',blush=0.7,
            arm_l=(0.15,0.1,0.3))
    # boy walks in then freezes
    wk=clamp((t-T0)/(4.6-T0))
    bx=lerp(-4.8,-1.9,wk)
    if t<4.6:
        bp=walk(pose(pos=(bx,0,0.5),yaw=math.pi/2,mouth='smile'),(t-T0)*7.5)
    else:
        turn=ramp(t,4.7,5.2)
        love=t>8.0
        bp=pose(pos=(bx,0,0.5),yaw=lerp(math.pi/2,0.75 if t<8.0 else 0.25,turn),turn=0.25*turn*(1-ramp(t,7.9,8.0)),
                eyes='hearts' if love else ('wide' if t>5.2 else 'normal'),mouth='o' if t>5.3 else 'smile',
                blush=ramp(t,6.0,8.0),brow=-0.3,lean=-0.08*ramp(t,5.2,5.6))
    character(sc,GIRL,gp); character(sc,BOY,bp)
    petals(sc,90,0.9,(9,8,6),tt=pt+4)
    post=dict(aperture=10,bloom=0.45)
    if t<4.6:
        k=ramp(t,T0,4.6)
        move(sc,k,(-1.9,5.4,22.0),(-1.0,2.5,0),(-0.5,3.8,17.5),(-0.4,2.7,0),38,36)
        post['flash']=0.8*math.exp(-(t-T0)*9)
    elif t<6.5:
        k=ramp(t,4.6,6.5)
        move(sc,k,(1.0,3.8,9.8),(bx+0.1,3.2,0.4),(0.4,3.7,7.2),(bx,3.4,0.4),32)
    elif t<8.0:
        k=(t-6.5)/1.5
        move(sc,k,(gx-1.7,3.9,8.2),(gx,3.35,gz),(gx-0.9,3.8,6.0),(gx,3.55,gz),31)
        post.update(bloom=0.95,thr=0.62,aperture=18,sat=1.18,tint=(1.07,0.98,1.0),flash=0.55*math.exp(-(t-6.5)*6))
        sparkles(sc,(gx,3.6,gz),22,1.7)
        rising_hearts(sc,(gx,2.6,gz-1.0),6.6,9,2.0,0.17)
        sc.lights.append(((gx+2,4.5,gz+1,7),(0.9,0.45,0.55)))
    else:
        k=(t-8.0)/1.0
        move(sc,k,(bx+1.0,3.7,7.0),(bx,3.55,0.5),(bx+0.6,3.7,5.6),(bx,3.6,0.5),30)
        post.update(bloom=0.7,aperture=16,flash=0.4*math.exp(-(t-8.0)*8))
        rising_hearts(sc,(bx,3.9,0.2),8.0,8,1.5,0.18,life=1.0)
    sc.post=post

# ================= SCENE 3: secret crush =================
def s3(sc,t,talk):
    T0=SC[2]; post=dict(aperture=11,bloom=0.4)
    if t<12.4:
        i=min(2,int((t-T0)/1.1333)); a=(t-T0)-i*1.1333; k=a/1.1333
        name=('morning','day','evening')[i]
        env(sc,name)
        park(sc,lit=(i==2),fountain_on=True)
        hx=-2.6
        out=ramp(a,0.0,0.35)
        tree(sc,hx-0.05,1.1,(0.20,0.50,0.25),1.6,12)
        bp=pose(pos=(hx+lerp(0.45,0.95,out),0,0.35),yaw=0.35,tilt=-0.16,turn=0.25,mouth='smile',blush=0.8,
                arm_l=(1.0,0.35,0.5),eyes='wide' if i==1 else 'normal',look=(0.8,0))
        character(sc,BOY,bp)
        gx=(0.5+k*1.2, 2.0-k*1.2, 0.7+k*1.1)[i]
        gp=walk(pose(pos=(gx,0,-0.6),yaw=(math.pi/2,-math.pi/2,math.pi/2)[i],mouth='smile'),t*6.5,0.75)
        character(sc,GIRL,gp)
        petals(sc,40,0.8)
        rising_hearts(sc,(hx+1.0,4.2,0.2),T0+0.2,5,0.5,0.14)
        move(sc,k,(0.3+0.3*i,4.0,17.2),(-0.35,2.8,0),(0.1+0.3*i,3.8,15.6),(-0.4,2.9,0),36)
        post['flash']=0.55*math.exp(-a*10)
        if i==2: post['bloom']=0.6
    else:
        env(sc,'sad'); d=ramp(t,12.4,15.9)
        park(sc,leaf=(0.22,0.42,0.34),cherry=(0.66,0.52,0.68),hill=(0.26,0.40,0.42),gcol=(0.28,0.47,0.33))
        gx=lerp(-6.5,7.5,clamp((t-12.4)/2.7))
        gp=walk(pose(pos=(gx,0,1.9),yaw=math.pi/2,mouth='smile',turn=0.12),t*7.0,0.8)
        wave=ramp(t,12.9,13.25)*(1-ramp(t,14.0,14.6))
        sad=ramp(t,14.0,14.7)
        bp=pose(pos=(0.3,0,-0.4),yaw=0.1,turn=clamp((gx-0.3)*0.12,-0.6,0.6)*(1-sad),
                arm_r=lerp3((0,0.08,0.12),(0.2,2.35,0.6+0.45*math.sin(t*14)),wave),
                mouth='frown' if sad>0.5 else ('grin' if wave>0.5 else 'flat'),brow=-1.0*sad,nod=0.34*sad,
                eyes='normal',blush=0.5*wave,look=(0,-0.8*sad))
        character(sc,BOY,bp); character(sc,GIRL,gp)
        petals(sc,30,0.5,col=(0.72,0.66,0.82))
        if t<14.2:
            k=ramp(t,12.4,14.2)
            move(sc,k,(0.9,3.9,14.0),(0.2,2.8,0),(0.6,3.8,12.0),(0.3,3.0,0),36,focus=12.4)
        else:
            k=ramp(t,14.2,16.0)
            move(sc,k,(0.9,3.3,9.0),(0.3,3.1,-0.4),(0.5,3.3,6.2),(0.3,3.2,-0.4),32)
            post['aperture']=18
        post.update(sat=lerp(1.0,0.72,d),vig=0.55,flash=0.4*math.exp(-(t-12.4)*9))
    sc.post=post

# ================= SCENE 4: first smile =================
def s4(sc,t,talk):
    T0=SC[3]; post=dict(aperture=12,bloom=0.45)
    env(sc,'day'); park(sc)
    gx,bx=2.0,-1.9
    look=ramp(t,16.7,17.3)
    smile=t>17.6
    wave=ramp(t,18.3,18.6)*(1-ramp(t,19.7,20.0))
    gp=pose(pos=(gx,0,0.2),yaw=lerp(0.9,-0.95,look),turn=-0.15*look,mouth='grin' if t>18.4 and t<19.8 else 'smile',
            eyes='happy' if 18.9<t<19.7 else 'normal',blush=ramp(t,17.6,18.6),tilt=0.14*ramp(t,18.0,18.5),
            arm_r=lerp3((0,0.08,0.12),(1.0,0.5,2.0+0.3*math.sin(t*11)),wave), talk=talk.get('girl',0))
    jump=t>19.9
    hop=abs(math.sin((t-19.9)*6.0))*1.15 if jump else 0
    up=ramp(t,19.9,20.2)
    bp=pose(pos=(bx,hop,0.3),yaw=(0.9 if not jump else 0.15),
            arm_l=lerp3((0,0.08,0.12),(0.2,2.6,0.4),up),arm_r=lerp3((0,0.08,0.12),(0.2,2.6,0.4),up),
            leg_l=(0.25,0.8) if jump and hop>0.4 else (0,0),leg_r=(-0.1,0.6) if jump and hop>0.4 else (0,0),
            eyes='happy' if jump and int(t*2)%2 else ('wide' if t>17.6 else 'normal'),
            mouth='grin' if jump else ('o' if smile else 'flat'),blush=ramp(t,17.6,18.4),talk=talk.get('boy',0),brow=-0.4 if not jump else 0)
    character(sc,GIRL,gp); character(sc,BOY,bp)
    petals(sc,55,0.9)
    if t<17.9:
        k=ramp(t,T0,17.9)
        move(sc,k,(-2.6,4.6,17.0),(0.0,2.9,0.2),(-1.6,4.2,13.8),(0.3,3.0,0.2),34)
        post['flash']=0.6*math.exp(-(t-T0)*9)
    elif t<19.9:
        k=ramp(t,17.9,19.9)
        move(sc,k,(gx-4.0,3.9,5.4),(gx,3.45,0.2),(gx-3.1,3.85,4.3),(gx,3.6,0.2),30)
        post.update(bloom=0.9,thr=0.65,aperture=20,tint=(1.07,0.99,0.99),sat=1.18,flash=0.45*math.exp(-(t-17.9)*8))
        sparkles(sc,(gx,3.7,0.2),24,1.5,seed=12)
        rising_hearts(sc,(gx,3.2,-0.6),18.2,7,1.4,0.14)
    else:
        a=t-19.9
        move(sc,ramp(t,19.9,23.0),(bx+0.8,1.7,12.5),(bx+0.2,3.7,0.3),(bx+1.6,2.2,14.0),(bx+0.5,3.6,0.3),40,shake=0.06*math.exp(-a*2))
        burst(sc,(bx,5.2,0.3),19.95,70,5.5,1.6,'confetti'); burst(sc,(bx,5.0,0.3),21.2,70,5.0,1.6,'confetti',seed=9)
        r=random.Random(17)
        for i in range(46):
            yy=9.5-((a*r.uniform(3,5)+r.uniform(0,8))%9.5)
            sc.cyl(T(bx+r.uniform(-4,4),yy,r.uniform(-2.5,1.5))@Ry(a*5+i)@Rx(math.pi/2+a*3),0.24,0.07,(1.0,0.78,0.16),emis=0.25,spec=1.4,rim=0.8)
        sparkles(sc,(bx,4.6,0.3),22,2.6,seed=13,size=0.3)
        post.update(bloom=0.7,sat=1.2,aperture=8,flash=0.7*math.exp(-a*7),zoom=1.0+0.05*math.exp(-a*5))
    sc.post=post

# ================= SCENE 5: realization (night) =================
def s5(sc,t,talk):
    T0=SC[4]; post=dict(aperture=12,bloom=0.8,thr=0.62,vig=0.5,sat=1.1)
    env(sc,'night')
    park(sc,lit=True,leaf=(0.14,0.34,0.30),cherry=(0.55,0.36,0.62),hill=(0.10,0.18,0.30),gcol=(0.20,0.40,0.32))
    bench(sc,0.0,0.0,0.0)
    stand=ramp(t,28.7,29.3)
    det=t>27.4
    if stand<0.5:
        bp=pose(pos=(0,0.12,lerp(0.15,0.7,stand*2)),yaw=0.12,leg_l=(1.45,1.45),leg_r=(1.45,1.45),
                arm_l=(0.55,0.05,0.6),arm_r=(0.55,0.05,0.6),
                nod=-0.28 if t<27.4 else 0.02,look=(0.0,0.7 if t<27.4 else 0),
                mouth='smile',brow=0.9 if det else -0.35,blush=0.8,eyes='normal' if t<27.9 else 'wide')
    else:
        up=ramp(t,29.3,29.8)
        bp=pose(pos=(0,0,1.25),yaw=0.08,brow=1.0,mouth='smile',blush=0.7,hold='rose' if up>0.5 else None,
                arm_r=lerp3((0,0.08,0.1),(1.15,0.25,0.9),up),arm_l=lerp3((0,0.08,0.1),(0.5,0.3,1.9),ramp(t,30.0,30.4)),
                eyes='normal',lean=-0.03)
    character(sc,BOY,bp)
    fireflies(sc,45)
    sc.lights.append(((1.8,3.6,2.6,7.0),(0.75,0.50,0.30)))
    sc.lights.append(((-3.0,3.0,0.5,7.0),(0.25,0.35,0.9)))
    if t<26.6:
        k=ramp(t,T0,26.6)
        move(sc,k,(-1.6,2.6,17.0),(0.1,4.3,0),(-0.5,3.0,12.0),(0.0,3.8,0),40)
        rising_hearts(sc,(0.6,4.6,0.2),23.8,9,1.0,0.22,life=2.2)
        post['flash']=0.0; post['fade']=1-ramp(t,T0,T0+0.35)
    elif t<28.7:
        k=ramp(t,26.6,28.7)
        move(sc,k,(1.6,3.1,7.6),(0,3.05,0.2),(0.6,3.2,5.4),(0,3.2,0.2),31)
        post.update(aperture=20,flash=0.3*math.exp(-(t-26.6)*8))
        rising_hearts(sc,(-0.9,3.6,-0.4),26.6,6,0.6,0.15,life=1.8)
    else:
        k=ramp(t,28.7,31.0)
        move(sc,k,(-1.4,1.9,10.5),(0,3.0,1.0),(0.9,2.6,8.2),(0.1,3.2,1.2),34)
        if t>29.7:
            sc.glow((0.95,3.3,2.0),1.3,(1.0,0.2,0.35),0.30*ramp(t,29.7,30.2))
            sparkles(sc,(0.9,3.3,1.4),12,0.8,(1.0,0.6,0.7),0.2,seed=41)
    beat=max(0,math.sin((t-27.0)*(5.5+max(0,t-28)*1.5)))**8 if t>27.0 else 0
    post['zoom']=1.0+0.018*beat
    post['tint']=(1+0.10*beat,1.0,1.0)
    sc.post=post

# ================= SCENE 6: confession =================
def s6(sc,t,talk):
    T0=SC[5]; post=dict(aperture=12,bloom=0.55,thr=0.75)
    env(sc,'sunset')
    park(sc,leaf=(0.26,0.46,0.26),cherry=(1.0,0.55,0.66),hill=(0.34,0.32,0.42),gcol=(0.40,0.52,0.26),fountain_on=False)
    rose_arch(sc,2.0,-0.9); candles(sc)
    gx=2.0;
    wk=clamp((t-T0)/2.9)
    bx=lerp(-5.8,-0.55,wk)
    kn=ramp(t,34.0,34.8)
    if t<33.9:
        bp=walk(pose(pos=(bx,0,0.3),yaw=math.pi/2,hold='rose',mouth='smile',blush=0.6),(t-T0)*6.6,0.8 if wk<1 else 0.0)
        bp['arm_r']=(0.55,0.15,1.0)
    else:
        bp=pose(pos=(-0.55,0,0.3),yaw=lerp(math.pi/2,1.02,kn),leg_l=(1.5*kn,1.55*kn),leg_r=(-0.05*kn,1.6*kn),
                arm_r=lerp3((0.55,0.15,1.0),(1.65,0.05,0.15),kn),arm_l=lerp3((0,0.08,0.12),(0.35,0.2,1.6),kn),
                hold='rose',nod=-0.20*kn,mouth='smile',blush=1.0,brow=-0.45,eyes='normal',talk=talk.get('boy',0),
                sweat=1.0 if t>35.2 else 0)
    surprised=t>37.0
    gasp=ramp(t,37.6,38.2)
    gp=pose(pos=(gx,0,0.2),yaw=lerp(-0.3,-1.02,ramp(t,32.0,32.8)),mouth='o' if surprised else 'smile',
            eyes='wide' if surprised else 'normal',blush=ramp(t,34.5,37.5),nod=0.14*kn,
            arm_l=lerp3((0.1,0.08,0.2),(1.05,0.05,2.3),gasp),arm_r=lerp3((0.1,0.08,0.2),(1.05,0.05,2.3),gasp),brow=-0.3 if surprised else 0)
    character(sc,BOY,bp); character(sc,GIRL,gp)
    petals(sc,100,0.75,(9,9,5),(1.0,0.45,0.55))
    fireflies(sc,18,center=(1,0,0))
    sc.lights.append(((0.7,4.0,3.2,8.0),(0.55,0.28,0.18)))
    if t<33.6:
        k=ramp(t,T0,33.6)
        move(sc,k,(-0.8,6.2,21.0),(0.3,3.3,0),(0.6,3.8,15.0),(0.6,3.0,0),38)
        post['flash']=0.65*math.exp(-(t-T0)*8)
    elif t<36.0:
        k=ramp(t,33.6,36.0)
        a=lerp(-0.42,0.20,k); d=lerp(13.6,11.6,k)
        cam(sc,(0.7+math.sin(a)*d,3.0,0.2+math.cos(a)*d),(0.7,2.7,0.2),36)
    elif t<38.4:
        k=ramp(t,36.0,38.4)
        move(sc,k,(3.2,3.9,6.6),(-0.55,2.95,0.3),(2.6,3.6,5.3),(-0.55,2.9,0.3),31)
        post.update(aperture=18,flash=0.3*math.exp(-(t-36.0)*8))
        sparkles(sc,(0.3,2.8,0.3),10,1.0,seed=51)
    else:
        k=ramp(t,38.4,40.0)
        move(sc,k,(gx-3.6,3.8,5.6),(gx,3.4,0.2),(gx-2.9,3.75,4.5),(gx,3.5,0.2),29)
        post.update(aperture=20,bloom=0.8,flash=0.35*math.exp(-(t-38.4)*8))
        sparkles(sc,(gx,3.6,0.2),14,1.4,seed=52)
    sc.post=post

# ================= SCENE 7: her answer =================
YES=45.0
def s7(sc,t,talk):
    T0=SC[6]; yes=t>=YES
    env(sc,'sunset')
    park(sc,leaf=(0.26,0.46,0.26),cherry=(1.0,0.55,0.66),hill=(0.34,0.32,0.42),gcol=(0.40,0.52,0.26),fountain_on=False)
    rose_arch(sc,2.0,-0.9); candles(sc)
    gx=2.0
    a=t-YES
    hold_t=min(t,43.6) if not yes else t
    bjump=abs(math.sin(a*6.5))*0.95 if a>0.75 else 0
    if not yes:
        bp=pose(pos=(-0.55,0,0.3),yaw=1.02,leg_l=(1.5,1.55),leg_r=(-0.05,1.6),arm_r=(1.65,0.05,0.15+0.05*math.sin(t*23)),arm_l=(0.35,0.2,1.6),
                hold='rose',nod=-0.2,mouth='wavy',eyes='normal',brow=-0.9,blush=0.8,sweat=1.0)
    else:
        up=ramp(t,YES+0.5,YES+0.8)
        bp=pose(pos=(-0.55,bjump,0.3),yaw=lerp(1.02,0.6,up),
                leg_l=lerp3((1.5,1.55),(0,0),up)[:2],leg_r=lerp3((-0.05,1.6),(0,0),up)[:2],
                arm_l=lerp3((0.35,0.2,1.6),(0.2,2.6,0.4),up),arm_r=lerp3((1.65,0.05,0.15),(0.2,2.6,0.4),up),
                mouth='grin',eyes='wide' if a<0.7 else 'happy',blush=1.0,tear=1.0 if a>0.4 else 0)
    smile=ramp(t,44.45,44.9)
    if not yes:
        gp=pose(pos=(gx,0,0.2),yaw=-1.02,arm_l=(1.05,0.05,2.3),arm_r=(1.05,0.05,2.3),
                mouth='smile' if t>44.45 else 'flat',eyes='closed' if 43.3<t<44.3 else 'normal',
                nod=0.30*ramp(t,42.0,42.8)*(1-smile)+0.05,blush=0.8,look=(0,-0.7 if 42.3<t<43.3 else 0),brow=-0.5*(1-smile))
    else:
        gp=pose(pos=(gx,abs(math.sin(a*6.5+1.2))*0.4 if a>0.8 else 0,0.2),yaw=lerp(-1.02,-0.6,ramp(t,YES+0.5,YES+0.9)),
                mouth='grin',eyes='happy',blush=1.0,talk=talk.get('girl',0),tilt=0.14,
                arm_l=lerp3((1.05,0.05,2.3),(0.4,2.2,0.5),ramp(t,YES+0.6,YES+0.9)),arm_r=lerp3((1.05,0.05,2.3),(0.4,2.2,0.5),ramp(t,YES+0.6,YES+0.9)))
    character(sc,BOY,bp); character(sc,GIRL,gp)
    petals(sc,70 if not yes else 110,0.75,(9,9,5),(1.0,0.45,0.55),tt=(T0+(t-T0)*0.15 if not yes else t))
    sc.lights.append(((0.7,4.0,3.2,8.0),(0.55,0.28,0.18)))
    post=dict(aperture=18,bloom=0.5,thr=0.75)
    beat=max(0,math.sin((t-40)*(6.0+(t-40)*1.3)))**8 if t<43.6 else 0
    if t<41.9:
        k=ramp(t,T0,41.9)
        move(sc,k,(3.0,3.5,6.6),(-0.5,2.9,0.3),(2.0,3.3,4.6),(-0.45,2.95,0.3),31)
    elif t<43.4:
        k=ramp(t,41.9,43.4)
        move(sc,k,(gx-3.6,3.6,5.6),(gx,3.4,0.2),(gx-3.0,3.6,4.7),(gx,3.4,0.2),29)
    elif not yes:
        k=ramp(t,43.4,YES)
        move(sc,k,(gx-3.2,3.55,3.9),(gx-0.1,3.45,0.2),(gx-2.9,3.6,3.6),(gx-0.1,3.45,0.2),30)
        post['aperture']=22
    elif a<0.95:
        move(sc,outback(a/0.45),(gx-2.6,3.6,3.2),(gx,3.5,0.2),(gx-4.6,3.9,6.0),(gx,3.4,0.2),32)
        post.update(aperture=16)
    else:
        move(sc,ramp(t,YES+0.95,47.0),(0.4,4.2,14.0),(0.7,3.5,0.2),(1.2,4.6,17.0),(0.7,3.5,0.2),37)
        post.update(aperture=8)
    if not yes:
        post.update(sat=lerp(0.85,0.32,ramp(t,41.0,44.0))+0.6*smile, vig=0.62, zoom=1.0+0.022*beat, tint=(0.95+0.14*beat,0.95,1.02),
                    flash=0.0, fade=0.05+0.22*ramp(t,43.4,44.2)*(1-smile))
    else:
        burst(sc,(0.7,3.6,-1.2),YES,80,6.0,1.8,'heart'); burst(sc,(0.7,4.4,-1.0),YES+0.25,90,5.0,1.7,'confetti')
        rising_hearts(sc,(0.7,3.0,-1.4),YES+0.2,14,2.6,0.24)
        sparkles(sc,(0.7,3.8,0.3),34,2.8,seed=61,size=0.34)
        sc.lights.append(((0.7,5.0,2.0,9.0),(0.9,0.35,0.5)))
        post.update(sat=1.28,bloom=0.95,thr=0.62,flash=0.95*math.exp(-a*5),zoom=1.0+0.07*math.exp(-a*5),vig=0.35)
    sc.post=post

# ================= SCENE 8: happy ending =================
def s8(sc,t,talk):
    T0=SC[7]
    env(sc,'night',moon=0.0,sky_sun=(0.4,0.5,-0.7),amb_sky=(0.24,0.26,0.66),sun_col=(0.8,0.8,1.3))
    park(sc,lit=True,leaf=(0.14,0.34,0.30),cherry=(0.75,0.42,0.66),hill=(0.10,0.16,0.30),gcol=(0.20,0.40,0.32),fountain_on=False)
    fireworks(sc,T0-0.3,SC[8])
    jumping=t<50.3
    hop=abs(math.sin((t-T0)*5.5))*(0.75 if jumping else 0.16)
    dance=math.sin((t-50.3)*2.6) if not jumping else 0
    bp=pose(pos=(-0.85+dance*0.25,hop,0.6),yaw=0.12+dance*0.35,
            arm_r=(0.1,0.55,0.35),arm_l=(0.2,2.5+0.25*math.sin(t*9),0.5),
            mouth='grin',eyes='happy' if (int(t*1.6)%3==0) else 'wide',blush=0.9,talk=talk.get('boy',0),
            leg_l=(0.2,0.55) if hop>0.35 else (0,0),leg_r=(-0.1,0.4) if hop>0.35 else (0,0))
    gp=pose(pos=(0.85+dance*0.25,abs(math.sin((t-T0)*5.5+0.5))*(0.4 if jumping else 0.16),0.6),yaw=-0.18+dance*0.35,
            arm_l=(0.1,0.55,0.35),arm_r=(0.3,1.9+0.3*math.sin(t*8),0.7),mouth='grin',eyes='happy' if int(t*1.3)%2 else 'normal',
            blush=1.0,tilt=0.10+0.06*math.sin(t*3))
    character(sc,BOY,bp); character(sc,GIRL,gp)
    fireflies(sc,35)
    rising_hearts(sc,(0,3.4,-0.3),T0+0.4,10,2.6,0.2,life=2.4)
    sc.lights.append(((2.0,4.0,3.5,9.0),(0.85,0.55,0.38)))
    sc.lights.append(((-3.0,3.5,1.0,8.0),(0.45,0.3,0.85)))
    post=dict(aperture=9,bloom=0.9,thr=0.62,sat=1.2,vig=0.4)
    if t<50.3:
        k=ramp(t,T0,50.3)
        move(sc,k,(-2.6,3.4,9.5),(-0.55,3.8,0.6),(-1.6,3.0,11.5),(-0.3,3.9,0.6),38)
        post['flash']=0.7*math.exp(-(t-T0)*8)
    else:
        k=ramp(t,50.3,SC[8])
        move(sc,k,(1.0,2.4,13.0),(0,4.0,0),(0.0,1.6,21.0),(0,4.7,0),40,focus=None)
        post.update(aperture=6,flash=0.3*math.exp(-(t-50.3)*8))
    sc.post=post

# ================= SCENE 9: the twist =================
def mansion(sc):
    ivory=(0.98,0.94,0.86); gold=(1.0,0.76,0.18); roof=(0.55,0.16,0.28)
    z=-11
    sc.box(T(0,3.6,z),(13,7.2,3),ivory,r=0.15,spec=0.05)
    for s in (-1,1):
        sc.box(T(s*8.4,2.9,z+0.3),(3.8,5.8,3.4),ivory,r=0.2)
        sc.add(('cyl',1,0.0),T(s*8.4,7.4,z+0.3)@Ry(math.pi/4)@S(3.0,3.2,3.0),roof)
        sc.ball(T(s*8.4,9.15,z+0.3),0.3,gold,emis=0.5,spec=1.5)
    for i,x in enumerate((-4.6,-2.8,2.8,4.6)):
        sc.cyl(T(x,2.9,z+2.0),0.32,5.8,(1,0.98,0.94),spec=0.5)
        sc.box(T(x,5.95,z+2.0),(0.85,0.3,0.85),gold,r=0.08,spec=1.4,emis=0.1)
    sc.box(T(0,6.4,z+2.0),(11,0.6,1.4),gold,r=0.12,spec=1.2)
    sc.add(('cyl',1,0.0),T(0,8.7,z+1.5)@Ry(math.pi/4)@S(5.2,3.6,1.6),roof)
    sc.box(T(0,1.6,z+1.55),(2.0,3.2,0.12),(0.40,0.18,0.14),r=0.05)
    sc.box(T(0,3.3,z+1.6),(2.4,0.3,0.2),gold,r=0.08,emis=0.2)
    for x in (-5.0,-2.2,2.2,5.0):
        for y in (2.0,4.6):
            sc.box(T(x,y,z+1.55),(1.0,1.3,0.08),(1.0,0.86,0.45),r=0.04,emis=0.9)
            sc.box(T(x,y+0.75,z+1.6),(1.3,0.18,0.14),gold,r=0.05,spec=1.0)

def coin(sc,M,s=1.0):
    sc.cyl(M,0.30*s,0.09*s,(1.0,0.76,0.15),emis=0.22,spec=1.5,rim=0.7)

def coin_pile(sc,x,z,rows,seed):
    r=random.Random(seed)
    for h in range(rows):
        n=(rows-h)*3+1; rad=(rows-h)*0.30
        for i in range(n):
            a=r.uniform(0,6.28); d=math.sqrt(r.random())*rad
            coin(sc,T(x+math.cos(a)*d,0.08+h*0.17,z+math.sin(a)*d)@Rz(r.uniform(-0.25,0.25))@Rx(r.uniform(-0.25,0.25)))
    for i in range(3):
        sc.glow((x+r.uniform(-0.8,0.8),0.4+r.uniform(0,rows*0.18),z+0.6),0.45*abs(math.sin(sc.time*4+i*2+seed)),(1.0,0.95,0.6),1.0,True)

def moth(sc,p):
    t=sc.time; f=math.sin(t*38)*0.9
    M=T(*p)@Ry(math.sin(t*3)*0.5)@S(1.9)
    sc.ball(M,(0.07,0.07,0.17),(0.42,0.34,0.28))
    for s in (-1,1):
        sc.ball(M@Rz(s*f*0.8)@T(s*0.19,0,0),(0.20,0.025,0.14),(0.80,0.74,0.62),emis=0.2)

def s9(sc,t,talk):
    T0=SC[8]
    env(sc,'rich')
    ground(sc,(0.42,0.66,0.30),False)
    sc.box(T(0,0.015,-3),(3.4,0.03,16),(0.80,0.08,0.16),r=0.01,mat=1,rim=0)
    mansion(sc)
    coin_pile(sc,3.6,-0.4,7,1); coin_pile(sc,-4.6,-2.6,6,2); coin_pile(sc,5.8,-3.4,8,3); coin_pile(sc,-6.6,-5,7,4)
    for s in (-1,1): tree(sc,s*11.5,-7,(0.24,0.55,0.28),1.1,s+3)
    broke=t>=57.3
    if not broke:
        a=t-T0
        flip=ramp(t,T0+0.35,T0+0.75)
        gp=pose(pos=(1.5,0,0.4),yaw=-0.2,shades=True,crown=True,mouth='smile' if t<56.5 else 'grin',blush=0.5,
                arm_r=(0.3,0.95,1.9),arm_l=(0.1,0.55,1.2),tilt=0.14*flip,nod=-0.08*flip)
        bp=pose(pos=(-1.6,0,0.6),yaw=0.5 if t<56.0 else 0.15,eyes='wide',mouth='o',brow=-0.6,
                turn=0.35*(1-ramp(t,56.2,56.7)),sweat=1.0 if t>56.0 else 0,
                arm_l=(0.05,0.12,0.15),arm_r=(0.05,0.12,0.15))
        character(sc,GIRL,gp); character(sc,BOY,bp)
        r=random.Random(77)
        for i in range(90):
            yy=10-((a*r.uniform(2.5,4.5)+r.uniform(0,9))%10)
            coin(sc,T(r.uniform(-5,7),yy,r.uniform(-5,0.0) if i%4 else r.uniform(0.0,1.5))@Ry(a*4+i)@Rx(math.pi/2+a*3+i),0.75)
        sparkles(sc,(1.5,4.2,0.4),18,1.8,seed=71,size=0.36)
    else:
        a=t-57.3
        laugh=t>57.85
        shake=abs(math.sin(t*19))*0.07 if laugh else 0
        bp=pose(pos=(-0.2,shake,1.2),yaw=0.05,hold='wallet',arm_l=(1.15,-0.12,0.75),arm_r=(1.15,-0.12,0.75),
                mouth='grin' if laugh else 'wavy',eyes='happy' if laugh and int(t*5)%2 else 'normal',brow=-1.0,
                tear=1.0,sweat=1.0,nod=0.05,talk=talk.get('boy',0),tilt=0.08*math.sin(t*9) if laugh else 0)
        character(sc,BOY,bp)
        gp=pose(pos=(2.4,0,-1.4),yaw=-0.45,shades=True,crown=True,mouth='grin',arm_r=(0.6,0.3,1.9),
                )
        character(sc,GIRL,gp)
        moth(sc,(-0.2+math.sin(a*4)*0.8,2.7+a*0.95,2.2))
        moth(sc,(0.5+math.sin(a*5+2)*0.5,2.3+a*0.6,2.0))
    post=dict(aperture=10,bloom=0.42,thr=0.9,sat=1.22,exposure=0.82)
    if not broke:
        k=ramp(t,T0+0.3,57.3)
        if t<T0+0.3:
            # record-scratch freeze on the reveal
            move(sc,0,(1.2,3.9,6.0),(1.5,3.7,0.4),(1.2,3.9,6.0),(1.5,3.7,0.4),30,roll=-0.09)
            post.update(sat=0.0,flash=0.8*math.exp(-(t-T0)*14),aber=0.02)
        else:
            move(sc,k,(0.6,3.5,7.2),(1.3,3.5,0.4),(-0.4,4.6,18.5),(0.0,3.6,-1.0),32,38)
            post.update(flash=0.6*math.exp(-(t-T0-0.3)*9))
    else:
        a=t-57.3
        punch=outback((t-57.75)/0.25) if t>57.75 else 0.0
        move(sc,punch,(0.5,3.2,11.0),(-0.1,2.9,1.2),(0.25,3.2,8.4),(-0.15,3.2,1.2),34,
             roll=0.05*math.sin(t*14) if t>57.85 else 0.0,shake=0.04 if t>57.85 else 0)
        post.update(aperture=16,flash=0.4*math.exp(-a*9))
        if t>59.25:
            post['iris']=lerp(1.25,0.0,ramp(t,59.3,59.93))
    sc.post=post

FUN=[s1,s2,s3,s4,s5,s6,s7,s8,s9]
def build(t,talk):
    i=max(k for k in range(9) if t>=SC[k]-1e-6)
    sc=Scene(t); sc.cam={}; FUN[i](sc,t,talk); return sc
