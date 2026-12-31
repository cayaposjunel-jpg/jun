"""Original blocky characters (our own designs) with a small jointed rig."""
import math, numpy as np
from gl import T, S, Rx, Ry, Rz

BOY = dict(kind='boy', skin=(0.93,0.70,0.52), hair=(0.16,0.10,0.09), top=(0.10,0.62,0.66), top2=(0.96,0.92,0.82),
           bottom=(0.17,0.20,0.34), shoe=(0.95,0.95,0.95))
GIRL = dict(kind='girl', skin=(0.98,0.78,0.62), hair=(0.34,0.16,0.10), top=(0.97,0.45,0.55), top2=(1.0,0.90,0.86),
            bottom=(0.99,0.84,0.55), shoe=(0.80,0.20,0.32))

DEF = dict(pos=(0,0,0), yaw=0.0, lean=0.0, bob=0.0, tilt=0.0, turn=0.0, nod=0.0,
           arm_l=(0.0,0.08,0.12), arm_r=(0.0,0.08,0.12),     # (forward, outward, elbow)
           leg_l=(0.0,0.0), leg_r=(0.0,0.0),                 # (forward, knee bend)
           eyes='normal', mouth='smile', talk=0.0, brow=0.0, blush=0.0, blink=0.0, look=(0.0,0.0),
           sweat=0.0, tear=0.0, shades=False, crown=False, hold=None, scale=1.0)

def pose(**kw):
    p=dict(DEF); p.update(kw); return p

def walk(p, phase, amt=1.0):
    s=math.sin(phase)
    p['leg_l']=(0.55*s*amt, max(0,-math.cos(phase))*0.7*amt)
    p['leg_r']=(-0.55*s*amt, max(0,math.cos(phase))*0.7*amt)
    p['arm_l']=(-0.45*s*amt,0.08,0.25); p['arm_r']=(0.45*s*amt,0.08,0.25)
    p['bob']=abs(math.cos(phase))*0.09*amt
    return p

def draw_rose(sc, M):
    green=(0.16,0.50,0.20); red=(0.86,0.04,0.12)
    sc.cyl(M@T(0,0.45,0),0.045,1.1,green)
    sc.ball(M@T(0.14,0.45,0)@Rz(0.7),(0.17,0.06,0.09),green)
    sc.ball(M@T(-0.13,0.65,0)@Rz(-0.7),(0.15,0.055,0.08),green)
    sc.ball(M@T(0,1.08,0),(0.23,0.21,0.23),red,emis=0.12,rim=0.9)
    for i in range(6):
        a=i*math.pi/3
        sc.ball(M@T(math.sin(a)*0.19,1.06,math.cos(a)*0.19)@Ry(a)@Rx(0.35),(0.17,0.19,0.07),(0.95,0.10,0.18),rim=0.9)
    sc.ball(M@T(0,1.27,0),(0.11,0.09,0.11),(0.70,0.0,0.08))

def draw_wallet(sc, M):
    sc.box(M@T(-0.32,0,0)@Ry(0.35),(0.62,0.75,0.14),(0.42,0.24,0.12),r=0.06)
    sc.box(M@T(0.32,0,0)@Ry(-0.35),(0.62,0.75,0.14),(0.42,0.24,0.12),r=0.06)
    sc.box(M@T(0,0.02,0.02),(0.10,0.66,0.08),(0.05,0.03,0.02),r=0.03)

def character(sc, look, p):
    sk,hair,top,top2,bot,shoe=(look[k] for k in ('skin','hair','top','top2','bottom','shoe'))
    girl=look['kind']=='girl'; t=sc.time
    root=T(*p['pos'])@Ry(p['yaw'])@S(p['scale'])@T(0,p['bob'],0)
    kneel=max(0.0,min(p['leg_l'][1],p['leg_r'][1])-0.0)
    # hip height follows the straightest leg so feet stay near the ground
    def reach(leg):
        f,k=leg; return 0.78*math.cos(f)+0.78*math.cos(f-k)
    hip=max(reach(p['leg_l']),reach(p['leg_r']), 0.82)
    body=root@T(0,hip,0)
    for side,leg in ((-1,p['leg_l']),(1,p['leg_r'])):
        f,k=leg
        J=body@T(side*0.36,0,0)@Rx(-f)
        sc.box(J@T(0,-0.39,0),(0.62,0.84,0.66), sk if girl else bot, r=0.16)
        K=J@T(0,-0.78,0)@Rx(k)
        sc.box(K@T(0,-0.34,0),(0.58,0.74,0.62), sk if girl else bot, r=0.15)
        sc.box(K@T(0,-0.68,0.08),(0.66,0.30,0.84),shoe,r=0.13,spec=0.4)
        if girl: sc.box(K@T(0,-0.47,0),(0.60,0.18,0.64),(1,1,1),r=0.07)
    U=body@Rx(p['lean'])
    sc.box(U@T(0,0.78,0),(1.36,1.52,0.76),top,r=0.24)
    if girl:
        sc.add(('cyl',1,0.6), U@T(0,0.02,0)@S(0.98,0.82,0.66), bot, rim=0.5)
        sc.box(U@T(0,0.40,0),(1.40,0.16,0.80),shoe,r=0.06)
        sc.box(U@T(0,1.32,0.37),(0.62,0.20,0.06),top2,r=0.03)
        for s in (-1,1): sc.ball(U@T(s*0.13,1.20,0.42)@Rz(s*0.5),(0.14,0.085,0.05),shoe,spec=0.5)
        sc.ball(U@T(0,1.20,0.44),0.055,(1.0,0.85,0.3),emis=0.3)
    else:
        sc.box(U@T(0,0.10,0),(1.40,0.20,0.80),(0.07,0.45,0.50),r=0.08)
        sc.box(U@T(0,0.50,0.38),(0.84,0.40,0.07),(0.08,0.52,0.57),r=0.03)
        sc.box(U@T(0,1.46,0.02),(0.92,0.22,0.86),(0.08,0.52,0.57),r=0.10)
        for s in (-1,1): sc.cyl(U@T(s*0.17,1.13,0.42),0.03,0.44,top2)
        sc.heart(U@T(0.36,0.98,0.385),0.14,(0.98,0.30,0.36),spec=0.4)
    # arms
    hands={}
    for side,arm in ((-1,p['arm_l']),(1,p['arm_r'])):
        f,o,e=arm
        J=U@T(side*0.93,1.38,0)@Rz(side*o)@Rx(-f)
        sc.box(J@T(0,-0.32,0),(0.48,0.80,0.52),top,r=0.19)
        K=J@T(0,-0.66,0)@Rx(-e)
        sc.box(K@T(0,-0.24,0),(0.45,0.58,0.49),sk if girl else top,r=0.17)
        sc.box(K@T(0,-0.62,0),(0.42,0.40,0.46),sk,r=0.17)
        hands[side]=K@T(0,-0.68,0)
    if p['hold']=='rose':
        h=hands[1][:3,3]; draw_rose(sc, T(h[0],h[1]-0.3,h[2]+0.12)@Ry(p['yaw'])@Rz(-0.12)@S(p['scale']))
    if p['hold']=='wallet':
        a=hands[1][:3,3]; b=hands[-1][:3,3]; m=(a+b)/2
        draw_wallet(sc, T(m[0],m[1]+0.05,m[2]+0.22)@Ry(p['yaw'])@Rz(0.0))
    # head
    Hm=U@T(0,1.56,0)@Ry(p['turn'])@Rx(p['nod'])@Rz(p['tilt'])@T(0,0.66,0)
    sc.box(Hm,(1.34,1.24,1.18),sk,r=0.40,rim=0.45)
    z=0.592
    lx,ly=p['look']
    bl=p['blink']
    if (t*1.0+(1.7 if girl else 0.3))%3.3<0.13: bl=1.0
    for s in (-1,1):
        E=Hm@T(s*0.29+lx*0.07,0.05+ly*0.06,z)
        ey=p['eyes']
        if ey=='hearts':
            beat=1+0.18*abs(math.sin(t*9))
            sc.heart(E@T(0,0,0.03),0.17*beat,(1.0,0.08,0.22),emis=0.5)
        elif ey in ('closed','happy') or bl>0.5:
            curve=1 if ey=='happy' else -0.35
            for i in (-1,0,1):
                sc.box(E@T(i*0.075,(-abs(i)*0.045+0.02)*curve,0.012)@Rz(-i*0.5*curve),(0.10,0.052,0.04),(0.10,0.05,0.04),r=0.02)
        else:
            w,h=(0.22,0.31) if ey=='normal' else (0.27,0.38)
            sc.ball(E,(w/2+0.015,h/2+0.015,0.035),(0.11,0.055,0.045),spec=0.8,rim=0)
            sc.ball(E@T(0.035,0.065,0.035),(0.042,0.05,0.02),(1,1,1),emis=0.6,rim=0)
            sc.ball(E@T(-0.032,-0.055,0.033),(0.022,0.022,0.012),(1,1,1),emis=0.6,rim=0)
            if ey=='wide': sc.ball(E@T(-0.045,0.045,0.04),(0.02,0.02,0.012),(1,1,1),emis=0.8,rim=0)
            if girl:
                for k in range(2):
                    sc.box(E@T(s*(0.10+0.02*k),0.11-0.07*k,0.03)@Rz(s*(0.6-0.35*k)),(0.11,0.035,0.03),(0.10,0.04,0.03),r=0.012)
        br=p['brow']   # + determined, - worried
        sc.box(Hm@T(s*0.30,0.33+(0.04 if br<0 else 0),z+0.005)@Rz(s*br*0.42),(0.27,0.060,0.05),hair,r=0.025)
        if p['blush']>0:
            sc.ball(Hm@T(s*0.46,-0.17,z-0.02),(0.13*p['blush'],0.07*p['blush'],0.025),(1.0,0.42,0.48),emis=0.15,rim=0)
    m=p['mouth']; dark=(0.28,0.05,0.07); M=Hm@T(0,-0.29,z)
    talk=p['talk']
    if talk>0.08 and m in ('smile','flat','frown','grin'):
        if m=='grin': m='grin'
        else: m='talk'
    if m=='talk':
        hh=0.04+0.13*talk
        sc.ball(M,(0.13,hh,0.03),dark,rim=0); sc.ball(M@T(0,-hh*0.45,0.018),(0.08,hh*0.4,0.02),(0.90,0.35,0.40),rim=0)
    elif m in ('smile','frown'):
        d=1 if m=='smile' else -1
        for i in range(-3,4):
            x=i*0.055; sc.ball(M@T(x,d*(x*x*2.6-0.045),0.012),(0.045,0.034,0.026),dark,rim=0)
    elif m=='grin':
        hh=0.13+0.07*talk
        sc.ball(M,(0.23,hh,0.035),dark,rim=0)
        sc.box(M@T(0,hh*0.50,0.022),(0.30,0.075,0.03),(1,1,1),r=0.02,emis=0.2)
        sc.ball(M@T(0,-hh*0.5,0.02),(0.13,hh*0.38,0.025),(0.95,0.38,0.42),rim=0)
    elif m=='o':
        sc.ball(M,(0.09,0.12,0.035),dark,rim=0)
    elif m=='flat':
        sc.box(M@T(0,0,0.012),(0.24,0.045,0.035),dark,r=0.02)
    elif m=='wavy':
        for i in range(-4,5):
            sc.ball(M@T(i*0.05,0.025*math.sin(i*1.8),0.012),(0.038,0.03,0.025),dark,rim=0)
    if p['sweat']>0:
        fall=(t*0.6)%1.0
        sc.ball(Hm@T(0.56,0.32-fall*0.35,0.60),(0.07,0.11,0.05),(0.55,0.82,1.0),emis=0.35,spec=1.0)
    if p['tear']>0:
        for s in (-1,1):
            fall=(t*0.8+s*0.3)%1.0
            sc.ball(Hm@T(s*0.38,-0.10-fall*0.3,0.62),(0.055,0.085,0.04),(0.55,0.82,1.0),emis=0.35,spec=1.0)
    # hair
    sway=math.sin(t*2.1)*0.05
    if girl:
        sc.box(Hm@T(0,0.53,-0.04),(1.48,0.40,1.34),hair,r=0.19,spec=0.35,rim=0.8)
        sc.box(Hm@T(0,-0.20,-0.56)@Rx(0.04+sway),(1.50,1.90,0.34),hair,r=0.16,spec=0.3,rim=0.8)
        for s in (-1,1):
            sc.box(Hm@T(s*0.70,-0.08,-0.06)@Rz(s*(0.03+sway*0.6)),(0.26,1.34,0.92),hair,r=0.12,spec=0.3,rim=0.8)
            sc.box(Hm@T(s*0.62,-0.82,0.10)@Rz(s*(0.14+sway)),(0.22,0.56,0.40),hair,r=0.10,rim=0.8)
        sc.box(Hm@T(-0.30,0.45,0.60)@Rz(0.22),(0.82,0.20,0.14),hair,r=0.07,rim=0.8)
        sc.box(Hm@T(0.40,0.47,0.60)@Rz(-0.28),(0.60,0.18,0.14),hair,r=0.07,rim=0.8)
        F=Hm@T(0.62,0.50,0.62)
        for i in range(5):
            a=i*2*math.pi/5+0.3
            sc.ball(F@T(math.cos(a)*0.11,math.sin(a)*0.11,0),(0.09,0.09,0.05),(1.0,0.96,0.98),emis=0.2)
        sc.ball(F@T(0,0,0.04),0.06,(1.0,0.8,0.2),emis=0.3)
    else:
        sc.box(Hm@T(0,0.56,-0.06),(1.44,0.36,1.30),hair,r=0.17,spec=0.3,rim=0.8)
        sc.box(Hm@T(0,0.12,-0.55),(1.40,0.90,0.24),hair,r=0.11,rim=0.8)
        for s in (-1,1): sc.box(Hm@T(s*0.66,0.30,-0.14),(0.16,0.52,0.80),hair,r=0.07,rim=0.8)
        sc.box(Hm@T(0.02,0.72,0.04)@Rz(-0.05),(1.20,0.30,1.06),hair,r=0.14,spec=0.18,rim=0.8)
        for x,y,zz,rz,sz in ((-0.30,0.82,0.30,0.30,0.62),(0.22,0.86,0.24,-0.22,0.70),(0.48,0.70,0.34,-0.55,0.40)):
            sc.box(Hm@T(x,y,zz)@Rz(rz+sway*0.4),(sz,0.26,0.50),hair,r=0.07,spec=0.18,rim=0.8)
        sc.box(Hm@T(-0.26,0.53,0.565)@Rz(0.20),(0.86,0.26,0.10),hair,r=0.035,spec=0.1,rim=0.6)
        sc.box(Hm@T(0.40,0.55,0.565)@Rz(-0.25),(0.58,0.20,0.10),hair,r=0.035,spec=0.1,rim=0.6)
    if p['shades']:
        for s in (-1,1):
            sc.box(Hm@T(s*0.30,0.05,0.68),(0.48,0.32,0.08),(0.03,0.03,0.05),r=0.035,spec=1.2,rim=0.8)
            sc.box(Hm@T(s*0.36,0.12,0.73)@Rz(0.6),(0.04,0.18,0.02),(1,1,1),r=0.008,emis=0.5)
            sc.box(Hm@T(s*0.62,0.10,0.32),(0.06,0.07,0.72),(1.0,0.78,0.2),r=0.025,spec=1.0)
        sc.box(Hm@T(0,0.12,0.69),(0.16,0.07,0.06),(1.0,0.78,0.2),r=0.025,spec=1.0)
    if p['crown']:
        C=Hm@T(0,0.90,-0.02)
        gold=(1.0,0.76,0.16)
        sc.cyl(C,0.48,0.20,gold,emis=0.18,spec=1.2)
        for i in range(7):
            a=i*2*math.pi/7
            sc.add(('cyl',1,0.0),C@T(math.sin(a)*0.40,0.27,math.cos(a)*0.40)@S(0.12,0.36,0.12),gold,emis=0.18,spec=1.2)
            sc.ball(C@T(math.sin(a)*0.40,0.47,math.cos(a)*0.40),0.055,(1.0,0.25,0.45),emis=0.6)
