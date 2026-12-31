"""Original score, synthesised sound effects and voice mix. Writes mix.wav (48 kHz stereo)."""
import numpy as np, soundfile as sf
from scipy.signal import resample_poly, butter, sosfilt, fftconvolve
import main

SR=48000; DUR=60.0; N=int(SR*DUR)
rng=np.random.default_rng(7)

def buf(): return np.zeros((N,2),np.float32)
def add(b,sig,t,gain=1.0,pan=0.0):
    i=int(t*SR)
    if i>=N: return
    if i<0: sig=sig[-i:]; i=0
    n=min(len(sig),N-i)
    b[i:i+n,0]+=sig[:n]*gain*min(1.0,1.0-pan)
    b[i:i+n,1]+=sig[:n]*gain*min(1.0,1.0+pan)

def tt(d): return np.arange(int(d*SR))/SR
def hz(m): return 440.0*2**((m-69)/12)
def filt(x,lo=None,hi=None,order=2):
    if lo and hi: sos=butter(order,[lo,hi],'bandpass',fs=SR,output='sos')
    elif lo: sos=butter(order,lo,'highpass',fs=SR,output='sos')
    else: sos=butter(order,hi,'lowpass',fs=SR,output='sos')
    return sosfilt(sos,x).astype(np.float32)
def noise(d): return rng.standard_normal(int(d*SR)).astype(np.float32)
def fade(x,a=0.005,r=0.02):
    x=x.copy(); na=min(int(a*SR),len(x)); nr=min(int(r*SR),len(x))
    if na: x[:na]*=np.linspace(0,1,na)
    if nr: x[-nr:]*=np.linspace(1,0,nr)
    return x

# ---------- instruments ----------
def piano(m,d=1.6):
    t=tt(d); f=hz(m); x=np.zeros_like(t)
    for k,a in enumerate((1.0,0.45,0.22,0.12,0.07,0.04),1):
        fk=f*k*(1+0.0004*k*k)
        if fk<12000: x+=a*np.sin(2*np.pi*fk*t)*np.exp(-t*(1.8+0.9*k))
    x+=0.02*filt(noise(d),hi=2500)*np.exp(-t*60)
    return fade(x.astype(np.float32),0.004,0.25)*0.5
def pluck(m,d=1.4):
    f=hz(m); p=int(SR/f); n=int(d*SR)
    ring=filt(noise(p/SR+0.001)[:p],hi=4000); out=np.zeros(n,np.float32)
    for i in range(n):
        j=i%p; out[i]=ring[j]; ring[j]=0.996*0.5*(ring[j]+ring[(j+1)%p])
    return fade(out,0.002,0.2)*0.45
def bell(m,d=1.2):
    t=tt(d); f=hz(m)
    x=np.sin(2*np.pi*f*t)*np.exp(-t*4)+0.5*np.sin(2*np.pi*f*2.76*t)*np.exp(-t*7)+0.25*np.sin(2*np.pi*f*5.4*t)*np.exp(-t*11)
    return fade(x.astype(np.float32),0.002,0.1)*0.32
def strings(m,d,att=0.5,bright=2600,trem=0.0):
    t=tt(d); f=hz(m); x=np.zeros_like(t)
    for det,ph in ((-0.004,0.0),(0.0,1.7),(0.0045,3.9)):
        vib=1+0.004*np.sin(2*np.pi*5.2*t+ph)
        phase=2*np.pi*np.cumsum(f*(1+det)*vib)/SR+ph
        for k in range(1,9): x+=np.sin(k*phase)/k
    x=filt(x,hi=bright)
    if trem: x*=1-0.45*(0.5+0.5*np.sin(2*np.pi*trem*t))
    return fade(x,att,min(0.6,d/3))*0.09
def bass(m,d=0.45):
    t=tt(d); f=hz(m)
    x=np.sin(2*np.pi*f*t)+0.35*np.sin(4*np.pi*f*t)+0.12*np.sin(6*np.pi*f*t)
    return fade((x*np.exp(-t*4)).astype(np.float32),0.006,0.05)*0.5
def tuba(m,d=0.3):
    t=tt(d); f=hz(m); x=sum(np.sin(2*np.pi*f*k*t)/k**1.2 for k in range(1,7))
    return fade(filt(x,hi=900),0.02,0.08)*0.45
def reed(m,d=0.2):
    t=tt(d); f=hz(m)
    ph=2*np.pi*np.cumsum(f*(1+0.012*np.sin(2*np.pi*6*t)))/SR
    x=np.sin(ph)+0.55*np.sin(3*ph)+0.3*np.sin(5*ph)
    return fade(filt(x,hi=3200),0.012,0.04)*0.22
def kick():
    t=tt(0.28); f=45+95*np.exp(-t*30)
    return fade((np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t*13)).astype(np.float32),0.001,0.03)*0.8
def clap():
    x=filt(noise(0.2),900,5000); t=tt(0.2)
    env=np.exp(-t*24)+0.8*np.exp(-np.maximum(t-0.012,0)*40)*(t>0.012)
    return x*env.astype(np.float32)*0.22
def hat():
    t=tt(0.06); return filt(noise(0.06),lo=7000)*np.exp(-t*80).astype(np.float32)*0.14
def timp(m=36,d=1.4):
    t=tt(d); f=hz(m)*(1+0.25*np.exp(-t*18))
    x=np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t*3.2)
    x=x+0.25*filt(noise(d),hi=500)*np.exp(-t*14)
    return fade(x.astype(np.float32),0.002,0.2)*0.6
def cymbal(d=2.2):
    t=tt(d); return fade(filt(noise(d),lo=4200)*np.exp(-t*2.1).astype(np.float32),0.004,0.4)*0.22

# ---------- effects ----------
def boom():
    t=tt(2.0); f=32+75*np.exp(-t*6)
    x=np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t*2.1)+0.5*filt(noise(2.0),hi=350)*np.exp(-t*5)
    x=np.tanh(x*1.8)
    return fade(x.astype(np.float32),0.001,0.3)*0.8
def whoosh(d=0.7,up=True):
    x=noise(d); n=len(x); out=np.zeros(n,np.float32); seg=1024
    for i in range(0,n,seg):
        k=i/n; k=k if up else 1-k; c=300+4200*k*k
        out[i:i+seg]=filt(x[max(0,i-seg):i+seg],c*0.6,c*1.5)[-len(out[i:i+seg]):]
    env=np.sin(np.pi*np.linspace(0,1,n))**2
    return out*env.astype(np.float32)*0.55
def heartbeat(strong=1.0):
    def thump(f,a):
        t=tt(0.22); return (np.sin(2*np.pi*np.cumsum(f*(1+0.6*np.exp(-t*40)))/SR)*np.exp(-t*18)*a).astype(np.float32)
    x=np.zeros(int(0.5*SR),np.float32); a=thump(58,0.9); b=thump(48,0.6)
    x[:len(a)]+=a; s=int(0.17*SR); x[s:s+len(b)]+=b
    return x*strong
def sparkle(d=1.0,base=84):
    x=np.zeros(int((d+0.6)*SR),np.float32); scale=(0,4,7,9,12,16,19,21,24)
    for i,s in enumerate(scale):
        a=bell(base+s,0.55)*0.5; p=int(i*d/len(scale)*SR); x[p:p+len(a)]+=a[:len(x)-p]
    return x
def ding():
    x=bell(88,2.0)*1.4; y=bell(95,2.0)*0.7; return x+y
def step():
    t=tt(0.09); return (filt(noise(0.09),150,1400)*np.exp(-t*55)).astype(np.float32)*0.5
def boing(d=0.6):
    t=tt(d); f=170+240*(t/d)+90*np.sin(2*np.pi*11*t)*np.exp(-t*3)
    ph=2*np.pi*np.cumsum(f)/SR
    return fade(((np.sin(ph)+0.3*np.sin(2*ph))*np.exp(-t*3.5)).astype(np.float32),0.004,0.1)*0.45
def pop(f=600):
    t=tt(0.12); fr=f*(1+1.6*t/0.12)
    return fade((np.sin(2*np.pi*np.cumsum(fr)/SR)*np.exp(-t*28)).astype(np.float32),0.002,0.02)*0.5
def scratch():
    d=0.55; t=tt(d)
    f=900+700*np.sin(2*np.pi*4.6*t)*np.exp(-t*1.5)
    x=np.sign(np.sin(2*np.pi*np.cumsum(f)/SR))*0.25+filt(noise(d),700,4500)
    x*=np.abs(np.sin(2*np.pi*4.6*t))**0.4
    return fade(x.astype(np.float32),0.002,0.08)*0.5
def fw_launch():
    d=0.55; t=tt(d); f=600+1500*(t/d)**1.5
    return fade(((np.sin(2*np.pi*np.cumsum(f)/SR)*0.25+filt(noise(d),2000,6000)*0.3)*(t/d)).astype(np.float32),0.05,0.05)*0.22
def fw_boom():
    d=1.6; t=tt(d)
    x=filt(noise(d),hi=900)*np.exp(-t*4.5)*1.2+np.sin(2*np.pi*55*t)*np.exp(-t*6)
    cr=noise(d)*(rng.random(len(t))>0.996)*4.0; cr=filt(cr,lo=2500)*np.exp(-np.maximum(t-0.15,0)*2.6)*(t>0.15)
    return fade((x+cr*0.6).astype(np.float32),0.001,0.3)*0.4
def cheer(d=3.0):
    x=filt(noise(d),350,2600); t=tt(d)
    wob=1+0.3*np.sin(2*np.pi*6.3*t)+0.2*np.sin(2*np.pi*9.7*t+1)
    return fade((x*wob).astype(np.float32),0.5,1.2)*0.10
def crickets(d):
    t=tt(d)
    x=np.sin(2*np.pi*4300*t)*(np.sin(2*np.pi*28*t)>0.3)*(np.sin(2*np.pi*1.7*t)>0.2)
    return fade(x.astype(np.float32),0.5,0.5)*0.022
def birds(d):
    x=np.zeros(int(d*SR),np.float32); s=0.2
    while s<d-0.3:
        for k in range(int(rng.integers(2,4))):
            t=tt(0.09); f=rng.uniform(2600,3800)+1500*t/0.09
            c=(np.sin(2*np.pi*np.cumsum(f)/SR)*np.sin(np.pi*t/0.09)**2).astype(np.float32)*0.07
            p=int((s+k*0.12)*SR); x[p:p+len(c)]+=c[:len(x)-p]
        s+=rng.uniform(0.8,1.6)
    return x

# ======================================================
music=buf(); fx=buf()

# ---- 1 hook ----
add(fx,boom(),0.0,1.0)
for m in (33,45,52,57): add(music,strings(m,2.7,0.05,1500,7.0),0.0,1.1)
add(fx,heartbeat(),0.45,0.9); add(fx,heartbeat(),1.25,1.0)
add(fx,whoosh(0.8),1.85,0.9)
add(fx,pop(220),1.7,0.7); add(fx,filt(noise(0.25),1500,6000)*np.exp(-tt(0.25)*20).astype(np.float32),1.7,0.3)

# ---- 2 first meeting: romantic piano ----
beat=0.8
for i,(root,ch) in enumerate(((48,(60,64,67,72)),(47,(59,62,67,71)),(45,(57,60,64,69)),(41,(57,60,65,69)))):
    s=2.65+i*beat*2
    add(music,piano(root,2.2),s,0.8)
    for j,n in enumerate((ch[0],ch[1],ch[2],ch[3])): add(music,piano(n,1.6),s+j*beat/2,0.55,(-0.3,-0.1,0.1,0.3)[j])
for s,n in ((2.65,76),(3.45,79),(4.25,74),(5.05,72),(5.85,76),(6.65,81),(7.45,79),(8.25,77)): add(music,piano(n,1.8),s,0.65)
for m in (53,60,65,69): add(music,strings(m,2.6,0.8),6.45,0.8)
add(fx,birds(3.6),2.7,0.8)
for s in np.arange(2.75,4.55,0.42): add(fx,step(),float(s),0.55,-0.4)
add(fx,sparkle(1.1),6.5,0.8); add(fx,ding(),7.95,0.25); add(fx,heartbeat(),8.05,0.8); add(fx,heartbeat(),8.55,0.7)

# ---- 3 secret crush: soft guitar ----
for i,ch in enumerate(((45,52,57,60,64),(41,48,53,57,60),(48,52,55,60,64),(43,50,55,59,62))):
    s=9.0+i*1.75
    for j,n in enumerate((0,2,3,4,3,2,1,2)):
        add(music,pluck(ch[n],1.3),s+j*0.21875,0.75 if j==0 else 0.55,-0.2+0.06*j)
for s,n in ((9.4,72),(10.3,71),(11.0,69),(12.6,72),(13.6,71),(14.4,69),(15.2,64)): add(music,bell(n,1.4),s,0.35)
for s in (9.0,10.13,11.27): add(fx,whoosh(0.3),s-0.05,0.35)
for s in np.arange(9.2,12.3,0.48): add(fx,step(),float(s),0.35,0.45)
for s in np.arange(12.45,15.0,0.45): add(fx,step(),float(s),0.55,float(np.clip((s-13.7)/1.6,-0.7,0.7)))
add(fx,heartbeat(),12.85,0.9); add(fx,heartbeat(),14.2,0.7)
for m in (45,52,57,60): add(music,strings(m,2.0,0.8,1600),14.1,0.7)

# ---- 4 first smile: cute and bouncy ----
b=0.2915
chs=((48,(72,76,79)),(41,(72,77,81)),(43,(71,74,79)),(48,(72,76,84)))
for i,(root,ch) in enumerate(chs*2):
    s=16.0+i*b*3
    if s>22.7: break
    add(music,bass(root),s,0.7); add(music,bass(root+7),s+b*1.5,0.5)
    for j,n in enumerate((ch[0],ch[1],ch[2],ch[1],ch[2],ch[0])): add(music,bell(n,0.5),s+j*b/2,0.45,0.25 if j%2 else -0.25)
    if s>=19.8:
        add(music,kick(),s,0.6); add(music,clap(),s+b*1.5,0.8)
add(fx,sparkle(0.8,88),17.55,0.8); add(fx,pop(500),18.4,0.5)
add(fx,whoosh(0.4),19.7,0.6); add(fx,pop(380),19.9,0.9); add(fx,boing(0.45),19.92,0.5)
add(fx,sparkle(0.9,84),20.0,0.7); add(fx,cymbal(1.5),19.92,0.6)
for s in (19.95,20.48,21.0,21.52,22.04,22.57): add(fx,pop(int(rng.integers(500,900))),s,0.3,float(rng.uniform(-0.6,0.6)))
for i,n in enumerate((84,88,91,96,91,96)): add(fx,bell(n,0.4),21.2+i*0.09,0.4)

# ---- 5 realisation: emotional piano ----
add(fx,crickets(8.0),23.0,1.0,0.3)
for i,(root,ch) in enumerate(((45,(57,60,64)),(41,(57,60,65)),(48,(55,60,64)),(43,(55,59,62)))):
    s=23.05+i*2.0
    add(music,piano(root-12,2.6),s,0.8)
    for j,n in enumerate((ch[0],ch[1],ch[2],ch[1])): add(music,piano(n,1.8),s+j*0.5,0.5)
    for n in ch: add(music,strings(n,2.3,0.9,1800),s,0.45+0.12*i)
for s,n in ((23.05,76),(24.05,72),(25.05,77),(26.05,76),(27.05,79),(28.05,76),(29.05,79),(29.55,81),(30.05,83)): add(music,piano(n,2.0),s,0.7)
s=27.0; gap=0.9
while s<30.9:
    add(fx,heartbeat(),s,0.55+(s-27)*0.12); s+=gap; gap=max(0.45,gap*0.88)
add(fx,whoosh(0.5),28.65,0.5); add(fx,sparkle(0.7,86),29.7,0.7)

# ---- 6 confession: orchestral ----
for i,(root,ch) in enumerate(((36,(60,64,67)),(35,(62,67,71)),(33,(60,64,69)),(29,(60,65,69)),(31,(62,67,71)))):
    s=31.0+i*1.8; g=0.7+0.13*i
    add(music,strings(root,2.1,0.35,900),s,1.3*g); add(music,strings(root+12,2.1,0.4,1400),s,g)
    for n in ch: add(music,strings(n,2.1,0.45,3000),s,g); add(music,strings(n+12,2.1,0.8,3500),s,0.35*g)
    add(music,timp(root+12 if root<34 else root,1.3),s,0.35*g)
    for j,n in enumerate(ch*2): add(music,piano(n+12,1.0),s+j*0.3,0.28)
for s,n,d in ((31.0,76,1.8),(32.8,79,1.8),(34.6,81,0.9),(35.5,84,0.9),(36.4,81,1.8),(38.2,83,1.8)): add(music,strings(n,d+0.15,0.15,4200),s,0.9)
for s in np.arange(31.15,33.85,0.46): add(fx,step(),float(s),0.45,-0.3)
add(fx,whoosh(0.7),33.85,0.8); add(fx,sparkle(1.0),34.4,0.8); add(fx,whoosh(0.5),36.0,0.4); add(fx,sparkle(0.6,90),38.4,0.6)

# ---- 7 her answer: suspense, silence, ding, climax ----
for n,g in ((33,1.3),(45,0.9),(64,0.4)): add(music,strings(n,3.7,0.6,1200,8.0),40.0,g)
add(music,strings(65,2.2,1.6,2500,11.0),41.4,0.55)
s=40.15; gap=0.82
while s<43.55:
    add(fx,heartbeat(),s,0.95); s+=gap; gap=max(0.42,gap*0.86)
add(fx,ding(),44.55,0.55)
YES=45.0
add(fx,boom(),YES,0.45); add(music,cymbal(2.4),YES,1.3); add(music,timp(36,1.8),YES,0.9)
for n in (36,48,60,64,67,72,76,79): add(music,strings(n,2.2,0.02,4200),YES,0.85)
for i,n in enumerate((72,76,79,84,88,91,96)): add(music,bell(n,1.2),YES+i*0.07,0.6)
add(fx,sparkle(1.2,84),YES+0.1,0.9)
for i in range(10): add(fx,pop(int(rng.integers(450,1000))),YES+0.2+i*0.13,0.25,float(rng.uniform(-0.7,0.7)))

# ---- 8 happy ending ----
b=0.46875
for i,(root,ch) in enumerate(((48,(64,67,72)),(43,(62,67,71)),(45,(64,69,72)),(41,(65,69,72)))):
    s=47.0+i*b*4
    for k in range(4):
        u=s+k*b
        if u>54.5: break
        add(music,kick(),u,0.75); add(music,hat(),u+b/2,1.0,0.4)
        if k%2: add(music,clap(),u,0.9)
        add(music,bass(root),u,0.6); add(music,bass(root+12,0.2),u+b/2,0.4)
        for n in ch: add(music,piano(n,0.45),u+b/2,0.35)
    for n in ch: add(music,strings(n,b*4+0.2,0.15,3000),s,0.55)
for i,n in enumerate((76,79,84,83,79,74,79,83,81,84,88,86,84,81,84,88)):
    u=47.0+i*b
    if u<54.4: add(music,bell(n,0.8),u,0.55)
s=46.7; k=0
while s<54.6:   # same schedule as the fireworks on screen
    pan=float(rng.uniform(-0.7,0.7))
    add(fx,fw_launch(),s-0.55,0.7,pan)
    if s<54.3: add(fx,fw_boom(),s,0.75,pan)
    s+=0.55; k+=1
add(fx,cheer(5.0),47.1,0.8)

# ---- 9 twist ----
add(fx,scratch(),54.55,1.0)
b=0.25
line=((36,(0,2,4)),(43,(0,2,4)))
for i in range(int((59.0-55.0)/(b*2))):
    s=55.0+i*b*2
    add(music,tuba((36,31,33,31)[i%4]+12),s,0.75)
    for n in ((60,64,67),(59,62,67),(60,64,69),(59,62,65))[i%4]: add(music,reed(n,0.12),s+b,0.45)
for s,n,d in ((55.0,72,.2),(55.25,71,.2),(55.5,72,.2),(55.75,76,.45),(56.5,74,.2),(56.75,72,.2),(57.0,67,.45),(58.0,72,.2),(58.25,73,.2),(58.5,74,.2),(58.75,79,.4)):
    add(music,reed(n,d),s,0.75)
add(fx,sparkle(0.6,91),55.1,0.5)
for i in range(14): add(fx,bell(int(rng.choice((95,98,100,103))),0.25),55.3+i*0.14,0.28,float(rng.uniform(-0.6,0.6)))
add(fx,boing(0.6),57.28,1.0); add(fx,pop(300),57.75,0.8); add(fx,boing(0.35),57.95,0.5)

# ---------- voices ----------
def voice_bus():
    out=buf()
    def prep(a,sr=24000,target=0.13):
        a=resample_poly(a,SR,sr).astype(np.float32)
        a=filt(a,lo=90)
        a=a+0.25*filt(a,lo=3000)      # presence
        act=a[np.abs(a)>0.02]; a*=target/(np.sqrt(np.mean(act**2))+1e-9)
        return np.tanh(a*1.6)/1.6     # gentle compression
    for k,st in main.VO.items():
        who='girl' if k in ('g7','gig') else ('boy' if k[0]=='b' else 'narr')
        x=prep(main.wav(k),target={'narr':0.15,'boy':0.15,'girl':0.16 if k=='g7' else 0.11}[who])
        add(out,x,st,1.0,{'narr':0.0,'boy':-0.08,'girl':0.1}[who])
    # laughing crowd at the punchline, built from several of the voices
    for i,(when,pan) in enumerate(((58.75,0.6),(58.95,-0.6),(59.1,0.35),(59.2,-0.35))):
        x=prep(sf.read(f'laugh{i}.wav',dtype='float32')[0],target=0.055)
        add(out,x,when,1.0,pan)
    return out

voice=voice_bus()
# short cinematic room on voices and music
def reverb(x,d=1.1,mix=0.12):
    t=tt(d); wet=np.zeros_like(x)
    for c in range(2):
        ir=(noise(d)*np.exp(-t*5.5)).astype(np.float32); ir[:int(0.012*SR)]=0
        ir=filt(ir,200,5000); ir/=np.sqrt(np.sum(ir**2))
        wet[:,c]=fftconvolve(x[:,c],ir)[:len(x)]
    return x+wet*mix
voice=reverb(voice,0.8,0.09); music=reverb(music,1.6,0.28); fx=reverb(fx,1.2,0.14)

# the silence before the answer
gate=np.ones(N,np.float32)
a,b_=int(43.6*SR),int(44.95*SR); r=int(0.12*SR)
gate[a:a+r]=np.linspace(1,0.03,r); gate[a+r:b_]=0.03
music*=gate[:,None]

# duck music and effects under speech
env=np.abs(voice).max(axis=1)
win=int(0.05*SR); env=np.sqrt(fftconvolve(env**2,np.ones(win)/win,'same').clip(0))
env=np.clip(env/0.08,0,1)
win=int(0.25*SR); env=fftconvolve(env,np.ones(win)/win,'same').clip(0,1).astype(np.float32)
mix=voice*1.15 + music*(0.62*(1-0.55*env))[:,None] + fx*(0.75*(1-0.30*env))[:,None]
mix=np.tanh(mix*0.9)/0.9
tail=int(0.12*SR); mix[-tail:]*=np.linspace(1,0,tail)[:,None]
mix*=0.95/max(np.abs(mix).max(),0.95)
sf.write('mix.wav',mix,SR)
for n,x in (('voice',voice),('music',music),('fx',fx),('mix',mix)):
    print(n,'peak',round(float(np.abs(x).max()),2),'rms',round(float(np.sqrt(np.mean(x**2))),3))
