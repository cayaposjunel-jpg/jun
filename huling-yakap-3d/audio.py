import numpy as np, soundfile as sf
from scipy.signal import fftconvolve, butter, sosfilt, resample_poly
from timeline import L, CUE, SC, TOTAL, HERE
from voice import K

SR=44100; N=int((TOTAL+0.2)*SR)
rng=np.random.default_rng(4)
def buf(): return np.zeros((N,2),np.float32)
voice,music,sfx,amb=buf(),buf(),buf(),buf()

def put(dst,sig,at,gain=1.0,pan=0.0):
    i=int(at*SR)
    if i<0: sig=sig[-i:]; i=0
    n=min(len(sig),N-i)
    if n<=0: return
    dst[i:i+n,0]+=sig[:n]*gain*min(1,1-pan)
    dst[i:i+n,1]+=sig[:n]*gain*min(1,1+pan)
def filt(x,lo=None,hi=None,order=2):
    if lo and hi: s=butter(order,[lo,hi],'bandpass',fs=SR,output='sos')
    elif lo: s=butter(order,lo,'highpass',fs=SR,output='sos')
    else: s=butter(order,hi,'lowpass',fs=SR,output='sos')
    return sosfilt(s,x).astype(np.float32)
def noise(d): return rng.standard_normal(int(d*SR)).astype(np.float32)
def T(d): return np.arange(int(d*SR))/SR
def env(n,a,r):
    e=np.ones(n,np.float32); na,nr=min(n,int(a*SR)),min(n,int(r*SR))
    if na: e[:na]*=np.linspace(0,1,na)
    if nr: e[-nr:]*=np.linspace(1,0,nr)
    return e

# ---- instruments ----
SEMI={'C':0,'C#':1,'D':2,'D#':3,'E':4,'F':5,'F#':6,'G':7,'G#':8,'A':9,'A#':10,'B':11}
def hz(n): return 440*2**((SEMI[n[:-1]]+12*(int(n[-1])+1)-69)/12)
def piano(note,dur=2.2,vel=1.0):
    f=hz(note); t=T(dur); x=np.zeros_like(t)
    for k,a in enumerate((1,.55,.3,.18,.1,.06,.035),1):
        fk=f*k*(1+0.0003*k*k)
        if fk>9000: break
        x+=a*np.sin(2*np.pi*fk*t+k)*np.exp(-t*(1.1+0.75*k)*(0.6+f/700))
    x*=env(len(t),0.006,0.25)
    return (x*0.22*vel).astype(np.float32)
def violin(note,dur,vel=1.0):
    f=hz(note); t=T(dur)
    vib=1+0.006*np.sin(2*np.pi*5.4*t)*np.clip((t-0.25)*2.5,0,1)
    ph=2*np.pi*np.cumsum(f*vib)/SR
    x=sum(np.sin(k*ph)*a for k,a in enumerate((1,.6,.42,.28,.22,.12,.1,.06,.04),1))
    x=filt(x,180,3800,1)
    x*=env(len(t),min(0.35,dur*0.35),min(0.45,dur*0.35))
    return (x*0.075*vel).astype(np.float32)

CHORD={'C':('C3','G3','C4','E4'),'G':('G2','D3','B3','D4'),'Am':('A2','E3','A3','C4'),'F':('F2','C3','A3','C4'),
       'Dm':('D3','A3','D4','F4'),'E':('E2','B2','G#3','B3')}
def arpeggio(start,end,chords,bar,vel=1.0,pattern=(0,1,2,3,2,1)):
    t=start;i=0
    while t<end-0.3:
        c=CHORD[chords[i%len(chords)]]
        step=bar/len(pattern)
        for k,p in enumerate(pattern):
            if t+k*step<end: put(music,piano(c[p],2.4,vel*(1.15 if k==0 else 0.8)),t+k*step+rng.uniform(-.008,.008),pan=(p-1.5)*0.15)
        t+=bar;i+=1
def pad(start,end,chords,bar,vel=1.0):
    t=start;i=0
    while t<end-0.3:
        c=CHORD[chords[i%len(chords)]]
        d=min(bar+0.3,end-t)
        for n in c[1:3]: put(music,violin(n,d,vel*0.6),t,pan=0.25)
        t+=bar;i+=1
def melody(start,notes,beat,vel=1.0,inst='violin',end=1e9):
    t=start
    for n,b in notes:
        d=b*beat
        if n and t<end:
            if inst=='violin': put(music,violin(n,min(d+0.15,end-t+0.3),vel),t,pan=-0.15)
            else: put(music,piano(n,d+1.4,vel*1.5),t,pan=0.1)
        t+=d
    return t

THEME=[('E5',3),('D5',1),('C5',2),('A4',2), ('C5',3),('D5',1),('C5',2),('A4',2),
       ('G4',3),('C5',1),('E5',3),('D5',1), ('D5',2),('C5',1),('B4',1),('B4',4)]
HAPPY=[('E5',1),('G5',1),('E5',1),('C5',1),('D5',2),('B4',2),('C5',1),('E5',1),('A5',1),('E5',1),('F5',2),('C5',2)]

a,b=SC['s1']
arpeggio(a,b,['C','G','Am','F'],3.0,0.75)
melody(a+6.2,HAPPY*2,0.5,0.55,'piano',end=b-0.5)
a,b=SC['s2']
arpeggio(a+1.2,b,['Am','F','C','E'],3.9,0.7)
melody(L[7]['s']-0.5,THEME,0.62,0.65,'violin',end=b-0.3)
a,b=SC['s3']
arpeggio(a+0.5,b,['Am','Dm','E','Am'],4.4,0.6,(0,1,2,3))
pad(a+0.5,b,['Am','Dm','E','Am'],4.4,0.8)
melody(L[12]['s']-0.2,[('A4',2),('C5',2),('E5',4),('D5',2),('C5',2),('B4',3)],0.5,0.6,'violin',end=b-0.2)
# storm: low pulse that tightens, then total silence at the crash
a,b=SC['s4']; horn=CUE['horn'][0]; crash=CUE['crash'][0]
t=a+0.8; step=0.5; i=0
while t<horn:
    put(music,piano(('A1','A1','C2','A1','A1','A1','E2','A1')[i%8],0.9,0.8),t)
    put(music,violin(('A2','A2','C3','B2')[(i//8)%4],step*0.8,0.5),t)
    i+=1; t+=step; step=max(0.22,step*0.988)
d=horn-a-4
put(music,violin('E4',d,0.7)*np.linspace(0.1,0.6,int(d*SR)),a+4)
put(music,violin('F4',d*0.6,0.7)*np.linspace(0,0.6,int(d*0.6*SR)),horn-d*0.6)
melody(crash+2.2,[('E5',2),('C5',2),('A4',4)],0.55,0.55,'piano',end=b+1)
# hospital: a few piano notes, silence before the reveal
a,b=SC['s5']; flat=CUE['flat'][0]
arpeggio(a+0.8,L[19]['s']-0.3,['Am','F','Dm','E'],4.6,0.55,(0,2,3))
melody(L[19]['s'],[('C5',3),('B4',3),('A4',4)],0.55,0.45,'piano',end=flat-0.5)
cry=L[21]['s']+0.5
for n,g in (('A2',1.0),('E3',0.8),('C4',0.8)): put(music,violin(n,b-cry,g*1.2),cry)
melody(cry+0.3,[('E5',3),('D5',1),('C5',2),('A4',3)],0.6,1.15,'violin',end=b-0.3)
# goodbye theme
a,b=SC['s6']
arpeggio(a+0.5,b-1.5,['Am','F','C','G','Am','F','E','Am'],3.4,0.8)
melody(a+3.9,THEME,0.6,0.7,'violin',end=L[25]['s'])
pad(L[25]['s'],b-0.5,['F','C','Dm','E','Am'],3.6,0.8)
melody(L[27]['e']+0.4,[('E5',2),('A5',3),('G5',1),('E5',2),('F5',3),('E5',1),('D5',2),('C5',4)],0.55,0.95,'violin',end=b)
a,b=SC['end']
arpeggio(a+0.3,b-1.5,['Am','F','C','E'],2.6,0.95)
melody(a+0.4,[('E5',2),('D5',1),('C5',1),('B4',2),('C5',2),('A4',6)],0.55,0.8,'piano')
for n in ('A2','E3','A3'): put(music,piano(n,3.5,1.2),b-2.6)

# ---- rain, thunder, room tone ----
def rain_bed(a,b,g,muffled=False,fi=0.8,fo=0.8):
    d=b-a
    if muffled: x=filt(noise(d),150,1600)*0.5
    else:
        x=filt(noise(d),700,7500)*0.28+filt(noise(d),None,500)*0.12
        for k in range(int(d*38)):
            i=rng.integers(0,len(x)-500); x[i:i+160]+=filt(noise(160/SR),2000,None)*np.exp(-np.arange(160)/35)*rng.uniform(.1,.6)
    x*=env(len(x),fi,fo)
    put(amb,x,a,g,-0.1); put(amb,np.roll(x,911),a,g*0.5,0.4)
def thunder(at,g=1.0):
    d=4.0; t=T(d)
    x=filt(noise(d),None,170,3)*3.5*np.exp(-t*0.9)*(0.6+0.4*np.abs(np.sin(t*7.3)+np.sin(t*3.1))/2)
    x[:int(.35*SR)]+=filt(noise(.35),300,4000)*np.exp(-T(.35)*14)*0.9
    put(sfx,x*env(len(x),0.005,1.0),at,g*0.55)
a,b=SC['s2']; th=CUE['thunder'][0]
rain_bed(a,L[7]['s']-0.5,0.55); rain_bed(L[7]['s']-0.6,b,0.5,True)
thunder(th+0.2); thunder(th+4.4,0.6)
a,b=SC['s4']; th=CUE['thunder'][1]
rain_bed(a,horn+0.5,0.34); rain_bed(horn,crash,0.3,fi=0.2,fo=0.03); rain_bed(crash+1.0,b,0.45,fi=1.2)
thunder(th+0.15); thunder(th+5.2,0.8)
a,b=SC['s5']; rain_bed(a,flat,0.16,True); rain_bed(flat+2.6,b,0.22,True,1.5)
a,b=SC['end']; rain_bed(a,b,0.16,fi=1.5,fo=2.0)

def chirp(at,base,g):
    for k in range(int(rng.integers(2,5))):
        t=T(0.09); f=base+1300*t/0.09*rng.choice((-1,1))
        put(sfx,(np.sin(2*np.pi*np.cumsum(f)/SR)*env(len(t),.01,.04)).astype(np.float32),at+k*0.13,g,rng.uniform(-.8,.8))
for at in (0.3,2.4,4.1,6.0,7.6,14.0,19.0,25.5): chirp(at,3400+rng.uniform(-500,700),0.035)
def rooster(at,g):
    segs=((0.16,520,700),(0.14,700,620),(0.2,760,900),(0.65,920,560))
    x=[]
    for d,f0,f1 in segs:
        t=T(d); f=np.linspace(f0,f1,len(t))*(1+0.02*np.sin(2*np.pi*28*t)); ph=2*np.pi*np.cumsum(f)/SR
        x.append(sum(np.sin(k*ph)/k for k in range(1,9))*env(len(t),.015,.04)); x.append(np.zeros(int(.03*SR)))
    put(sfx,filt(np.concatenate(x),500,4200),at,g,0.5)
rooster(0.5,0.07)
# crickets + candle at night
a,b=SC['s3']
t=a
while t<b-0.6:
    tt=T(0.22); x=(np.sin(2*np.pi*4300*tt)*(np.sin(2*np.pi*32*tt)>0)*env(len(tt),.02,.05)).astype(np.float32)
    put(amb,x,t,0.022,0.6); put(amb,x,t+0.31,0.012,-0.6); t+=0.95

# ---- foley ----
def step_(at,g,wet=False):
    d=0.14; t=T(d)
    x=filt(noise(d),None,600)*np.exp(-t*40)*1.4
    if wet: x=x+filt(noise(d),1200,6000)*np.exp(-t*24)*0.8
    put(sfx,x,at,g)
a=SC['s2'][0]; u0=a+0.25*(L[7]['s']-0.5-a)
for at in np.arange(u0,L[7]['s']-0.7,0.46): step_(at,0.22,True)
for at in np.arange(L[8]['s'],L[8]['s']+1.2,0.33): step_(at,0.16)
a=SC['s4'][0]
for at in np.arange(a+0.3,horn,10/17/2): step_(at,0.33,True)
for at in np.arange(L[25]['s']-0.2,L[25]['s']+1.0,0.4): step_(at,0.14)

def cough(at,g=0.5):
    for off,d,k in ((0,0.2,1.0),(0.27,0.16,0.75),(0.75,0.24,0.9)):
        t=T(d)
        x=filt(noise(d),350,1500)*1.6+filt(noise(d),1500,4500)*0.4
        ph=2*np.pi*np.cumsum(np.linspace(270,170,len(t)))/SR
        x+=filt(sum(np.sin(j*ph)/j for j in range(1,8)),200,1300)*0.35
        put(voice,(x*np.exp(-t*17)*env(len(t),.008,.03)).astype(np.float32),at+off,g*k*0.35)
for at in CUE['cough']: cough(at)
def vox(ph,v,shift,at,g,pan):
    a_,sr=K.create(ph,voice=v,speed=1.05/shift,is_phonemes=True,trim=True)
    a_=resample_poly(a_,100,int(round(100*shift))); a_=resample_poly(a_,147,80).astype(np.float32)
    put(voice,a_/max(0.2,np.abs(a_).max())*0.4,at,g,pan)
lg=CUE['laugh'][0]
vox("hˈahahahˌaha!","ef_dora",1.22,lg-0.15,0.6,0.3)
vox("hˈahaha.","am_michael",0.95,lg,0.4,-0.3)

# truck: engine, horn, impact
d=crash-horn+0.9; t=T(d); eng=horn-0.9
x=(filt(noise(d),None,140,3)*3+np.sin(2*np.pi*np.cumsum(55+25*t)/SR)*0.5)*(t/d)**1.6
put(sfx,(x*env(len(t),.05,.01)).astype(np.float32),eng,0.5,0.4)
def hornblast(at,d,g):
    t=T(d); x=sum(np.sin(2*np.pi*f*k*t)/k for f in (311,370) for k in range(1,7))
    put(sfx,(filt(x,200,3000)*env(len(t),.02,.06)).astype(np.float32),at,g,0.3)
hornblast(horn,0.55,0.13); hornblast(horn+0.75,crash-horn-0.75,0.17)
t=T(0.7); screech=(np.sin(2*np.pi*np.cumsum(1900-500*t+60*np.sin(2*np.pi*31*t))/SR)*env(len(t),.05,.1)).astype(np.float32)
put(sfx,screech,crash-0.7,0.06,0.2)
t=T(1.6)
boom=np.sin(2*np.pi*np.cumsum(90*np.exp(-t*2.5)+30)/SR)*np.exp(-t*3.5)*1.1+filt(noise(1.6),80,3500)*np.exp(-t*9)*0.9
put(sfx,boom.astype(np.float32),crash,0.75)
for k in range(14):
    t=T(0.25); f=rng.uniform(2200,6500)
    put(sfx,(np.sin(2*np.pi*f*t)*np.exp(-t*28)).astype(np.float32),crash+0.05+rng.uniform(0,.5),0.05,rng.uniform(-.7,.7))
# slow drips after the crash
for at in (1.5,2.3,3.0,3.5,4.2):
    t=T(0.18); put(sfx,(np.sin(2*np.pi*np.cumsum(500+2400*t)/SR)*np.exp(-t*22)).astype(np.float32),crash+at,0.09,rng.uniform(-.4,.4))

# heart monitor, synced with the drawn trace
def beep(at,d,g):
    t=T(d); put(sfx,(np.sin(2*np.pi*988*t)*env(len(t),.004,.02)).astype(np.float32),at,g,0.35)
a,b=SC['s5']
k=int(a/1.05)
while (k+0.23)*1.05<flat:
    at=(k+0.23)*1.05; k+=1
    if at>a+0.4: beep(at,0.11,0.07)
d=3.0; t=T(d)
put(sfx,(np.sin(2*np.pi*988*t)*env(len(t),.01,1.4)).astype(np.float32),flat,0.085,0.2)
# heartbeat before the last words
for at in np.arange(L[19]['s']-1.0,L[19]['e'],1.15):
    for off,g in ((0,0.5),(0.22,0.35)):
        t=T(0.2); put(sfx,(np.sin(2*np.pi*55*t)*np.exp(-t*24)).astype(np.float32),at+off,g*0.6)
# sunset breeze and birds
a,b=SC['s6']
x=filt(noise(b-a),200,900)*(0.6+0.4*np.sin(2*np.pi*0.17*T(b-a)))
put(amb,(x*env(len(x),2,2)).astype(np.float32),a,0.06)
for at in (a+1.0,a+3.0,a+19.0,a+34.0): chirp(at,2900,0.022)

# ---- dialogue ----
for k,l in L.items():
    a_,sr=sf.read(HERE/f'tts/{k:02d}.wav',dtype='float32')
    if a_.ndim>1: a_=a_.mean(1)
    x=resample_poly(a_,SR//100,sr//100).astype(np.float32)
    x=filt(x,70,None)
    g={'N':1.15,'P':1.15,'R':1.1,'M':1.0}[l['who']]
    if k==15: g=1.4
    if k==19: g=0.95
    put(voice,x*env(len(x),.005,.03),l['s'],g,{'N':0,'P':-0.12,'R':0.12,'M':0.05}[l['who']])

def reverb(x,decay,wet):
    t=T(decay); out=x.copy()
    for c in (0,1):
        ir=filt(noise(decay)*np.exp(-t*6.9/decay),None,4500); ir/=np.sqrt(np.sum(ir**2))
        out[:,c]+=fftconvolve(x[:,c],ir)[:N]*wet
    return out
music=reverb(music,2.4,0.45)
vrev=reverb(voice,1.1,0.10)
a,b=SC['s5']; i,j=int(a*SR),int(b*SR)
vrev[i:j]=reverb(voice,1.8,0.22)[i:j]
voice=vrev

# duck music and ambience under speech
lv=np.abs(voice).max(1)
hop=441; lv=np.array([lv[i:i+hop].max() for i in range(0,N,hop)])
g=np.where(lv>0.03,1.0,0.0); sm=np.zeros_like(g); c=0
for i,v in enumerate(g):
    c+= (v-c)*(0.25 if v>c else 0.035); sm[i]=c
duck=np.interp(np.arange(N),np.arange(len(sm))*hop,sm).astype(np.float32)[:,None]
mix=voice+music*0.95*(1-0.66*duck)+amb*(1-0.55*duck)+sfx*(1-0.15*duck)
# a hard cut to silence right after the impact
i=int((crash+1.55)*SR); j=int((crash+2.1)*SR)
mix[i:j]*=np.linspace(1,0.15,j-i)[:,None]
mix=np.tanh(mix*1.25)/1.25
mix*=0.89/np.abs(mix).max()
mix[-int(0.6*SR):]*=np.linspace(1,0,int(0.6*SR))[:,None]
(HERE/'out').mkdir(exist_ok=True)
sf.write(HERE/'out/mix.wav',mix,SR)
for name,s in SC.items():
    i,j=int(s[0]*SR),int(s[1]*SR)
    v=voice[i:j]; m=(music*0.95*(1-0.66*duck)+amb*(1-0.55*duck))[i:j]
    on=np.abs(v).max(1)>0.05
    if on.any():
        print(name,'voice',round(20*np.log10(np.sqrt(np.mean(v[on]**2))+1e-9),1),'bed under voice',round(20*np.log10(np.sqrt(np.mean(m[on]**2))+1e-9),1))
    else: print(name,'no voice; bed',round(20*np.log10(np.sqrt(np.mean(m**2))+1e-9),1))
