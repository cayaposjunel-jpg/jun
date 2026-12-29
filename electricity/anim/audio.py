"""Original score + synthesized effects + narration -> ../out/mix.wav (48 kHz stereo)."""
import os
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt, resample_poly, fftconvolve
from timeline import *
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "..", "out"), exist_ok=True)
SR = 48000; N = int(END*SR)
rng = np.random.default_rng(8)
def T(d): return np.arange(int(d*SR))/SR
def noise(d): return rng.standard_normal(int(d*SR))
def lp(x, f, o=2): return sosfilt(butter(o, f, "low", fs=SR, output="sos"), x)
def hp(x, f, o=2): return sosfilt(butter(o, f, "high", fs=SR, output="sos"), x)
def bp(x, a, b, o=2): return sosfilt(butter(o, [a,b], "band", fs=SR, output="sos"), x)
def env_adsr(n, a, r):
    e = np.ones(n); na, nr = min(int(a*SR), n), min(int(r*SR), n)
    if na: e[:na] *= np.linspace(0,1,na)
    if nr: e[-nr:] *= np.linspace(1,0,nr)
    return e
def mtof(m): return 440*2**((m-69)/12)

class Bus:
    def __init__(self): self.x = np.zeros((N,2))
    def add(self, sig, t, gain=1.0, pan=0.0):
        i = int(t*SR)
        if i >= N: return
        sig = np.asarray(sig)
        if sig.ndim == 1:
            sig = np.stack([sig*np.cos((pan+1)*np.pi/4), sig*np.sin((pan+1)*np.pi/4)], 1)*1.414
        j = min(N, i+len(sig)); self.x[i:j] += sig[:j-i]*gain

music, sfx, voice = Bus(), Bus(), Bus()

# ================================================================ MUSIC (original, D major, 96 BPM)
BPM = 96; BEAT = 60/BPM; BAR = 4*BEAT
CH = {"D":(50,[62,66,69,74]), "A":(45,[61,64,69,73]), "Bm":(47,[62,66,71,74]), "G":(43,[62,67,71,74]),
      "Em":(40,[64,67,71,76]), "F#m":(42,[61,66,69,73])}
PROG_A = ["D","A","Bm","G"]; PROG_B = ["Bm","G","D","A"]; PROG_C = ["G","A","F#m","Bm","Em","G","A","A"]

def saw(f, t, partials=9):
    out = 0
    for k in range(1, partials+1):
        if f*k > 9000: break
        out = out + np.sin(2*np.pi*f*k*t + k)/k
    return out*0.6
def pad(notes, d):
    t = T(d); L = R = 0
    for m in notes:
        f = mtof(m)
        L = L + saw(f*0.997, t, 6) + saw(f*1.002, t, 6); R = R + saw(f*1.004, t, 6) + saw(f*0.999, t, 6)
    e = env_adsr(len(t), 0.55, 0.7)
    return np.stack([lp(L,1700)*e, lp(R,1700)*e], 1)/len(notes)
def pluck(m, d=0.5, bright=1.0):
    t = T(d); f = mtof(m)
    s = np.sin(2*np.pi*f*t + 1.6*bright*np.exp(-t*14)*np.sin(2*np.pi*f*2*t)) + 0.3*np.sin(2*np.pi*f*2*t)*np.exp(-t*9)
    return s*np.exp(-t*7.5)*env_adsr(len(t), 0.004, 0.05)
def bell(m, d=1.8):
    t = T(d); f = mtof(m)
    s = np.sin(2*np.pi*f*t) + 0.5*np.sin(2*np.pi*f*2.76*t)*np.exp(-t*5) + 0.25*np.sin(2*np.pi*f*5.4*t)*np.exp(-t*9)
    return s*np.exp(-t*2.6)*env_adsr(len(t), 0.003, 0.2)
def bass(m, d):
    t = T(d); f = mtof(m)
    return (np.sin(2*np.pi*f*t) + 0.35*np.sin(2*np.pi*2*f*t) + 0.12*np.sin(2*np.pi*3*f*t))*env_adsr(len(t),0.008,0.08)*np.exp(-t*1.2)
def kick():
    t = T(0.32); f = 46 + 90*np.exp(-t*30)
    return np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t*11)
def snare():
    t = T(0.25); return (bp(noise(0.25),900,6500)*np.exp(-t*18) + 0.4*np.sin(2*np.pi*185*t)*np.exp(-t*25))
def hat(d=0.06): return hp(noise(d), 7500)*np.exp(-T(d)*70)

# per-scene arrangement: (progression, pad, arp, bass, drums, lead, level)
def style(t):
    i = max(k for k in range(8) if STARTS[k] <= t + 0.3)
    return i, [
        (PROG_A, 0.9, 0.7, 0.5, 0, 1, 1.00),   # adventure opening
        (PROG_A, 1.0, 0.5, 0.35, 0, 0, 0.78),  # soft
        (PROG_B, 0.7, 0.9, 0.9, 1, 0, 0.95),   # building
        (PROG_B, 0.5, 0.8, 1.0, 3, 0, 1.00),   # mechanical rhythm
        (PROG_B, 0.9, 1.0, 0.8, 2, 0, 0.95),   # rising synth
        (PROG_A, 0.9, 0.7, 0.8, 2, 1, 0.95),   # inspirational
        (PROG_C, 1.0, 0.8, 0.9, 2, 1, 1.05),   # uplifting
        (PROG_C, 1.2, 0.5, 0.7, 0, 1, 1.10),   # cinematic ending
    ][i]

nbars = int(np.ceil(END/BAR))
LEAD = {"D":[(0,78,1.5),(1.5,76,.5),(2,74,1),(3,69,1)], "A":[(0,76,1.5),(1.5,73,.5),(2,69,2)],
        "Bm":[(0,74,1),(1,78,1),(2,81,1.5),(3.5,79,.5)], "G":[(0,79,1.5),(1.5,78,.5),(2,74,2)],
        "F#m":[(0,73,1),(1,76,1),(2,81,2)], "Em":[(0,76,1),(1,79,1),(2,83,2)]}
for b in range(nbars):
    t0 = b*BAR
    if t0 >= 87.4: break
    i, (prog, gp, ga, gb, drums, lead, lvl) = style(t0)
    name = prog[b % len(prog)]; root, notes = CH[name]
    music.add(pad([n-12 for n in notes[:3]] + [notes[3]-12], BAR+0.6), t0, 0.17*gp*lvl)
    order = [0,1,2,3,2,1,2,3]
    for s in range(8):
        v = notes[order[s]] + (12 if i in (4,6) and s % 4 == 3 else 0)
        music.add(pluck(v, 0.45, 0.8 if i == 1 else 1.1), t0 + s*BEAT/2, 0.10*ga*lvl*(1.0 if s % 2 == 0 else 0.7), pan=0.45*(-1)**s)
    if i == 4:                                   # rising sixteenth shimmer
        for s in range(16):
            music.add(pluck(notes[s % 4]+12, 0.25), t0+s*BEAT/4, 0.018 + 0.03*np.clip((t0-STARTS[4])/11,0,1), pan=0.6*np.sin(s))
    if drums == 3:
        for s in range(8): music.add(bass(root - 12*0, BEAT/2*0.9), t0+s*BEAT/2, 0.20*gb*lvl*(1 if s%2==0 else 0.65))
    else:
        for s,l in ((0,1.5),(1.5,0.5),(2,1.0),(3,1.0)): music.add(bass(root, l*BEAT), t0+s*BEAT, 0.24*gb*lvl)
    if drums:
        for s in ((0,1,2,3) if drums in (2,3) else (0,2)):
            music.add(kick(), t0+s*BEAT, 0.34*lvl)
        for s in (1,3): music.add(snare(), t0+s*BEAT, 0.085*lvl if drums != 1 else 0.05)
        for s in range(8): music.add(hat(), t0+(s+0.5)*BEAT/2 if drums == 3 else t0+s*BEAT/2, 0.045*lvl, pan=0.3*(-1)**s)
    if lead and i != 0 or (lead and t0 > 1):
        for beat, m, l in LEAD[name]:
            music.add(bell(m, l*BEAT+0.8), t0+beat*BEAT, 0.075*lvl, pan=0.15)
    if b % 4 == 3 and i in (2,3):                # snare roll into the next section
        for s in range(8): music.add(snare(), t0+3*BEAT+s*BEAT/8, 0.02+0.008*s)
# final chord + impact
for m in (38,50,57,62,66,69,74): music.add(pad([m], 4.6), 86.3, 0.085)
for k,m in enumerate((74,78,81,86)): music.add(bell(m, 3.0), 87.4+k*0.09, 0.11, pan=-0.4+k*0.27)

# ================================================================ SOUND EFFECTS
def lfo(d, f, depth, phase=0.0): return 1 + depth*np.sin(2*np.pi*f*T(d) + phase)
def stereo_noise(d, fn):
    return np.stack([fn(noise(d)), fn(noise(d))], 1)
def bed(sig, t0, t1, gain, fin=0.5, fout=0.5):
    n = int((t1-t0)*SR); sig = sig[:n]
    e = env_adsr(len(sig), fin, fout)
    sfx.add(sig*(e[:,None] if sig.ndim == 2 else e), t0, gain)

def river(d): 
    x = stereo_noise(d, lambda n: bp(n, 250, 2600))
    x[:,0] *= lfo(d, 0.37, 0.25) * lfo(d, 5.3, 0.12); x[:,1] *= lfo(d, 0.29, 0.25, 2) * lfo(d, 4.1, 0.12, 1)
    return x
def splash(d=0.5):
    t = T(d); return bp(noise(d), 700, 5000)*np.exp(-t*9)*np.minimum(t*60,1)
def bubble():
    d = 0.09; t = T(d); f = 300 + 500*rng.random()
    return np.sin(2*np.pi*(f*t + 2200*t*t))*np.sin(np.pi*t/d)**2
def chirp():
    out = np.zeros(int(0.5*SR)); f0 = 2800 + 1400*rng.random()
    for k in range(int(rng.integers(2,5))):
        d = 0.07; t = T(d); s = np.sin(2*np.pi*(f0*t + (rng.random()-0.3)*9000*t*t))*np.sin(np.pi*t/d)**2
        i = int(k*0.1*SR); out[i:i+len(s)] += s[:len(out)-i]
    return out
def whoosh(d=1.3, lo=200, hi=3500):
    t = T(d); n = noise(d); seg = 24; out = np.zeros(len(t))
    for k in range(seg):                         # swept band-pass in overlapping slices
        c = lo*(hi/lo)**(np.sin(np.pi*(k+0.5)/seg))
        w = np.clip(1 - np.abs(t/d*seg - (k+0.5)), 0, 1)
        out += bp(n, c*0.6, c*1.5)*w
    return out*np.sin(np.pi*t/d)**2
def rumble(d): 
    x = stereo_noise(d, lambda n: lp(n, 140, 4))*3.0
    return x*lfo(d, 1.7, 0.2)[:,None]
def hum(d, f, harm=(1,0.5,0.35,0.2,0.12)):
    t = T(d); return sum(a*np.sin(2*np.pi*f*(k+1)*t) for k,a in enumerate(harm))*lfo(d, 0.8, 0.12)
def zap(d=0.35):
    t = T(d); gate = (lp(noise(d), 90) > 0).astype(float)
    return hp(noise(d), 2500)*lp(gate, 600)*np.exp(-t*8) + 0.3*np.sign(np.sin(2*np.pi*120*t))*np.exp(-t*12)
def clank(f=520):
    d = 0.7; t = T(d)
    return sum(np.sin(2*np.pi*f*r*t)*np.exp(-t*(7+3*k)) for k,r in enumerate((1,2.32,3.81,5.1)))/3
def impact(d=2.6):
    t = T(d); f = 38 + 70*np.exp(-t*9)
    return np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t*2.2) + lp(noise(d), 900)*np.exp(-t*5)*0.7

# transitions
for s in STARTS[1:]:
    sfx.add(whoosh(1.1), s-0.55, 0.20, pan=0.0)
sfx.add(whoosh(1.1), STARTS[6]+HOUSE_AT-0.55, 0.13)
# 1 intro: river, birds, cinematic whoosh
bed(river(10), 0, 9.9, 0.10, 1.0)
for _ in range(16): sfx.add(chirp(), 0.3+rng.random()*8.2, 0.05+0.04*rng.random(), pan=rng.uniform(-0.8,0.8))
sfx.add(whoosh(2.6, 120, 2500), 0.0, 0.26)
# 2 reservoir: gentle water, splashes, deep ambience
bed(river(9.6), 9.2, 18.8, 0.09)
bed(rumble(9.6), 9.2, 18.8, 0.05)
for _ in range(14): sfx.add(splash(), 9.6+rng.random()*8.4, 0.05+0.05*rng.random(), pan=rng.uniform(-0.8,0.8))
for _ in range(30): sfx.add(bubble(), 16.4+rng.random()*2.1, 0.05, pan=rng.uniform(-0.6,0.6))
sfx.add(clank(300), 17.3, 0.16); sfx.add(clank(240), 17.55, 0.14)   # gates open
# 3 penstock: rushing water + rumble + pressure
rush = stereo_noise(10.4, lambda n: bp(n, 180, 3200)) + stereo_noise(10.4, lambda n: lp(n, 500))*0.8
ramp = np.linspace(0.55, 1.25, len(rush))
bed(rush*ramp[:,None], 18.3, 28.7, 0.14, 0.3, 0.4)
bed(rumble(10.4), 18.3, 28.7, 0.14)
for tt in (20.0, 22.8, 25.0, 26.8): sfx.add(whoosh(1.2, 150, 1800), tt, 0.14, pan=rng.uniform(-0.5,0.5))
# 4 turbine: rotation, splashing, metallic
def spin(d, rate):
    t = T(d); am = (0.5+0.5*np.sin(2*np.pi*rate*t))**3
    return bp(noise(d), 120, 1400)*am*1.6 + hum(d, 62)*0.35
bed(spin(11.7, 5.2), 28.4, 40.1, 0.17)
bed(river(11.7), 28.4, 40.1, 0.055)
for tt in np.arange(28.9, 39.8, 1.93): sfx.add(clank(rng.uniform(380,640)), tt, 0.045, pan=rng.uniform(-0.6,0.6))
for tt in np.arange(29.2, 39.8, 0.9): sfx.add(splash(0.45), tt+rng.random()*0.3, 0.07, pan=rng.uniform(-0.6,0.6))
# 5 generator: hum, buzz, sparks
bed(hum(12.7, 100), 39.9, 52.6, 0.055)
bed(spin(12.7, 5.2)*0.5, 39.9, 52.6, 0.07)
t = T(12.7); buzz = lp(np.sign(np.sin(2*np.pi*120*t)), 2200)*np.clip((t-2.2)/2.3, 0, 1)
bed(buzz, 39.9, 52.6, 0.022)
t = T(4.0); riser = np.sin(2*np.pi*(180*t + 70*t*t))*(t/4.0)**2
sfx.add(riser*env_adsr(len(t),0.1,0.25), 40.8, 0.045)
for tt in (42.3, 43.1, 44.6, 46.2, 47.0, 48.6, 49.5, 50.7, 51.4): sfx.add(zap(), tt, 0.09, pan=rng.uniform(-0.7,0.7))
# 6 transformer: hum, buzz, electric whoosh
bed(hum(12.7, 120, (1,0.8,0.55,0.4,0.3,0.2)), 52.4, 65.1, 0.05, 0.4, 1.0)
for tt in (53.0, 54.6, 56.4): sfx.add(zap(0.45), tt, 0.10, pan=-0.3)
for tt in (55.2, 58.4, 61.4, 63.6): 
    sfx.add(whoosh(1.0, 800, 7000), tt, 0.12, pan=-0.6); sfx.add(zap(0.3), tt+0.45, 0.06, pan=0.4)
# 7 city: windows popping on, city ambience, switch, bulb
amb = stereo_noise(HOUSE_AT, lambda n: bp(n, 90, 700))
bed(amb, 65.0, 65.0+HOUSE_AT, 0.075)
for k in range(26):
    u = k/26; sfx.add(pluck(int(rng.choice([86,90,93,98])), 0.25, 0.4), 65.6+u*5.0+rng.random()*0.15, 0.032, pan=rng.uniform(-0.8,0.8))
for tt, f in ((66.2, 392), (66.45, 494)): 
    t = T(0.35); sfx.add((np.sin(2*np.pi*f*t)+np.sin(2*np.pi*f*1.25*t))*env_adsr(len(t),0.01,0.1), tt+2.0, 0.018, pan=0.5)
t = T(0.05); tick = hp(noise(0.05), 1800)*np.exp(-t*160) + np.sin(2*np.pi*2100*t)*np.exp(-t*90)
sfx.add(tick, CLICK-0.01, 0.55); sfx.add(tick, CLICK+0.055, 0.25)
t = T(0.2); pop = np.sin(2*np.pi*(420*t - 700*t*t))*np.exp(-t*28)
sfx.add(pop, CLICK+0.08, 0.40); sfx.add(bell(93, 1.6), CLICK+0.12, 0.10)
bed(hum(78.2-CLICK, 120, (1,0.3,0.1)), CLICK+0.1, 78.2, 0.012)
# 8 ending: river, magic shimmer, final impact
bed(river(12.2), 77.8, 90.0, 0.045, 1.0, 2.0)
for k in range(70):
    tt = 78.3 + k*0.12 + rng.random()*0.1
    if tt < 87: sfx.add(bell(int(rng.choice([86,88,90,93,95,98])), 0.9), tt, 0.008 + 0.006*rng.random(), pan=rng.uniform(-0.9,0.9))
sfx.add(whoosh(2.0, 300, 6000), 85.6, 0.18)
sfx.add(impact(), 87.35, 0.42)

# ================================================================ NARRATION
spans = []
for i, at in enumerate(NARR_AT):
    a, sr = sf.read(os.path.join(HERE, "..", "tts", f"n{i+1}.wav"))
    a = resample_poly(a, SR, sr)
    a = hp(a, 75)
    a = a + 0.22*hp(a, 3200)                                 # presence
    env = np.sqrt(lp(a**2, 8).clip(0))                       # gentle compression
    g = np.where(env > 0.09, (0.09/np.maximum(env,1e-6))**0.45, 1.0)
    a = a*g
    speaking = a[np.abs(a) > 0.01]
    a *= 0.135/np.sqrt(np.mean(speaking**2))                 # same loudness on every line
    voice.add(a, at, 1.0)
    spans.append((at, at+len(a)/SR))
    print(f"line {i+1}: {at:5.2f} - {at+len(a)/SR:5.2f}")
for (a0,a1),(b0,b1) in zip(spans, spans[1:]): assert a1 < b0, "narration overlaps"
assert spans[-1][1] < END

# ---- space on music, ducking under the voice
def reverb(x, secs, wet):
    t = T(secs); out = x.copy()
    for c in range(2):
        ir = rng.standard_normal(len(t))*np.exp(-t*6.5/secs); ir = lp(ir, 5000); ir /= np.sqrt(np.sum(ir**2))
        out[:,c] += wet*fftconvolve(x[:,c], ir)[:N]
    return out
music.x = reverb(music.x, 1.8, 0.28)
sfx.x = reverb(sfx.x, 0.9, 0.12)
voice.x = reverb(voice.x, 0.35, 0.05)
duck = np.zeros(N)
for a0,a1 in spans: duck[int(max(0,a0-0.25)*SR):int((a1+0.15)*SR)] = 1
duck = np.clip(lp(duck, 2.2, 1), 0, 1)

def rms(x, mask): return np.sqrt(np.mean(x[mask]**2))
talking = duck > 0.9
# set the balance under speech: music 15 dB and effects 14 dB below the narrator
v = rms(voice.x, talking)
mg = v*10**(-15/20)/rms(music.x, talking); sg = v*10**(-14/20)/rms(sfx.x, talking)
music_g = mg*(1 + (1-duck)*0.9)          # +5.6 dB in the gaps
sfx_g = sg*(1 + (1-duck)*0.5)
M = music.x*music_g[:,None]; S = sfx.x*sfx_g[:,None]
mix = voice.x + M + S
fade = np.ones(N); fi, fo = int(0.4*SR), int(1.4*SR); fade[:fi] = np.linspace(0,1,fi); fade[-fo:] = np.linspace(1,0,fo)**1.3
mix *= fade[:,None]
mix *= 0.89/np.max(np.abs(mix))
sf.write(os.path.join(HERE, "..", "out", "mix.wav"), mix.astype(np.float32), SR, subtype="PCM_24")
for i,(a0,a1) in enumerate(spans):
    m = np.zeros(N,bool); m[int(a0*SR):int(a1*SR)] = True
    print(f"line {i+1}: voice over music {20*np.log10(rms(voice.x,m)/rms(M,m)):.1f} dB, over effects {20*np.log10(rms(voice.x,m)/rms(S,m)):.1f} dB")
