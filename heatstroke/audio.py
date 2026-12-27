"""Original chiptune score and sound effects, synthesised with numpy. No voices."""
import sys, wave
import numpy as np
import art

SR = 44100
N = int(art.DURATION * SR)
music, fx = np.zeros((N, 2)), np.zeros((N, 2))
rng = np.random.default_rng(7)

def add(bus, t, sig, vol=1.0, pan=0.0):
    i = int(t * SR)
    if i >= N: return
    sig = sig[:N - i]
    bus[i:i+len(sig), 0] += sig * vol * min(1, 1 - pan)
    bus[i:i+len(sig), 1] += sig * vol * min(1, 1 + pan)

def env(n, a=.005, r=.05):
    e = np.ones(n); na, nr = min(int(a*SR), n), min(int(r*SR), n)
    e[:na] *= np.linspace(0, 1, na); e[n-nr:] *= np.linspace(1, 0, nr)
    return e
def osc(f, dur, shape='sq', duty=.5, f1=None, vib=0.0):
    n = int(dur * SR); t = np.arange(n) / SR
    fr = f * ((f1 or f) / f) ** (t / max(dur, 1e-6)) * (1 + vib*np.sin(2*np.pi*6*t))
    p = np.cumsum(fr) / SR
    if shape == 'sq': return np.where(p % 1 < duty, 1.0, -1.0) - (2*duty - 1)
    if shape == 'tri': return np.round((2*np.abs(2*(p % 1) - 1) - 1) * 7) / 7
    return np.sin(2*np.pi*p)
def note(m): return 440 * 2 ** ((m - 69) / 12)
def tone(f, dur, shape='sq', a=.005, r=.05, **kw):
    s = osc(f, dur, shape, **kw); return s * env(len(s), a, r)
def noise(dur, hold=1, decay=None, a=.005, r=.05):
    """Held-sample noise; larger hold = lower, crunchier."""
    n = int(dur*SR); s = np.repeat(rng.uniform(-1, 1, n//hold + 1), hold)[:n]
    if decay: s = s * np.exp(-np.arange(n)/SR/decay)
    return s * env(n, a, r)
def smooth(s, k): return np.convolve(s, np.ones(k)/k, 'same')

# ------------------------------------------------------------ music
def arp(t0, t1, step, seq, vol, duty=.25):
    i, t = 0, t0
    while t < t1 - .01:
        s = tone(note(seq[i % len(seq)]), step*.9, duty=duty, r=step*.4)
        v = vol * min(1, (t - t0 + .3))
        add(music, t, s, v, -.35 if i % 2 else .35)
        add(music, t + step*1.5, s, v*.3, .5 if i % 2 else -.5)   # echo
        i += 1; t += step
def bass(t0, t1, step, roots, vol, per=8):
    i, t = 0, t0
    while t < t1 - .01:
        m = roots[(i//per) % len(roots)] + (12 if i % 4 == 2 else 0)
        add(music, t, tone(note(m), step*.85, 'tri', r=.04), vol)
        i += 1; t += step
def pad(t0, t1, chord, vol):
    for k, m in enumerate(chord):
        for det in (-.004, .004):
            s = tone(note(m)*(1+det), t1 - t0 + .6, 'tri', a=.8, r=.9, vib=.003)
            add(music, max(0, t0 - .3), s, vol, det*150)
def lead(t0, notes, step, vol):
    t = t0
    for m, beats in notes:
        if m:
            s = tone(note(m), step*beats*.95, duty=.5, a=.01, r=.08, vib=.006)
            add(music, t, s, vol, 0); add(music, t + step*.75, s, vol*.28, .4)
        t += step*beats
def drums(t0, t1, beat, vol, hats=True, double=False):
    i, t = 0, t0
    while t < t1 - .01:
        if i % 2 == 0: add(music, t, tone(130, .14, 'sin', f1=42, r=.05), vol*1.5)
        else: add(music, t, noise(.11, 3, .03), vol*.8)
        if hats:
            for k in range(2 if not double else 4):
                add(music, t + k*beat/(2 if not double else 4), noise(.03, 1, .008), vol*.25, .3)
        i += 1; t += beat

# 1: desert, mysterious, rising bass pulse
pad(0, 10, [45, 52, 57, 60], .045)
arp(.5, 8.5, .28, [69, 72, 76, 72, 69, 71, 76, 71], .045)
t, gap = 0.0, 1.2
while t < 10:
    add(music, t, tone(note(33), .3, 'tri', r=.15), .12 + .2*t/10); t += gap; gap = max(.32, gap*.88)
# 2: brain, dark melody
pad(10, 22, [43, 50, 55, 58], .04)
bass(10, 22, .3, [31, 31, 34, 30], .13)
lead(10.6, [(67,2),(70,2),(69,1),(65,1),(66,4),(67,2),(73,2),(72,1),(70,1),(66,4),(79,2),(78,2),(75,1),(72,1),(73,4)], .3, .05)
arp(16, 22, .15, [79, 82, 85, 88, 85, 82], .025, .125)
drums(16, 21.8, .6, .1, hats=False)
# 3: heart, fast percussion and deep bass
pad(22, 35, [40, 47, 52, 55], .035)
drums(22, 34.8, .4, .14)
drums(29, 34.8, .4, .05, double=True)
bass(22, 35, .2, [28, 28, 31, 26], .15, 16)
arp(24, 35, .1, [64, 67, 71, 76, 71, 67, 66, 70], .03)
lead(26, [(76,4),(74,2),(71,2),(72,4),(71,4),(79,4),(78,2),(74,2),(76,8)], .2, .045)
# 4: organs, synth pulses
for k, ch in enumerate([[38,45,50,53],[36,43,48,51],[34,41,46,50],[37,44,49,52]]):
    a = 35 + k*3.75; pad(a, a+3.75, ch, .05)
    for j in range(5):
        for m in ch[1:]: add(music, a + j*.75, tone(note(m+12), .3, duty=.125, r=.2), .03, (m % 3 - 1)*.4)
    bass(a, a+3.75, .25, [ch[0]-12], .14)
drums(38, 49.8, .5, .1)
lead(40, [(74,3),(77,1),(76,2),(72,2),(70,3),(74,1),(73,4),(81,3),(80,1),(77,2),(76,2),(73,8)], .25, .045)
# 5: hospital, emotional melody over suspense
for k, ch in enumerate([[45,52,57,60],[41,48,53,57],[48,55,60,64],[43,50,55,59],[45,52,57,60],[41,48,53,57]]):
    a = 50 + k*2.5; pad(a, a+2.5, ch, .055)
    arp(a, a+2.5, .1563, [ch[1]+12, ch[2]+12, ch[3]+12, ch[2]+12], .025)
    bass(a, a+2.5, .3125, [ch[0]-12], .11)
lead(50, [(76,4),(81,4),(77,4),(72,4),(79,4),(76,4),(74,6),(71,2),(72,4),(76,4),(81,4),(84,4)], .3125, .06)
drums(55, 64.6, .625, .08)
# 6: final
pad(65, 73, [33, 45, 52, 57, 60], .055)
arp(65, 71, .3, [69, 76, 81, 76, 72, 76], .03)
lead(65.4, [(64,4),(65,4),(64,4),(57,6)], .3, .05)

# ------------------------------------------------------------ sound effects
def heartbeat(t, vol=.5):
    for dt, f, v in ((0, 70, 1), (.17, 58, .7)):
        add(fx, t+dt, tone(f, .16, 'sin', f1=34, r=.1), vol*v)
def beep(t, f=1320, dur=.09, vol=.09, pan=0): add(fx, t, tone(f, dur, r=.02), vol, pan)
def alarm(t, n=3, vol=.07):
    for i in range(n):
        beep(t + i*.34, 932, .15, vol, -.3); beep(t + i*.34 + .17, 698, .15, vol, .3)
def whoosh(t, dur=.7, vol=.16):
    s = smooth(noise(dur, 2), 12) * np.sin(np.linspace(0, np.pi, int(dur*SR)))**2
    add(fx, t - dur/2, s, vol*2); add(fx, t - dur/2, tone(180, dur, 'sin', f1=900, a=.2, r=.2), vol*.35)
def boom(t, vol=.6):
    add(fx, t, tone(90, 1.6, 'sin', f1=26, r=.8), vol)
    add(fx, t, smooth(noise(1.2, 8, .3), 30), vol*.9)
def static(t, dur=.25, vol=.09):
    s = noise(dur, int(rng.integers(2, 14)))
    gate = np.repeat(rng.integers(0, 2, len(s)//700 + 1), 700)[:len(s)]
    add(fx, t, s*gate, vol, rng.uniform(-.7, .7))
def splash(t, vol=.14):
    add(fx, t, smooth(noise(.5, 1, .13, a=.01), 5), vol*1.6, rng.uniform(-.5, .5))
    for _ in range(7):
        f = rng.uniform(400, 1100); add(fx, t + rng.uniform(.05, .45), tone(f, .05, 'sin', f1=f*2), vol*.5, rng.uniform(-.7, .7))
def bubble(t, vol=.08):
    f = rng.uniform(150, 420); add(fx, t, tone(f, .12, 'sin', f1=f*2.6, r=.04), vol, rng.uniform(-.8, .8))

# desert wind, gusting
wind = smooth(noise(10, 1, a=1, r=1), 40); tt = np.arange(len(wind))/SR
add(fx, 0, wind*(.6 + .4*np.sin(tt*1.7)*np.sin(tt*.6+1)), .55)
step_phase = [t for t in np.arange(0, 7.8, .01) if int(2*(1.7*t-.08*t*t)) != int(2*(1.7*(t+.01)-.08*(t+.01)**2))]
for t in step_phase: add(fx, t, noise(.09, 6, .025), .09)                       # footsteps
for t in np.arange(2.2, 8, .55): add(fx, t, tone(1800, .07, 'sin', f1=900), .035, .4)  # sweat drips
for t, f in ((2.5,660),(4.0,784),(4.8,880),(5.8,1047),(6.6,1175),(8.0,1568)):
    beep(t, f, .1, .1); beep(t+.13, f, .1, .1)
alarm(6.9, 5)
for t in (3.5, 4.8, 5.9, 6.8, 7.5, 8.1, 8.6, 9.1): heartbeat(t, .25 + .04*t)
# scene changes
for c in art.CUTS:
    whoosh(c, .7 if c in (10,22,35,50) else .35, .16 if c in (10,22,35,50,65) else .08)
for c in (10, 22, 35, 50): boom(c, .4)
# brain
for t in np.arange(10.5, 22, .9): heartbeat(t, .3)
for i in range(110):
    t = 10 + 12*np.sqrt(rng.random()); f = rng.uniform(900, 3200)
    add(fx, t, tone(f, .025, duty=.2, f1=f*rng.uniform(.5, 1.8)), .035, rng.uniform(-.9, .9))   # synapse zaps
for t in (16, 17.3, 18.1, 19, 19.6, 20.2, 20.9, 21.4): static(t)
for t in (13, 15.5, 18): beep(t, 440, .25, .08); beep(t+.02, 466, .25, .08)
alarm(19, 4, .05)
# heart: beats locked to the animation and ECG
prev = 0
for i in range(1300):
    b = int(art._HB[i] - .33)
    if b > prev: heartbeat(22 + i/100, .65); beep(22 + i/100 + .02, 1175, .05, .05, .5); prev = b
rush = smooth(noise(13, 1, a=.5, r=.5), 25); tt = np.arange(len(rush))/SR
add(fx, 22, rush*(.5 + .5*np.sin(2*np.pi*np.cumsum(1.5 + 1.4*tt/11)/SR))**2, .4)   # blood flow
alarm(30.5, 6, .06)
# organs
add(fx, 35, smooth(noise(15, 20, a=1, r=1), 200), .5)                               # rumble
for t in np.sort(rng.uniform(35, 50, 90)): bubble(t)
for t in np.sort(rng.uniform(40.5, 50, 45)): add(fx, t, noise(.03, int(rng.integers(1, 6)), .008), .14, rng.uniform(-.8, .8))
for t in np.arange(35.4, 49.5, 1.15): heartbeat(t + rng.uniform(-.08, .08), .35)
for t in (41, 43, 46.4): static(t, .4, .07)
for t in np.arange(47.4, 49.6, .37): add(fx, t, tone(95, .2, 'sq', f1=60, r=.1), .08)   # muscle spasms
# hospital
alarm(50.3, 5, .08)
for i in range(5): beep(50 + i*.4, 523 + i*130, .12, .09)
t = 54.0
while t < 65:
    beep(t, 988, .11, .11, .3); heartbeat(t, .22)
    t += 1 / (2.6 - 1.1*art.ramp(t - 54, 2, 11))
water = smooth(noise(11, 1, a=.5, r=.5), 8); tt = np.arange(len(water))/SR
add(fx, 54, water*(.7 + .3*np.sin(tt*11)*np.sin(tt*3.1)), .11)
for t in (54.2, 55.6, 57.3, 59, 60.4, 62.1, 63.5): splash(t)
for t in (58.8, 61.8): beep(t, 784, .08, .08); beep(t+.1, 1047, .12, .08)
# final: organ chimes, heartbeat, impact, silence
for i, m in enumerate([81, 84, 88, 91, 93, 96]):
    add(fx, 65.3 + i*.6, tone(note(m), .6, 'tri', r=.5), .13, (i % 3 - 1)*.5)
for t in (65.2, 66.4, 67.6, 68.6, 69.5, 70.3, 71.0): heartbeat(t, .7)
add(fx, 69.3, smooth(noise(2.4, 24, a=1.8, r=.1), 120), .9)
boom(72.0, .9); boom(73.0, .6)

music[int(71.6*SR):] *= np.clip(1 - (np.arange(N - int(71.6*SR))/SR)/1.2, 0, 1)[:, None]
mix = music*1.15 + fx
mix[int(73.9*SR):] *= np.linspace(1, 0, N - int(73.9*SR))[:, None]**2        # sudden silence at the end
mix = np.tanh(mix*1.1); mix *= .92/np.abs(mix).max()
with wave.open(sys.argv[1], 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix*32767).astype('<i2').tobytes())
