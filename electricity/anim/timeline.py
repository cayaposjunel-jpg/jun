"""Shared timing so pictures, narration and sound effects stay locked together."""
import numpy as np, soundfile as sf
FPS = 30
STARTS = [0.0, 9.5, 18.5, 28.5, 40.0, 52.5, 65.0, 78.0]
END = 90.0
DUR = [b-a for a,b in zip(STARTS, STARTS[1:]+[END])]
NARR_AT = [0.7, 9.9, 19.0, 29.2, 40.6, 53.2, 65.5, 79.0]
CLICK = STARTS[6] + 9.0          # family switches on the light
HOUSE_AT = 7.6                   # scene 7: city -> living room
NAMES = ["INTRODUCTION","WATER RESERVOIR","PENSTOCK","TURBINE","GENERATOR","TRANSFORMER & POWER LINES","LIGHTING UP THE CITY","FINAL MESSAGE"]
CAPTIONS = [
 ["Have you ever wondered how the electricity","that powers our homes is created?","Let's discover how moving water","can generate electricity!"],
 ["It all starts with water stored behind a dam.","The stored water has potential energy,","because it is high above the turbine."],
 ["When the gates open, water rushes through","large pipes called penstocks.","As it moves downward, its potential energy","becomes kinetic energy."],
 ["The fast-moving water spins the turbine blades.","This transforms the energy of moving water","into mechanical energy!"],
 ["The turbine turns a generator.","Inside, rotating magnetic fields interact","with coils of wire, producing electrical energy","through electromagnetic induction."],
 ["A transformer increases the voltage,","so electricity can travel efficiently","over long distances through power lines."],
 ["Finally, electricity reaches our homes,","schools, hospitals, and factories,","giving us the power we use every day!"],
 ["And that's how moving water becomes electricity!","A powerful example of how we can use nature","to generate renewable energy."],
]

def caption_times(tts_dir):
    """Split each recorded line at the quietest point near the proportional position."""
    out = []
    for i, chunks in enumerate(CAPTIONS):
        a, sr = sf.read(f"{tts_dir}/n{i+1}.wav")
        hop = sr//100
        env = np.array([np.sqrt(np.mean(a[k:k+hop*8]**2)) for k in range(0, len(a)-hop*8, hop)])
        total = sum(len(c) for c in chunks); dur = len(a)/sr
        cuts = [0.0]; acc = 0
        for c in chunks[:-1]:
            acc += len(c); guess = dur*acc/total
            lo, hi = max(0,int((guess-0.7)*100)), min(len(env)-1,int((guess+0.7)*100))
            idx = np.arange(lo,hi)
            score = env[idx] + np.abs(idx/100-guess)*0.012
            cuts.append((idx[np.argmin(score)]+4)/100)
        cuts.append(dur+0.25)
        for c, t0, t1 in zip(chunks, cuts[:-1], cuts[1:]):
            out.append((NARR_AT[i]+t0, NARR_AT[i]+t1, c))
    return out
