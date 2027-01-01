"""Start and end time of every line, scene and cue, measured from the recorded voices."""
import pathlib
import numpy as np, soundfile as sf
from script import S

HERE = pathlib.Path(__file__).parent
FPS = 24
GAP = 0.3
L, CUE, SC, LEVEL = {}, {}, {}, {}
t, i = 0.0, 0
for sc, ev in S:
    start = t
    for e in ev:
        if e[0] == "-":
            t += e[1]
        elif e[0] == "@":
            CUE.setdefault(e[1], []).append(t)
        else:
            a, sr = sf.read(HERE / "tts" / f"{i:02d}.wav", dtype="float32")
            if a.ndim > 1:
                a = a.mean(1)
            L[i] = dict(s=t, e=t + len(a) / sr, who=e[0], text=e[1], sc=sc)
            hop = sr // FPS
            LEVEL[i] = [float(np.sqrt(np.mean(a[k:k + hop] ** 2))) for k in range(0, len(a), hop)]
            t += len(a) / sr + GAP
            i += 1
    SC[sc] = (start, t)
TOTAL = t
