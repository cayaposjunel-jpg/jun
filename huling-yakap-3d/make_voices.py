"""Records every line of script.py into tts/NN.wav (offline Kokoro voices).
Drop your own recording in my_voices/NN.wav to replace a line."""
import pathlib, shutil, soundfile as sf
from script import S, VOICE

here = pathlib.Path(__file__).parent
(here / "tts").mkdir(exist_ok=True)
i = 0
say = None
for scene, events in S:
    for e in events:
        if e[0] not in VOICE:
            continue
        own = here / "my_voices" / f"{i:02d}.wav"
        out = here / "tts" / f"{i:02d}.wav"
        if own.exists():
            shutil.copy(own, out)
        else:
            if say is None:
                from voice import say
            v, speed, shift = VOICE[e[0]]
            if e[0] == "P" and scene == "s5":
                speed = 0.76
            audio, sr = say(e[2], v, speed, shift)
            sf.write(out, audio, sr)
        print(i, e[0], e[1], flush=True)
        i += 1
