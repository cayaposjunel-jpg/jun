"""Re-record the narrator (optional). Needs kokoro-onnx and its two model files:
https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0
usage: python say.py /folder/with/model/files   [voice, e.g. am_michael]
"""
import os, sys, soundfile as sf
from kokoro_onnx import Kokoro
here = os.path.dirname(os.path.abspath(__file__))
models = sys.argv[1]; voice = sys.argv[2] if len(sys.argv) > 2 else "af_heart"
k = Kokoro(os.path.join(models, "kokoro-v1.0.onnx"), os.path.join(models, "voices-v1.0.bin"))
LINES = [
 "Have you ever wondered how the electricity that powers our homes is created? Let's discover how moving water can generate electricity!",
 "It all starts with water stored behind a dam. The stored water has potential energy, because it is high above the turbine.",
 "When the gates open, water rushes through large pipes called penstocks. As it moves downward, its potential energy becomes kinetic energy.",
 "The fast-moving water spins the turbine blades. This transforms the energy of moving water into mechanical energy!",
 "The turbine turns a generator. Inside, rotating magnetic fields interact with coils of wire, producing electrical energy through electromagnetic induction.",
 "A transformer increases the voltage, so electricity can travel efficiently over long distances through power lines.",
 "Finally, electricity reaches our homes, schools, hospitals, and factories, giving us the power we use every day!",
 "And that's how moving water becomes electricity! A powerful example of how we can use nature to generate renewable energy.",
]
for i, text in enumerate(LINES, 1):
    audio, sr = k.create(text, voice=voice, speed=1.0, lang="en-us")
    sf.write(os.path.join(here, f"n{i}.wav"), audio, sr)
    print(i, round(len(audio)/sr, 2), "s")
