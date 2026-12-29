# How Electricity Is Generated

[![How Electricity Is Generated, click to watch](cover.jpg)](https://cayaposjunel-jpg.github.io/jun/electricity/)

90 s, 16:9 Minecraft-style 3D voxel animation about hydroelectric power, drawn entirely in code
(not AI-generated video), with a narrator, original music and synthesised sound effects.

**Watch:** [`electricity_1080p.mp4`](electricity_1080p.mp4), or the play page (cover first, click to play).

**4K:** open [this Actions run](https://github.com/cayaposjunel-jpg/jun/actions/runs/52467357032) and download the artifact
`electricity_video` (about 370 MB, kept until 29 March 2027).

## Turn on the play page (once)

Repository **Settings > Pages > Build and deployment > Deploy from a branch**, pick
`electricity-video` and `/ (root)`, then **Save**. After a minute or two it is at
<https://cayaposjunel-jpg.github.io/jun/electricity/>

## Scenes

| Time | Scene |
|------|-------|
| 0:00 | Introduction: flight to the dam |
| 0:09 | Water reservoir and potential energy |
| 0:18 | Penstock: potential energy becomes kinetic energy |
| 0:28 | Turbine |
| 0:40 | Generator: rotor, stator, electromagnetic induction |
| 0:52 | Transformer and high-voltage lines |
| 1:05 | City lights up, a family switches on a bulb |
| 1:18 | Sunset and final message |

## Let GitHub render it (4K)

Pushing a change under `electricity/anim/` or `electricity/tts/` starts **Actions > Render electricity
video**. It renders 3840x2160 in twelve parallel parts and attaches the result to the run as the
artifact `electricity_video`. If the workflow is merged into `main`, you can also start it by hand
(Run workflow) and it publishes a Release.

Locally (Linux, Python 3.12+, ffmpeg and Mesa/EGL):

    pip install -r electricity/requirements.txt
    python electricity/build.py all              # 1080p
    SCALE=2 python electricity/build.py all      # 4K
    python electricity/anim/render.py stills 5 45 70    # preview frames

## Files

- `anim/world.py` the voxel dam, turbine hall, penstock, city and living room
- `anim/scenes.py` camera moves and animation for the eight scenes
- `anim/engine.py` the renderer (moderngl: shadows, water, glow)
- `anim/render.py` labels, captions and transitions
- `anim/audio.py` music, sound effects and mix
- `anim/timeline.py` scene timing and caption text
- `tts/` the eight narrator recordings, and `say.py` to re-record them

## Credits

Narrator: [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0), voice `af_heart`, run with
[kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx). Caption font: Pixelify Sans (SIL OFL, see `fonts/OFL.txt`).
