# jun

## Tommy & the baby dragon (15s, 9:16)

A stylized 3D cartoon, drawn in code (WebGL toon shading) and rendered by GitHub Actions.
It is not AI-generated video.

- `scene/index.html` the whole 3D scene, a function of time
- `sfx.py` sound effects, synthesised with numpy, plus the voice line
- `vidtool.py` renders the frames with headless Chromium and muxes with ffmpeg
- `.github/workflows/render-video.yml` runs it all

Run it: Actions tab, "Render Tommy & the baby dragon", Run workflow. The video
shows up as a run artifact and as a Release.

Voice: put `assets/tommy_line.mp3` in the repo for a real voice line.
Without it the workflow uses a robotic espeak-ng voice.

Locally: `python vidtool.py still 0.5 6.9 12.5` for quick preview frames,
`python vidtool.py all` for the full render.

## Tools I want to try

AudioLDM2, FoleyCrafter, AudioCraft, Stable Audio Open

Blender animation, Mixamo animations, Three.js 3D character animation, LivePortrait

Piper TTS, Coqui XTTS, OpenVoice, GPT-SoVITS

## What happens when you get hit by a car? (60s, 9:16)

A pixel-art health explainer, drawn in code. See [car-impact/README.md](car-impact/README.md).
