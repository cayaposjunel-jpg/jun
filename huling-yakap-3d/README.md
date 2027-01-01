# Ang Huling Yakap ni Nanay (3D)

A short Filipino film in an original block-character 3D style, 1080x1920, 24 fps, about 3 minutes.
Everything is made by the code in this folder: pictures, voices, music and sound effects.

## Render it on GitHub

A push that changes this folder starts the workflow
**Render Ang Huling Yakap ni Nanay (3D)** (`.github/workflows/render-huling-yakap.yml`).
When it finishes, the videos are under **Releases**:

- `..._HD.mp4` - full quality
- `..._phone.mp4` - smaller copy, under 30 MB

## Change it

| What | File |
| --- | --- |
| Lines, subtitles, pauses, voices | `script.py` |
| Camera, acting, lighting | `shots.py` |
| Places and props | `sets.py` |
| Characters and faces | `rig.py` |
| Music and sound effects | `audio.py` |

To use your own recorded voice for a line, add it as `my_voices/NN.wav`
(NN is the line number, starting at `00`) and push. Timing and lip-sync follow the recording.

The built-in voices are synthetic (Kokoro, run offline).

## Render on a computer

    pip install -r requirements.txt     # also needs ffmpeg
    # put kokoro-v1.0.onnx as ~/models/kokoro.onnx and voices-v1.0.bin as ~/models/voices.bin
    python make_voices.py
    python audio.py
    python render.py scene s1 s2 s3 s4 s5 s6 end
    python render.py mux
