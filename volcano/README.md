# What happens when a volcano erupts?

60 s, 9:16 pixel-art science short, drawn entirely in code (not AI-generated video),
with a narrator, original music and synthesised sound effects.

| Time | Scene |
|------|-------|
| 0-7 s | Something is waking up |
| 7-14 s | Deep inside the volcano |
| 14-21 s | Pressure builds |
| 21-30 s | The eruption |
| 30-39 s | The lava flow |
| 39-48 s | The ash cloud |
| 48-55 s | After the eruption |
| 55-60 s | A new landscape |

## Render it

On GitHub: Actions tab, "Render volcano video", Run workflow. The 4K and 1080p
videos are attached to the run as an artifact; runs on `main` also publish a Release.

Locally (Python 3.12+ and ffmpeg):

    pip install -r volcano/requirements.txt
    python volcano/render.py all                   # volcano/out/volcano_4k.mp4
    python volcano/render.py video --height 1920   # volcano/out/volcano_1080p.mp4
    python volcano/render.py still 1 22 58.8       # preview frames

`--no-captions` hides the on-screen narration text.

The thumbnail is `volcano/out/cover.jpg`. It is also embedded in each video, and
the video opens on it for the first half second.

## Narrator

[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0), run on the CPU
with [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx). It needs no account,
API key or credits. The model (about 350 MB) is downloaded from the kokoro-onnx
GitHub release on first use and checked against pinned SHA-256 hashes.

Change the voice with `NARRATOR_VOICE=am_michael` (or `bm_george`, `af_heart`).
The words are in `film.py` (`NARRATION`).

## Files

- `scenes.py` the eight scenes, each a function of time
- `island.py` the wide island view shared by several scenes
- `pixel.py` drawing helpers and the pixel font
- `film.py` timeline, transitions, narration text and captions
- `audio.py` narrator, music, effects and mix
- `render.py` command line: frames to ffmpeg
