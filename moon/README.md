# What if biglang nawala ang Buwan?

A 75-second vertical (1080x1920) voxel pixel-art documentary with a Tagalog narrator, karaoke subtitles,
original music and effects. Everything is made by the code here.

## Build

```bash
pip install -r moon/requirements.txt   # also needs ffmpeg
python moon/render.py all              # -> moon/out/buwan_1080p.mp4 and cover.jpg
python moon/render.py still 0.7 30 70  # preview single frames
```

GitHub can also build it: run the **Render moon video** workflow and download the `moon_video` artifact.

## Narrator voice

`fil-PH-AngeloNeural` through the free `edge-tts` package. The text is in `script.json`; pushing a change
to it makes GitHub Actions record the lines again into `voice/`. No key or payment is needed, but `edge-tts`
is an unofficial client of Microsoft's read-aloud service, so it can stop working at any time. Check
Microsoft's terms before monetizing the video.

## Picture and sound

- `engine.py` voxel ray marcher (shadows, ambient occlusion, bloom), rendered at 360x640 and scaled up.
  The "40-bit HDR" look is a colour style; the file itself is normal 8-bit H.264.
- `models.py` voxel models, `scenes.py` the seven scenes, `overlay.py` text.
- `audio.py` music and effects synthesized with numpy, mixed under the narrator.

## Accuracy notes

- The Sun also raises tides, so without the Moon tides become weaker but do not stop.
- The axis wobble is an illustration, happens over very long times and is still debated.
- The solar system view is not to scale.

## Credits

Font: Jersey 10 (SIL OFL, `fonts/OFL.txt`). Coastlines: `global-land-mask`.
