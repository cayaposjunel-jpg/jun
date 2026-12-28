# What happens if your body reaches 42°C?

75 s, 1080x1920, 30 fps 8-bit pixel-art documentary. All art, music and sound
effects are generated in code. No voices.

    pip install numpy pillow    # ffmpeg must be installed
    python heatstroke/render.py # -> heatstroke/out/heatstroke_42c.mp4

- `art.py` scenes, captions and timing
- `audio.py` score and sound effects
- `render.py` frames + audio to MP4
- `cover.py` draws the cover image, `cover.png`
