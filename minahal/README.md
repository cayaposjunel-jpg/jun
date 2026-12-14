# Minahal kita, pero iniwan mo ako

A 3D Roblox-style Filipino love story drawn in code (WebGL), with Tagalog voices,
piano, rain and sound effects, rendered to a 9:16 MP4 by GitHub Actions.
It is not AI-generated video.

- `index.html` the whole film. Open it in a browser to play it live (the voices then come
  from the device). With `?render` it becomes a fixed-step simulation used by `film.py`.
- `film.py` makes the voices, mixes the sound, captures the frames and joins them with ffmpeg.
- `../.github/workflows/render-minahal.yml` runs it all.

Run it: Actions tab, "Render Minahal Kita", Run workflow (it also runs on every push to
the `minahal-kita` branch). The MP4 shows up as a run artifact and as a Release.

Voices: edge-tts, `fil-PH-AngeloNeural` for Mark, Josh and Carlo (different pitch and
speed each) and `fil-PH-BlessicaNeural` for Anna. If edge-tts is unreachable the run falls
back to espeak-ng (robotic).

Locally: `python film.py still 3 40 80` for preview frames, `python film.py all` for the
full render, `python film.py voices --engine synth` to test the pipeline without internet.
