# Minahal kita, pero iniwan mo ako

A 3D Roblox-style Filipino love story drawn in code (WebGL), with Tagalog voices,
piano, rain and sound effects, rendered to a 9:16 MP4 by GitHub Actions.
It is not AI-generated video.

- `index.html` the whole film. Open it in a browser to play it live (the voices then come
  from the device). With `?render` it becomes a fixed-step simulation used by `film.py`.
- `film.py` makes the voices, mixes the sound, captures the frames and joins them with ffmpeg.
- `../.github/workflows/render-minahal.yml` runs it all.

Run it: Actions tab, "Render Minahal Kita", Run workflow, then pick `audio` (voices and
sound only, about 3 minutes, to hear how it sounds) or `full` (the video). A push to the
`minahal-kita` branch makes the audio preview; put `[full]` in the commit message to make
the video. The result shows up as a run artifact and as a Release.

Voices: edge-tts, `fil-PH-AngeloNeural` for Mark, Josh and Carlo (different pitch and
speed each) and `fil-PH-BlessicaNeural` for Anna. Each line is spoken clause by clause with
the pitch, speed and volume of its emotion (`EMOTION` in `film.py`, `EMO_MAP` in
`index.html`), and the pauses at commas and full stops are put in by the script. If
edge-tts is unreachable the run falls back to espeak-ng (robotic).

Locally: `python film.py still 3 40 80` for preview frames, `python film.py all` for the
full render, `python film.py voices --engine synth` to test the pipeline without internet.
