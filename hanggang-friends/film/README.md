# Hanggang Friends Lang Ba Ako? (60 s, 9:16, 1080x1920)

Final video and cover are in `../output/`. The 3D scenes are drawn in code (our own blocky characters).

## Rebuild
Needs Python with numpy, scipy, soundfile, Pillow, moderngl (EGL), ffmpeg and the Poppins fonts.
Run from this folder:

    python prepare_gh.py          # turns ../voices/*.mp3 into timed voice clips
    python thumb.py               # cover.png / cover.jpg
    python audio.py               # music, sound effects and voice mix -> mix.wav
    python main.py render 0 1440 video.mp4
    ffmpeg -i video.mp4 -i mix.wav -map 0:v -map 1:a -c:v copy -af loudnorm=I=-14:TP=-1.5 -c:a aac -b:a 192k -ar 48000 final.mp4

## Voices
- Narrator, boy and giggle: `../voices/`, made by the `hanggang-friends` GitHub Actions run with `edge-tts`.
  `edge-tts` is an unofficial client for Microsoft's read-aloud voices; check the usage terms before monetising.
- The girl's "Oo!" (`oo.wav`) and the background laughs: Kokoro-82M (Apache-2.0).
- Music and sound effects: synthesised by `audio.py`.
