#!/usr/bin/env python3
"""Builds "What if biglang nawala ang Buwan?" (75 s, 9:16, voxel pixel art).

  python render.py all            # audio + video + cover -> out/buwan_1080p.mp4
  python render.py still 1 9 40   # preview frames -> out/still_*.png
  python render.py audio          # only out/audio.wav
  python render.py video          # reuse out/audio.wav
  python render.py cover          # only out/cover.jpg

Needs ffmpeg, the packages in requirements.txt and the voice files in voice/
(made by tts.py, see .github/workflows/moon-voice.yml).
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pathlib
import subprocess
import sys
import time

FPS = 30
OUT = pathlib.Path(__file__).resolve().parent / "out"


def _init():
    # one numba thread per worker: the pool already uses every core
    import numba
    numba.set_num_threads(1)


def _raw(i):
    import scenes
    return scenes.frame(i / FPS).tobytes()


def build_cover():
    """out/cover.jpg, the thumbnail: the hook with the Moon about to vanish."""
    from PIL import Image

    import scenes
    OUT.mkdir(exist_ok=True)
    art = Image.fromarray(scenes.frame(0.72, captions=False))
    path = OUT / "cover.jpg"
    art.resize((1080, 1920), Image.NEAREST).save(path, quality=93, subsampling=0)
    return path


def build_video(crf):
    import scenes

    if not (OUT / "audio.wav").exists():
        sys.exit("No sound track yet. Run: python moon/render.py audio")
    total = int(scenes.DURATION * FPS)
    part = OUT / "video_part.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "360x640", "-r", str(FPS), "-i", "-",
           "-i", str(OUT / "audio.wav"),
           "-vf", "scale=1080:1920:flags=neighbor,format=yuv420p",
           "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-tune", "animation",
           "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-t", str(scenes.DURATION),
           str(part)]
    start = time.time()
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    done = False
    try:
        with mp.get_context("spawn").Pool(os.cpu_count() or 2, initializer=_init) as pool:
            for i, data in enumerate(pool.imap(_raw, range(total), chunksize=2)):
                ff.stdin.write(data)
                if i % 150 == 0:
                    print(f"frame {i}/{total}  {time.time() - start:.0f}s", flush=True)
        ff.stdin.close()
        done = ff.wait() == 0
    finally:
        if not done:
            ff.kill()
            ff.wait()
            part.unlink(missing_ok=True)
    if not done:
        sys.exit("ffmpeg failed")
    part.replace(OUT / "buwan_1080p.mp4")
    print("wrote", OUT / "buwan_1080p.mp4")


def check_voice():
    """Stop if the recorded voice no longer says what script.json says."""
    here = pathlib.Path(__file__).resolve().parent
    script = json.loads((here / "script.json").read_text(encoding="utf-8"))
    words = json.loads((here / "voice" / "words.json").read_text(encoding="utf-8"))
    for line in script["lines"]:
        wanted = hashlib.sha256(line["text"].encode()).hexdigest()
        if words.get(str(line["id"]), {}).get("text_sha256") != wanted:
            sys.exit(f"voice for line {line['id']} is out of date. Run: python moon/tts.py")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["all", "audio", "video", "cover", "still"])
    ap.add_argument("times", nargs="*", type=float)
    ap.add_argument("--crf", type=int, default=21)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    check_voice()
    if args.command in ("all", "audio"):
        import audio
        audio.mix(OUT / "audio.wav")
    if args.command in ("all", "video"):
        build_video(args.crf)
    if args.command in ("all", "cover"):
        print(build_cover())
    if args.command == "still":
        from PIL import Image

        import scenes
        for t in args.times:
            path = OUT / f"still_{t:05.2f}.png"
            start = time.time()
            img = scenes.frame(t)
            Image.fromarray(img).resize((720, 1280), Image.NEAREST).save(path)
            print(path, f"{time.time() - start:.2f}s")


if __name__ == "__main__":
    main()
