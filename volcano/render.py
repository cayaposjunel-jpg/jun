#!/usr/bin/env python3
"""Builds "What happens when a volcano erupts?" (60 s, 9:16, pixel art).

  python render.py all                  # -> out/volcano_4k.mp4 (2160x3840)
  python render.py all --height 1920    # -> out/volcano_1080p.mp4
  python render.py audio                # only out/audio.wav
  python render.py still 1 22 58.8      # preview frames -> out/still_*.png

Needs ffmpeg and the packages in requirements.txt.
"""
import argparse
import functools
import json
import multiprocessing as mp
import os
import pathlib
import subprocess
import sys
import time

from PIL import Image

import film
from pixel import H, W

OUT = pathlib.Path(__file__).resolve().parent / "out"


def build_audio():
    import audio

    OUT.mkdir(exist_ok=True)
    lengths = audio.mix(OUT / "audio.wav")
    (OUT / "narration.json").write_text(json.dumps(lengths))
    return lengths


def load_lengths():
    p = OUT / "narration.json"
    if p.exists():
        film.CAPTION_LENGTHS[:] = json.loads(p.read_text())


def _raw(i, captions):
    return film.frame(i / film.FPS, captions).tobytes()


def build_video(height, captions, crf):
    load_lengths()
    width = height * 9 // 16
    name = "volcano_4k.mp4" if height >= 3840 else f"volcano_{width}p.mp4"
    total = int(film.DURATION * film.FPS)
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(film.FPS), "-i", "-",
           "-i", str(OUT / "audio.wav"),
           "-vf", f"scale={width}:{height}:flags=neighbor,format=yuv420p",
           "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-tune", "animation",
           "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest",
           str(OUT / name)]
    start = time.time()
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with mp.Pool(os.cpu_count() or 2) as pool:
        frames = pool.imap(functools.partial(_raw, captions=captions), range(total), chunksize=4)
        for i, data in enumerate(frames):
            ff.stdin.write(data)
            if i % 150 == 0:
                print(f"frame {i}/{total}  {time.time() - start:.0f}s", flush=True)
    ff.stdin.close()
    if ff.wait():
        sys.exit("ffmpeg failed")
    print("wrote", OUT / name)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["all", "audio", "video", "still"])
    ap.add_argument("times", nargs="*", type=float)
    ap.add_argument("--height", type=int, default=3840, choices=[1280, 1920, 3840])
    ap.add_argument("--crf", type=int, default=22)
    ap.add_argument("--no-captions", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.command in ("all", "audio"):
        build_audio()
    if args.command in ("all", "video"):
        build_video(args.height, not args.no_captions, args.crf)
    if args.command == "still":
        load_lengths()
        for t in args.times:
            path = OUT / f"still_{t:05.2f}.png"
            Image.fromarray(film.frame(t, not args.no_captions)).resize((1080, 1920), Image.NEAREST).save(path)
            print(path)


if __name__ == "__main__":
    main()
