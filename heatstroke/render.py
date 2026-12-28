#!/usr/bin/env python3
"""Build "What happens if your body reaches 42°C?" (75 s, 9:16).

  python render.py all                 # sound + frames + mux -> out/heatstroke.mp4
  python render.py audio               # only the sound track -> out/audio.wav
  python render.py remux               # new sound under already rendered scenes
  python render.py still 0.5 12.7 58   # preview frames -> out/still_*.png

Each scene is encoded to its own file, then joined without re-encoding.
Needs python3, numpy, scipy, pillow and ffmpeg.
"""
import argparse
import importlib
import multiprocessing
import os
import pathlib
import subprocess
import time

from PIL import Image

import timeline
from engine.core import H, SCALE, W

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "out"
VIDEO = OUT / "heatstroke.mp4"
# the rate cap keeps the file small enough to send from a phone despite the film grain
ENCODE = ["-c:v", "libx264", "-preset", "medium", "-crf", "24", "-maxrate", "6M", "-bufsize", "12M",
          "-pix_fmt", "yuv420p"]


def scene_at(t):
    for name, start, end in timeline.SCENES:
        if start <= t < end:
            return name
    return timeline.SCENES[-1][0]


def frame(name, t):
    return importlib.import_module(f"scenes.{name}").render(t).convert("RGB")


def render_scene(job):
    name, start, end = job
    final, part = OUT / f"{name}.mp4", OUT / f"{name}.part.mp4"
    first, last = round(start * timeline.FPS), round(end * timeline.FPS)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(timeline.FPS), "-i", "-", "-vf", f"scale={W * SCALE}:{H * SCALE}:flags=neighbor",
           *ENCODE, str(part)]
    began = time.time()
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:
        for i in range(first, last):
            ff.stdin.write(frame(name, i / timeline.FPS).tobytes())
    if ff.returncode:
        raise RuntimeError(f"ffmpeg failed on {name} ({ff.returncode})")
    part.replace(final)
    print(f"{name}: {last - first} frames in {time.time() - began:.0f}s", flush=True)
    return final


def cmd_audio():
    import audio
    OUT.mkdir(exist_ok=True)
    audio.build(OUT / "audio.wav")
    return OUT / "audio.wav"


def mux(wav):
    """Join the encoded scenes without re-encoding and lay the sound under them."""
    listing = OUT / "scenes.txt"
    listing.write_text("".join(f"file '{name}.mp4'\n" for name, _, _ in timeline.SCENES))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-t", str(timeline.DURATION), "-movflags", "+faststart", str(VIDEO)], check=True)
    print(f"done: {VIDEO} ({VIDEO.stat().st_size / 1e6:.1f} MB)")


def cmd_all(jobs):
    OUT.mkdir(exist_ok=True)
    wav = cmd_audio()
    with multiprocessing.Pool(jobs) as pool:
        pool.map(render_scene, timeline.SCENES, chunksize=1)
    mux(wav)


def cmd_still(times):
    OUT.mkdir(exist_ok=True)
    for t in times:
        began = time.time()
        img = frame(scene_at(t), t).resize((W * SCALE, H * SCALE), Image.NEAREST)
        path = OUT / f"still_{t:05.2f}.png"
        img.save(path)
        print(path, f"{time.time() - began:.2f}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["all", "audio", "remux", "still"])
    ap.add_argument("times", nargs="*", type=float, help="seconds, for 'still'")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2, help="scenes rendered at once")
    args = ap.parse_args()
    if args.command == "audio":
        print(cmd_audio())
    elif args.command == "remux":
        mux(cmd_audio())
    elif args.command == "still":
        cmd_still(args.times or [0.0])
    else:
        cmd_all(max(1, args.jobs))


if __name__ == "__main__":
    main()
