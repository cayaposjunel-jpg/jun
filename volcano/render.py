#!/usr/bin/env python3
"""Builds "What happens when a volcano erupts?" (60 s, 9:16, pixel art).

  python render.py all                  # -> out/volcano_4k.mp4 (2160x3840)
  python render.py all --height 1920    # -> out/volcano_1080p.mp4
  python render.py audio                # only out/audio.wav
  python render.py video                # reuse out/audio.wav from an earlier run
  python render.py cover                # only out/cover.jpg, the thumbnail
  python render.py still 1 22 58.8      # preview frames -> out/still_*.png

Needs ffmpeg and the packages in requirements.txt.
"""
import argparse
import functools
import hashlib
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


def narration_fingerprint():
    return hashlib.sha256(json.dumps(film.NARRATION).encode()).hexdigest()


def build_audio():
    import audio

    OUT.mkdir(exist_ok=True)
    (OUT / "narration.json").unlink(missing_ok=True)  # never pair old timings with new audio
    lengths = audio.mix(OUT / "audio.wav")
    meta = {"fingerprint": narration_fingerprint(), "lengths": lengths}
    (OUT / "narration.json").write_text(json.dumps(meta))


def load_lengths():
    """Measured line lengths, or None if they don't match the current narration."""
    try:
        meta = json.loads((OUT / "narration.json").read_text())
        if meta["fingerprint"] != narration_fingerprint():
            return None
        return meta["lengths"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def use_lengths(lengths):
    """Set caption timing; also run in every worker (spawn re-imports `film`)."""
    film.CAPTION_LENGTHS[:] = lengths


def _raw(i, captions):
    return film.frame(i / film.FPS, captions).tobytes()


def build_cover():
    """out/cover.jpg, identical to the film's first frame, at 4K."""
    OUT.mkdir(exist_ok=True)
    path = OUT / "cover.jpg"
    art = Image.fromarray(film.frame(0.0, captions=False))
    art.resize((W * 6, H * 6), Image.NEAREST).save(path, quality=92, subsampling=0)
    return path


def attach_cover(video, cover, out):
    """Copy `video` to `out` with `cover` as its embedded thumbnail."""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-i", str(cover),
                    "-map", "0", "-map", "1", "-c", "copy", "-disposition:v:1", "attached_pic",
                    "-movflags", "+faststart", str(out)], check=True)


def build_video(height, captions, crf):
    lengths = load_lengths()
    if lengths is None or not (OUT / "audio.wav").exists():
        sys.exit("No sound track for the current narration. Run: python volcano/render.py audio")
    width = height * 9 // 16
    name = "volcano_4k.mp4" if height >= 3840 else f"volcano_{width}p.mp4"
    part = OUT / f"part_{name}"
    total = int(film.DURATION * film.FPS)
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(film.FPS), "-i", "-",
           "-i", str(OUT / "audio.wav"),
           "-vf", f"scale={width}:{height}:flags=neighbor,format=yuv420p",
           "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-tune", "animation",
           "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest",
           str(part)]
    start = time.time()
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    complete = False
    try:
        with mp.Pool(os.cpu_count() or 2, initializer=use_lengths, initargs=(lengths,)) as pool:
            frames = pool.imap(functools.partial(_raw, captions=captions), range(total), chunksize=4)
            for i, data in enumerate(frames):
                ff.stdin.write(data)
                if i % 150 == 0:
                    print(f"frame {i}/{total}  {time.time() - start:.0f}s", flush=True)
        ff.stdin.close()
        complete = ff.wait() == 0
    finally:
        if not complete:
            ff.kill()
            ff.wait()
            part.unlink(missing_ok=True)
    if not complete:
        sys.exit("ffmpeg failed")
    with_cover = OUT / f"cover_{name}"
    try:
        attach_cover(part, build_cover(), with_cover)
        with_cover.replace(OUT / name)
    finally:
        with_cover.unlink(missing_ok=True)
    part.unlink()  # kept if the cover step failed, so the encode is not lost
    print("wrote", OUT / name)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["all", "audio", "video", "cover", "still"])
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
    if args.command == "cover":
        print(build_cover())
    if args.command == "still":
        use_lengths(load_lengths() or film.CAPTION_LENGTHS[:])
        for t in args.times:
            path = OUT / f"still_{t:05.2f}.png"
            Image.fromarray(film.frame(t, not args.no_captions)).resize((1080, 1920), Image.NEAREST).save(path)
            print(path)


if __name__ == "__main__":
    main()
