#!/usr/bin/env python3
"""vidtool - small command-line toolkit for everyday video jobs.

Wraps ffmpeg. Needs only Python 3.8+ and ffmpeg/ffprobe on your PATH.

Commands:
  info      show duration, size, codecs, bitrate
  trim      cut a section out of a video
  compress  shrink file size (H.264, adjustable quality)
  vertical  make a 9:16 clip for Reels / TikTok / Shorts
  audio     extract the audio track (mp3 / m4a / wav)
  gif       make a looping GIF
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

__version__ = "0.1.0"


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def die(message, code=1):
    print(f"vidtool: error: {message}", file=sys.stderr)
    sys.exit(code)


def require_tools():
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            die(f"'{tool}' not found. Install ffmpeg first "
                "(e.g. 'sudo apt install ffmpeg' or 'brew install ffmpeg').")


def check_input(path):
    p = Path(path)
    if not p.is_file():
        die(f"input file not found: {path}")
    return p


def default_output(src, suffix, ext=None):
    """photo.mp4 + '_compressed' -> photo_compressed.mp4 (next to the source)."""
    ext = ext or src.suffix
    return src.with_name(f"{src.stem}{suffix}{ext}")


def resolve_output(args, src, suffix, ext=None):
    out = Path(args.output) if args.output else default_output(src, suffix, ext)
    if out.resolve() == src.resolve():
        die("output would overwrite the input file; choose a different -o")
    if out.exists() and not args.yes and not args.dry_run:
        die(f"{out} already exists. Use -y to overwrite.")
    return out


def run_ffmpeg(cmd, dry_run=False):
    full = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-stats", "-y"] + cmd
    if dry_run:
        print(" ".join(shlex_quote(c) for c in full))
        return
    try:
        subprocess.run(full, check=True)
    except subprocess.CalledProcessError as exc:
        die(f"ffmpeg failed (exit code {exc.returncode})", exc.returncode)
    except KeyboardInterrupt:
        die("cancelled", 130)


def shlex_quote(s):
    import shlex
    return shlex.quote(s)


def probe(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json",
         "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        die(f"could not read {path}: {result.stderr.strip() or 'not a valid media file'}")
    return json.loads(result.stdout)


def human_size(num_bytes):
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024


def human_time(seconds):
    seconds = float(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


def parse_time(value):
    """Accept 90, 90.5, 1:30, 01:02:03 -> seconds (float). Returns None for None."""
    if value is None:
        return None
    parts = str(value).strip().split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        die(f"bad time '{value}'. Use seconds (90) or mm:ss / hh:mm:ss (1:30).")
    if len(nums) > 3 or any(n < 0 for n in nums):
        die(f"bad time '{value}'.")
    total = 0.0
    for n in nums:
        total = total * 60 + n
    return total


def has_audio(info):
    return any(s.get("codec_type") == "audio" for s in info["streams"])


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------

def cmd_info(args):
    src = check_input(args.input)
    data = probe(src)
    fmt = data["format"]
    video = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    audio = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)

    print(f"File:      {src.name}")
    print(f"Size:      {human_size(fmt.get('size', src.stat().st_size))}")
    if "duration" in fmt:
        print(f"Duration:  {human_time(fmt['duration'])}")
    if "bit_rate" in fmt:
        print(f"Bitrate:   {int(fmt['bit_rate']) // 1000} kb/s")
    if video:
        fps = video.get("avg_frame_rate", "0/1")
        try:
            num, den = fps.split("/")
            fps_txt = f"{float(num) / float(den):.2f} fps" if float(den) else "?"
        except (ValueError, ZeroDivisionError):
            fps_txt = "?"
        print(f"Video:     {video.get('codec_name')} "
              f"{video.get('width')}x{video.get('height')} @ {fps_txt}")
    else:
        print("Video:     none")
    if audio:
        print(f"Audio:     {audio.get('codec_name')} "
              f"{audio.get('sample_rate', '?')} Hz, {audio.get('channels', '?')} ch")
    else:
        print("Audio:     none")


def cmd_trim(args):
    src = check_input(args.input)
    start = parse_time(args.start)
    end = parse_time(args.end)
    if start is None:
        start = 0.0
    if end is not None and end <= start:
        die("--end must be after --start")
    out = resolve_output(args, src, "_trim")

    # -ss before -i seeks fast; -t is a duration measured from the new start
    cmd = ["-ss", str(start)]
    if end is not None:
        cmd += ["-t", str(end - start)]
    cmd += ["-i", str(src)]
    if args.precise:
        # re-encode: frame-accurate cut
        cmd += ["-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
                "-c:a", "aac", "-movflags", "+faststart"]
    else:
        # stream copy: instant, but cuts snap to the nearest keyframe
        cmd += ["-c", "copy", "-avoid_negative_ts", "make_zero"]
    cmd += [str(out)]
    run_ffmpeg(cmd, args.dry_run)
    print(f"Saved {out}")


def cmd_compress(args):
    src = check_input(args.input)
    info = probe(src)
    out = resolve_output(args, src, "_compressed", ".mp4")

    presets = {"high": 20, "medium": 24, "low": 28, "tiny": 32}
    crf = args.crf if args.crf is not None else presets[args.quality]

    vf = []
    if args.max_height:
        # scale down only (never up); -2 keeps width even
        vf.append(f"scale=-2:'min({args.max_height},ih)'")

    cmd = ["-i", str(src), "-c:v", "libx264", "-crf", str(crf),
           "-preset", args.preset, "-pix_fmt", "yuv420p"]
    if vf:
        cmd += ["-vf", ",".join(vf)]
    if has_audio(info):
        cmd += ["-c:a", "aac", "-b:a", "128k"]
    cmd += ["-movflags", "+faststart", str(out)]
    run_ffmpeg(cmd, args.dry_run)

    if not args.dry_run:
        before, after = src.stat().st_size, out.stat().st_size
        change = (1 - after / before) * 100 if before else 0
        word = "smaller" if change >= 0 else "larger"
        print(f"Saved {out}  ({human_size(before)} -> {human_size(after)}, "
              f"{abs(change):.0f}% {word})")


def cmd_vertical(args):
    src = check_input(args.input)
    info = probe(src)
    out = resolve_output(args, src, "_vertical", ".mp4")

    w, h = 1080, 1920
    if args.mode == "crop":
        # fill the frame, cropping the sides
        vf = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}"
        cmd = ["-i", str(src), "-vf", vf]
    elif args.mode == "fit":
        # whole video visible, black bars top and bottom
        vf = (f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
              f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black")
        cmd = ["-i", str(src), "-vf", vf]
    else:  # blur
        # whole video visible over a blurred copy of itself (the popular look)
        fc = (f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,"
              f"crop={w}:{h},boxblur=30:5[bg];"
              f"[0:v]scale={w}:{h}:force_original_aspect_ratio=decrease[fg];"
              f"[bg][fg]overlay=(W-w)/2:(H-h)/2[v]")
        cmd = ["-i", str(src), "-filter_complex", fc, "-map", "[v]"]
        if has_audio(info):
            cmd += ["-map", "0:a:0"]

    cmd += ["-c:v", "libx264", "-crf", "22", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-r", "30"]
    if has_audio(info):
        cmd += ["-c:a", "aac", "-b:a", "128k"]
    cmd += ["-movflags", "+faststart", str(out)]
    run_ffmpeg(cmd, args.dry_run)
    print(f"Saved {out}")


def cmd_audio(args):
    src = check_input(args.input)
    info = probe(src)
    if not has_audio(info):
        die(f"{src.name} has no audio track")
    out = resolve_output(args, src, "", f".{args.format}")

    codecs = {
        "mp3": ["-c:a", "libmp3lame", "-q:a", "2"],
        "m4a": ["-c:a", "aac", "-b:a", "192k"],
        "wav": ["-c:a", "pcm_s16le"],
    }
    cmd = ["-i", str(src), "-vn"] + codecs[args.format] + [str(out)]
    run_ffmpeg(cmd, args.dry_run)
    print(f"Saved {out}")


def cmd_gif(args):
    src = check_input(args.input)
    start = parse_time(args.start) or 0.0
    out = resolve_output(args, src, "", ".gif")

    # two-step palette gives far better colors than ffmpeg's default
    vf = (f"fps={args.fps},scale={args.width}:-1:flags=lanczos,"
          "split[a][b];[a]palettegen=stats_mode=diff[p];"
          "[b][p]paletteuse=dither=bayer:bayer_scale=5")
    cmd = ["-ss", str(start)]
    if args.duration:
        cmd += ["-t", str(args.duration)]
    cmd += ["-i", str(src), "-vf", vf, "-loop", "0", str(out)]
    run_ffmpeg(cmd, args.dry_run)
    if not args.dry_run:
        print(f"Saved {out}  ({human_size(out.stat().st_size)})")


# --------------------------------------------------------------------------
# argument parsing
# --------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(
        prog="vidtool",
        description="Small command-line toolkit for everyday video jobs (wraps ffmpeg).",
    )
    parser.add_argument("--version", action="version", version=f"vidtool {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    sub.required = True

    def common(p, with_output=True):
        p.add_argument("input", help="input video file")
        if with_output:
            p.add_argument("-o", "--output", help="output file (default: next to the input)")
            p.add_argument("-y", "--yes", action="store_true", help="overwrite output if it exists")
        p.add_argument("--dry-run", action="store_true", help="print the ffmpeg command and exit")

    p = sub.add_parser("info", help="show video details")
    p.add_argument("input", help="input video file")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("trim", help="cut a section out of a video")
    common(p)
    p.add_argument("-s", "--start", default="0", help="start time, e.g. 10, 1:30 (default 0)")
    p.add_argument("-e", "--end", help="end time, e.g. 45, 2:05 (default: end of video)")
    p.add_argument("--precise", action="store_true",
                   help="re-encode for a frame-accurate cut (slower; default cuts on keyframes)")
    p.set_defaults(func=cmd_trim)

    p = sub.add_parser("compress", help="shrink file size")
    common(p)
    p.add_argument("-q", "--quality", choices=["high", "medium", "low", "tiny"],
                   default="medium", help="quality preset (default: medium)")
    p.add_argument("--crf", type=int, help="advanced: x264 CRF 0-51, overrides --quality")
    p.add_argument("--max-height", type=int, metavar="PX",
                   help="scale down so height is at most PX (e.g. 720)")
    p.add_argument("--preset", default="medium",
                   choices=["ultrafast", "veryfast", "fast", "medium", "slow", "slower"],
                   help="encoder speed vs. size (default: medium)")
    p.set_defaults(func=cmd_compress)

    p = sub.add_parser("vertical", help="make a 1080x1920 (9:16) clip for Reels/TikTok/Shorts")
    common(p)
    p.add_argument("-m", "--mode", choices=["blur", "crop", "fit"], default="blur",
                   help="blur: video over blurred background (default); "
                        "crop: fill frame; fit: black bars")
    p.set_defaults(func=cmd_vertical)

    p = sub.add_parser("audio", help="extract the audio track")
    common(p)
    p.add_argument("-f", "--format", choices=["mp3", "m4a", "wav"], default="mp3",
                   help="audio format (default: mp3)")
    p.set_defaults(func=cmd_audio)

    p = sub.add_parser("gif", help="make a looping GIF")
    common(p)
    p.add_argument("-s", "--start", default="0", help="start time (default 0)")
    p.add_argument("-d", "--duration", type=float, default=5, help="length in seconds (default 5)")
    p.add_argument("--fps", type=int, default=12, help="frames per second (default 12)")
    p.add_argument("--width", type=int, default=480, help="width in pixels (default 480)")
    p.set_defaults(func=cmd_gif)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    require_tools()
    args.func(args)


if __name__ == "__main__":
    main()
