# jun

`vidtool` is a small command-line toolkit for everyday video jobs. It wraps
[ffmpeg](https://ffmpeg.org) so you don't have to remember the flags.

No dependencies beyond Python 3.8+ and ffmpeg.

## Setup

Install ffmpeg (it must include `ffprobe`):

```
sudo apt install ffmpeg      # Debian / Ubuntu
brew install ffmpeg          # macOS
```

Then run the script directly:

```
python3 vidtool.py --help
```

Optional: `chmod +x vidtool.py` and copy it somewhere on your PATH as `vidtool`.

## Commands

| Command    | What it does                                           |
|------------|--------------------------------------------------------|
| `info`     | Show duration, size, resolution, codecs, bitrate       |
| `trim`     | Cut a section out of a video                           |
| `compress` | Shrink file size                                       |
| `vertical` | Make a 1080x1920 (9:16) clip for Reels, TikTok, Shorts |
| `audio`    | Extract the audio track as mp3, m4a or wav             |
| `gif`      | Make a looping GIF                                     |

Outputs are saved next to the input (for example `clip_compressed.mp4`) unless
you pass `-o`. Existing files are never overwritten unless you pass `-y`.
Add `--dry-run` to any command to print the ffmpeg command without running it.

## Examples

```
python3 vidtool.py info clip.mp4

# keep 0:10 to 0:45 (instant, cuts on the nearest keyframe)
python3 vidtool.py trim clip.mp4 -s 0:10 -e 0:45

# same, but frame-accurate (re-encodes, slower)
python3 vidtool.py trim clip.mp4 -s 0:10 -e 0:45 --precise

# smaller file; presets: high, medium, low, tiny
python3 vidtool.py compress clip.mp4 -q low --max-height 720

# vertical for social; modes: blur (default), crop, fit
python3 vidtool.py vertical clip.mp4 -m blur

# audio only
python3 vidtool.py audio clip.mp4 -f mp3

# 5-second GIF starting at 0:03
python3 vidtool.py gif clip.mp4 -s 3 -d 5 --width 480
```

## Notes

- `trim` without `--precise` copies the streams instead of re-encoding, so it
  is instant and lossless, but the cut can land a fraction of a second off.
- `vertical` modes: `blur` shows the whole video over a blurred copy of itself,
  `crop` fills the frame by cropping the sides, `fit` adds black bars.
