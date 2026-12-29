"""Build the video.

  python build.py segment I N        render part I of N (0-based) to out/segIII.mp4
  python build.py join [files...]    soundtrack + join parts + cover -> out/electricity_*.mp4
  python build.py all                everything on one machine

SCALE=1 (default) renders 1920x1080, SCALE=2 renders 3840x2160 (4K).
MBPS=4 in the environment caps the video bitrate (two-pass) for a smaller file.
"""
import glob, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ANIM, OUT = os.path.join(HERE, "anim"), os.path.join(HERE, "out")
SCALE = int(os.environ.get("SCALE", "1"))
NAME = "electricity_4k.mp4" if SCALE == 2 else "electricity_1080p.mp4"
END = 90.0

def run(*cmd, **kw):
    subprocess.run(list(cmd), check=True, **kw)

def segment(i, n):
    os.makedirs(OUT, exist_ok=True)
    frames = int(END*30)
    a, b = frames*i//n, frames*(i+1)//n
    run(sys.executable, os.path.join(ANIM, "render.py"), "video", os.path.join(OUT, f"seg{i:03d}.mp4"), str(a/30), str(b/30))

def join(parts):
    os.makedirs(OUT, exist_ok=True)
    parts = [os.path.abspath(p) for p in parts] or sorted(glob.glob(os.path.join(OUT, "seg*.mp4")))
    run(sys.executable, os.path.join(ANIM, "audio.py"))
    listing = os.path.join(OUT, "parts.txt")
    with open(listing, "w") as f:
        f.writelines(f"file '{p}'\n" for p in parts)
    cover = os.path.join(HERE, "cover_clean.jpg")
    w, h = 1920*SCALE, 1080*SCALE
    video = (f"[1:v]scale={w}:{h},format=rgba,fade=t=out:st=0.5:d=0.4:alpha=1[c];"
             f"[0:v][c]overlay=eof_action=pass,format=yuv420p[v]")
    sound = "[2:a]volume=5dB,alimiter=limit=0.84:attack=4:release=90:level=false,aresample=48000[a]"
    inputs = ["-f", "concat", "-safe", "0", "-i", listing,
              "-loop", "1", "-framerate", "30", "-t", "0.9", "-i", cover,
              "-i", os.path.join(OUT, "mix.wav")]
    master = os.path.join(OUT, "master.mp4")
    base = ["ffmpeg", "-v", "error", "-y", *inputs]
    codec = ["-c:v", "libx264", "-preset", "slow", "-pix_fmt", "yuv420p"]
    mbps = os.environ.get("MBPS")
    if mbps:
        rate = ["-b:v", f"{mbps}M", "-passlogfile", os.path.join(OUT, "pass")]
        run(*base, "-filter_complex", video, "-map", "[v]", *codec, *rate, "-pass", "1", "-an", "-f", "null", os.devnull)
        rate += ["-pass", "2"]
    else:
        rate = ["-crf", "20"]
    run(*base, "-filter_complex", video + ";" + sound, "-map", "[v]", "-map", "[a]", *codec, *rate,
        "-c:a", "aac", "-b:a", "192k", "-t", str(END), master)
    # embed the cover as the file's thumbnail
    final = os.path.join(OUT, NAME)
    run("ffmpeg", "-v", "error", "-y", "-i", master, "-i", cover, "-map", "0", "-map", "1", "-c", "copy",
        "-disposition:v:1", "attached_pic", "-movflags", "+faststart", final)
    os.remove(master)
    print("done:", final, f"{os.path.getsize(final)/1e6:.1f} MB")

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "segment":
        segment(int(sys.argv[2]), int(sys.argv[3]))
    elif mode == "join":
        join(sys.argv[2:])
    else:
        for i in range(6): segment(i, 6)
        join([])
