"""
  python render.py preview out/sheet.png 2.5 12 49.8   # still frames at those seconds
  python render.py scene s1 s2                          # render scenes to out/<scene>.mp4
  python render.py mux                                  # join scenes + sound -> out/*.mp4
"""
import os, subprocess, sys
from PIL import Image, ImageDraw

from timeline import HERE, FPS, SC, TOTAL

OUT = HERE / "out"
NAME = "Ang_Huling_Yakap_ni_Nanay_3D"

def scene_at(t):
    return next(k for k, v in SC.items() if v[0] <= t < v[1])

def preview(path, times):
    from engine import Engine
    from shots import frame
    eng = Engine()
    cols = min(6, len(times))
    sheet = Image.new("RGB", (360 * cols, 640 * ((len(times) + cols - 1) // cols)))
    for n, t in enumerate(times):
        data = frame(eng, scene_at(t), round(t * FPS) / FPS)
        im = Image.frombytes("RGB", (eng.w, eng.h), data).transpose(Image.FLIP_TOP_BOTTOM).resize((360, 640), Image.LANCZOS)
        ImageDraw.Draw(im).text((6, 6), f"{t:.1f}", fill=(0, 255, 0))
        sheet.paste(im, (n % cols * 360, n // cols * 640))
    sheet.save(path)

def scene(names):
    from engine import Engine
    from shots import frame
    OUT.mkdir(exist_ok=True)
    eng = Engine()
    for sc in names:
        a, b = SC[sc]
        tmp = OUT / f"{sc}.tmp.mp4"
        ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{eng.w}x{eng.h}",
                               "-r", str(FPS), "-i", "-", "-vf", "vflip", "-c:v", "libx264", "-preset", "medium", "-crf", "19",
                               "-pix_fmt", "yuv420p", str(tmp)], stdin=subprocess.PIPE)
        f0, f1 = round(a * FPS), round(b * FPS)
        for f in range(f0, f1):
            ff.stdin.write(frame(eng, sc, f / FPS))
            if (f - f0) % 100 == 0:
                print(sc, f - f0, "/", f1 - f0, flush=True)
        ff.stdin.close()
        if ff.wait() != 0:
            raise SystemExit(f"ffmpeg failed on {sc}")
        os.replace(tmp, OUT / f"{sc}.mp4")

def mux():
    (OUT / "list.txt").write_text("".join(f"file '{k}.mp4'\n" for k in SC))
    def run(*a):
        subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, a)], check=True)
    run("-f", "concat", "-safe", "0", "-i", OUT / "list.txt", "-c", "copy", OUT / "silent.mp4")
    run("-i", OUT / "silent.mp4", "-i", OUT / "mix.wav", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart", OUT / f"{NAME}_HD.mp4")
    # a copy small enough to send around from a phone (under 30 MB)
    rate = int((27.5 * 8 * 1024 * 1024 / TOTAL - 128000) / 1000)
    common = ["-i", OUT / f"{NAME}_HD.mp4", "-c:v", "libx264", "-preset", "medium", "-b:v", f"{rate}k", "-pix_fmt", "yuv420p",
              "-passlogfile", OUT / "pass"]
    run(*common, "-pass", "1", "-an", "-f", "null", os.devnull)
    run(*common, "-pass", "2", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", OUT / f"{NAME}_phone.mp4")

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "preview":
        preview(sys.argv[2], [float(x) for x in sys.argv[3:]])
    elif cmd == "scene":
        scene(sys.argv[2:])
    elif cmd == "mux":
        mux()
