"""python render.py  ->  out/heatstroke_42c.mp4 (1080x1920, 30 fps, 75 s)"""
import os, subprocess, sys
from multiprocessing import Pool
import art
FPS = 30
HERE = os.path.dirname(os.path.abspath(__file__))
def raw(i): return art.frame(i / FPS).tobytes()
if __name__ == '__main__':
    out = os.path.join(HERE, 'out'); os.makedirs(out, exist_ok=True)
    wav, mp4 = os.path.join(out, 'audio.wav'), os.path.join(out, 'heatstroke_42c.mp4')
    subprocess.run([sys.executable, os.path.join(HERE, 'audio.py'), wav], check=True)
    ff = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{art.W}x{art.H}',
        '-r', str(FPS), '-i', '-', '-i', wav, '-vf', 'scale=1080:1920:flags=neighbor',
        '-c:v', 'libx264', '-preset', 'slow', '-crf', '20', '-pix_fmt', 'yuv420p', '-af', 'loudnorm=I=-15:TP=-1.5',
        '-c:a', 'aac', '-b:a', '192k', '-ar', '44100', '-movflags', '+faststart', '-shortest', mp4], stdin=subprocess.PIPE)
    with Pool() as p:
        for b in p.imap(raw, range(int(art.DURATION * FPS)), chunksize=8): ff.stdin.write(b)
    ff.stdin.close()
    if ff.wait(): sys.exit('ffmpeg failed')
    print(mp4)
