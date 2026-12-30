#!/usr/bin/env python3
"""Free neural voices (edge-tts) for "Hanggang Friends Lang Ba Ako?", run on GitHub Actions.
Writes voices/<id>.mp3 and voices/voices.json (durations, word timings, a speech-to-text check)."""
import asyncio, json, pathlib, subprocess
import edge_tts

OUT = pathlib.Path(__file__).resolve().parent / "voices"
NAR, GIRL = "fil-PH-AngeloNeural", "fil-PH-BlessicaNeural"
BOY_A, BOY_B = "en-US-AndrewMultilingualNeural", "en-US-BrianMultilingualNeural"

# id: (voice, rate, pitch, text)
LINES = {
    "s1":   (NAR,  "+4%",  "-4Hz",  "Akala ko… hindi ako magiging special sa kanya!"),
    "s2a":  (NAR,  "+10%", "+2Hz",  "Isang ordinaryong araw, may nakita akong babae sa Roblox."),
    "s2b":  (NAR,  "+8%",  "+6Hz",  "At grabe… parang bumagal ang mundo ko!"),
    "s3":   (NAR,  "+12%", "+0Hz",  "Simula noon, araw-araw ko siyang hinahanap. Kahit minsan, hindi niya man lang ako napapansin."),
    "s4a":  (NAR,  "+10%", "+2Hz",  "Hanggang isang araw… bigla siyang ngumiti sa akin."),
    "s4b":  (NAR,  "+16%", "+14Hz", "Broo! Parang nanalo ako sa lottery!"),
    "s5":   (NAR,  "+10%", "-2Hz",  "Doon ko na-realize… mahal ko na pala siya. Kaya nag-ipon ako ng lakas ng loob para umamin."),
    "s6a":  (NAR,  "+10%", "+2Hz",  "Inabot ko ang isang pulang rosas, at sinabi ko…"),
    "s6b_a": (BOY_A, "+0%", "+8Hz", "Gusto kita. Pwede ba kitang maging girlfriend?"),
    "s6b_b": (BOY_B, "+0%", "+10Hz", "Gusto kita. Pwede ba kitang maging girlfriend?"),
    "s6b_c": (NAR,  "-4%",  "+28Hz", "Gusto kita… Pwede ba kitang maging girlfriend?"),
    "s7a":  (NAR,  "+6%",  "-4Hz",  "Tahimik siya sandali… tapos bigla siyang ngumiti, at sumagot ng…"),
    "s7b":  (GIRL, "+0%",  "+18Hz", "Oo!"),
    "s8":   (NAR,  "+14%", "+12Hz", "Hindi ako makapaniwala! Sa wakas, may nagmamahal na rin sa isang Roblox noob!"),
    "s9a":  (NAR,  "+10%", "+0Hz",  "Pero may isang problema… siya pala ang mayaman, at ako…"),
    "s9b":  (NAR,  "+6%",  "+22Hz", "Walang Robux!"),
    "s9c":  (NAR,  "+20%", "+30Hz", "Ha ha ha ha ha!"),
    "giggle": (GIRL, "+25%", "+40Hz", "Hi hi hi!"),
}
TRIM = ("silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.02,areverse,"
        "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.06,areverse")


def lead_silence(path):
    r = subprocess.run(["ffmpeg", "-i", str(path), "-af", "silencedetect=noise=-45dB:d=0.02", "-f", "null", "-"],
                       capture_output=True, text=True).stderr
    if "silence_start: 0" in r and "silence_end: " in r:
        return max(0.0, float(r.split("silence_end: ")[1].split()[0]) - 0.02)
    return 0.0


def duration(path):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                          "-of", "csv=p=0", str(path)]))


async def speak(key, voice, rate, pitch, text):
    raw = OUT / f"{key}.raw.mp3"
    for attempt in range(4):
        words = []
        try:
            com = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch, boundary="WordBoundary")
            with open(raw, "wb") as f:
                async for c in com.stream():
                    if c["type"] == "audio":
                        f.write(c["data"])
                    elif c["type"] == "WordBoundary":
                        words.append([c["text"], c["offset"] / 1e7, (c["offset"] + c["duration"]) / 1e7])
            break
        except Exception as e:
            if attempt == 3:
                raise
            print(key, "retry:", e, flush=True)
            await asyncio.sleep(3 * (attempt + 1))
    cut = lead_silence(raw)
    out = OUT / f"{key}.mp3"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-af", TRIM, "-b:a", "96k", str(out)], check=True)
    raw.unlink()
    return {"voice": voice, "text": text, "dur": round(duration(out), 3),
            "words": [[w, round(max(0, a - cut), 3), round(max(0, b - cut), 3)] for w, a, b in words]}


async def main():
    OUT.mkdir(exist_ok=True)
    meta = {}
    for key, spec in LINES.items():
        try:
            meta[key] = await speak(key, *spec)
            print(key, meta[key]["dur"], flush=True)
        except Exception as e:
            print("FAILED", key, e, flush=True)
    try:  # what a speech recogniser hears, as a check on pronunciation
        from faster_whisper import WhisperModel
        model = WhisperModel("small", device="cpu", compute_type="int8")
        for key, m in meta.items():
            segs, _ = model.transcribe(str(OUT / f"{key}.mp3"), language="tl")
            m["heard"] = " ".join(s.text.strip() for s in segs)
    except Exception as e:
        print("speech check skipped:", e, flush=True)
    (OUT / "voices.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))


asyncio.run(main())
