#!/usr/bin/env python3
"""Free Tagalog narrator: Microsoft's fil-PH voice through the edge-tts library.

Needs internet, so it runs in GitHub Actions (.github/workflows/moon-voice.yml).
Writes moon/voice/line<N>.mp3 and moon/voice/words.json (word timings for the
subtitles). No account or API key is used. edge-tts is an unofficial client of the
Edge "read aloud" service, so it can stop working if Microsoft changes it.
"""
import asyncio
import hashlib
import json
import pathlib

import edge_tts

HERE = pathlib.Path(__file__).resolve().parent
VOICE_DIR = HERE / "voice"


async def speak(cfg, line):
    """One narration line -> (mp3 bytes, [{word, start, end}] in seconds)."""
    com = edge_tts.Communicate(
        line["text"], cfg["voice"],
        rate=line.get("rate", cfg["rate"]), pitch=line.get("pitch", cfg["pitch"]),
        boundary="WordBoundary",
    )
    audio, words = bytearray(), []
    async for chunk in com.stream():
        if chunk["type"] == "audio":
            audio += chunk["data"]
        elif chunk["type"] == "WordBoundary":
            start = chunk["offset"] / 1e7  # ticks of 100 ns
            words.append({"word": chunk["text"], "start": round(start, 3),
                          "end": round(start + chunk["duration"] / 1e7, 3)})
    if not audio or not words:
        raise RuntimeError(f"no audio or no word timings for line {line['id']}")
    return bytes(audio), words


async def main():
    cfg = json.loads((HERE / "script.json").read_text(encoding="utf-8"))
    VOICE_DIR.mkdir(exist_ok=True)
    timings, clips = {}, {}
    for line in cfg["lines"]:
        for attempt in range(3):
            try:
                audio, words = await speak(cfg, line)
                break
            except Exception:
                if attempt == 2:
                    raise
                await asyncio.sleep(5 * (attempt + 1))
        clips[line["id"]] = audio
        timings[str(line["id"])] = {
            "text_sha256": hashlib.sha256(line["text"].encode()).hexdigest(),
            "words": words,
        }
        print(f"line {line['id']}: {words[-1]['end']:.2f}s, {len(words)} words")
    # write only after every line succeeded, and swap whole files in at the end,
    # so a failure part-way cannot leave audio and timings out of step
    outputs = {VOICE_DIR / f"line{line_id}.mp3": audio for line_id, audio in clips.items()}
    outputs[VOICE_DIR / "words.json"] = json.dumps(timings, ensure_ascii=False, indent=1).encode("utf-8")
    temps = {path: path.with_name(path.name + ".tmp") for path in outputs}
    try:
        for path, data in outputs.items():
            temps[path].write_bytes(data)
        for path, temp in temps.items():
            temp.replace(path)
    finally:
        for temp in temps.values():
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    asyncio.run(main())
