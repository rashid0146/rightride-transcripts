"""Transcribe owner-interview audio with Whisper large-v3 (runs in GitHub Actions, one job per video).

Usage: python scripts/transcribe.py audio/*.m4a   (file name = YouTube video id)
Writes transcripts/whisper/<video id>.json: every segment with its timestamps and Whisper's
own confidence numbers, so weak lines can be flagged for the human checker.
"""
import json, os, pathlib, subprocess, sys
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe  # bundled ffmpeg: the runner has none
from faster_whisper import WhisperModel

MODEL = "large-v3"
# Brand names and the words owners use, so Whisper spells them right. Kept short: long prompts make Whisper repeat itself.
PROMPT = ("الیکٹرک اسکوٹی، بیٹری، چارجنگ، رینج، کلومیٹر، Evee, Yadea, Metro, Vlektra, Jolta, Okla, "
          "Crown, Jinpeng, Revoo, Eveon, United, lithium, graphene, km, warranty, showroom.")
OUT = pathlib.Path("transcripts/whisper")


def load(path):
    # ffmpeg decode (16 kHz mono float), because faster-whisper's own PyAV reader breaks on new PyAV releases.
    raw = subprocess.run([get_ffmpeg_exe(), "-nostdin", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


print("loading model", flush=True)
model = WhisperModel(MODEL, device="cpu", compute_type="int8", cpu_threads=os.cpu_count())
print("model loaded", flush=True)
OUT.mkdir(parents=True, exist_ok=True)
for path in map(pathlib.Path, sys.argv[1:]):
    dest = OUT / f"{path.stem}.json"
    if dest.exists():
        print("skip (done)", path.stem)
        continue
    segments, info = model.transcribe(
        load(path), language="ur", task="transcribe", beam_size=5,
        vad_filter=True, word_timestamps=True,
        condition_on_previous_text=False,  # stops one misheard line from snowballing into loops
        initial_prompt=PROMPT)
    print("transcribing", path.stem, flush=True)
    segs = [{
        "start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip(),
        "avg_logprob": round(s.avg_logprob, 3), "no_speech_prob": round(s.no_speech_prob, 3),
        "compression_ratio": round(s.compression_ratio, 2),
        "words": [{"w": w.word, "start": round(w.start, 2), "end": round(w.end, 2), "p": round(w.probability, 3)}
                  for w in (s.words or [])],
    } for s in segments]
    assert segs, f"no speech found in {path.name}"
    dest.write_text(json.dumps({
        "video_id": path.stem, "engine": f"faster-whisper {MODEL} int8", "language": info.language,
        "duration_s": round(info.duration, 1), "prompt": PROMPT, "segments": segs,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print("done", path.stem, len(segs), "segments")
