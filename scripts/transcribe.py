"""Transcribe owner-interview audio with Whisper large-v3 (runs in GitHub Actions, one job per video).

Usage: python scripts/transcribe.py audio/*.m4a   (file name = YouTube video id)
Writes transcripts/whisper/<video id>.json: every segment with its timestamps and Whisper's
own confidence numbers, so weak lines can be flagged for the human checker.
Pass 2 re-transcribes every gap of more than GAP seconds with the silence filters off, because pass 1
silently dropped ~12 s stretches of real speech (pilot ZEKv-MN-Qoc: the top-speed answer). It also re-runs
"slow" segments (under SLOW words a second over 6+ s; normal speech is ~3.5), where Whisper stretched one word over
the dropped speech (pilot, 0:57), and keeps the pass-2 text only if it has more words. Pass-2 lines are marked
"pass": 2 so the checker looks at them.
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


GAP = 3.0  # seconds without a segment that pass 2 re-checks
SLOW = 1.5  # words per second below which a 6 s+ segment is re-checked


def gaps(segs, duration):
    """(start, end) of every stretch longer than GAP with no segment, including before the first and after the last."""
    edges = [0.0] + [x for s in segs for x in (s["start"], s["end"])] + [duration]
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a > GAP]


def is_slow(s):
    d = s["end"] - s["start"]
    return d > 6 and len(s["words"]) / d < SLOW


assert gaps([{"start": 1, "end": 5}, {"start": 12, "end": 20}], 21) == [(5, 12)]
assert is_slow({"start": 0, "end": 10, "words": [0] * 5}) and not is_slow({"start": 0, "end": 10, "words": [0] * 30})


def seg_dict(s, offset=0.0, pass_no=1):
    return {
        "start": round(s.start + offset, 2), "end": round(s.end + offset, 2), "text": s.text.strip(), "pass": pass_no,
        "avg_logprob": round(s.avg_logprob, 3), "no_speech_prob": round(s.no_speech_prob, 3),
        "compression_ratio": round(s.compression_ratio, 2),
        "words": [{"w": w.word, "start": round(w.start + offset, 2), "end": round(w.end + offset, 2), "p": round(w.probability, 3)}
                  for w in (s.words or [])],
    }


def redo(audio, a, b):
    lo = max(0.0, a - 0.5)
    part, _ = model.transcribe(
        audio[int(lo * 16000):int((b + 0.5) * 16000)], language="ur", beam_size=5,
        vad_filter=False, no_speech_threshold=None,  # the filters that dropped real speech in pass 1
        word_timestamps=True, condition_on_previous_text=False, initial_prompt=PROMPT)
    return [seg_dict(s, lo, 2) for s in part if s.text.strip()]


def fill_gaps(audio, segs, duration):
    holes = gaps(segs, duration)
    added = [x for a, b in holes for x in redo(audio, a, b)]
    out, replaced = [], 0
    for s in segs:
        new = redo(audio, s["start"], s["end"]) if is_slow(s) else []
        if sum(len(x["words"]) for x in new) > len(s["words"]):
            out += new
            replaced += 1
        else:
            out.append(s)
    print(f"pass 2: {len(holes)} gaps ({len(added)} segments added), {replaced} slow segments replaced", flush=True)
    return sorted(out + added, key=lambda s: s["start"])


print("loading model", flush=True)
model = WhisperModel(MODEL, device="cpu", compute_type="int8", cpu_threads=os.cpu_count())
print("model loaded", flush=True)
OUT.mkdir(parents=True, exist_ok=True)
for path in map(pathlib.Path, sys.argv[1:]):
    dest = OUT / f"{path.stem}.json"
    doc = json.loads(dest.read_text(encoding="utf-8")) if dest.exists() else None
    if doc and doc.get("gaps_filled"):
        print("skip (done)", path.stem)
        continue
    audio = load(path)
    if not doc:  # pass 1 (a file without gaps_filled already has it: run pass 2 only)
        print("transcribing", path.stem, flush=True)
        segments, info = model.transcribe(
            audio, language="ur", task="transcribe", beam_size=5,
            vad_filter=True, word_timestamps=True,
            condition_on_previous_text=False,  # stops one misheard line from snowballing into loops
            initial_prompt=PROMPT)
        segs = [seg_dict(s) for s in segments]
        # no assert: pass 1 found no speech in riding/music videos (batch 2); pass 2 still checks the whole video
        doc = {"video_id": path.stem, "engine": f"faster-whisper {MODEL} int8", "language": info.language,
               "duration_s": round(info.duration, 1), "prompt": PROMPT, "segments": segs}
    doc["segments"] = fill_gaps(audio, doc["segments"], doc["duration_s"])
    doc["gaps_filled"] = True
    doc["no_speech"] = not doc["segments"]
    dest.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print("done", path.stem, len(doc["segments"]), "segments")
