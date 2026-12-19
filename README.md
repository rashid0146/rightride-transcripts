# RightRide transcripts

Machine transcripts of Pakistani electric-scooter **owner interviews** on YouTube, made with Whisper large-v3, for RightRide research. They are raw and unchecked: a person checks each video before any finding is used. The research itself (models, question set, answers) lives in a separate private repo.

- `transcripts/whisper/<YouTube video id>.json`: every segment with start/end seconds, text (Urdu), and Whisper's confidence numbers (avg_logprob, no_speech_prob, compression_ratio, per-word probability).
- `scripts/transcribe.py`: the settings (Urdu, beam 5, voice-activity filter, word timestamps, brand-name prompt).
- `.github/workflows/transcribe.yml`: one job per video, up to 20 at once.

## Running a batch
1. On the laptop, download audio with yt-dlp (`-f "bestaudio[ext=m4a]" --js-runtimes node --remote-components ejs:github -o "%(id)s.%(ext)s"`). Why: YouTube blocks GitHub's servers.
2. Encrypt each file: `openssl enc -aes-256-cbc -pbkdf2 -pass file:C:/Users/rashi/.rightride-audio-key -in ID.m4a -out ID.m4a.enc`. Why: this repo is public and the audio is other people's content. The key is in `C:/Users/rashi/.rightride-audio-key` (64 hex characters, no newline) on the laptop and in the repo secret `AUDIO_KEY`, nowhere else.
3. `gh release create audio-batch-N --prerelease --notes "Encrypted audio for transcription" *.m4a.enc`
4. Actions → Transcribe → Run workflow, release `audio-batch-N`. Videos already in `transcripts/whisper/` are skipped. The save job commits all finished transcripts in one commit.

Speed (2026-12-19): about 4.9 minutes per audio minute on a 2-core runner; public runners have 4 cores.
