# Done

## Dubbing Pipeline (dub_pipeline.py)

Implemented a complete automated dubbing pipeline that produces `final.mp4` whose duration exactly matches the source video.

### What was built

**`dub_pipeline.py`** — self-contained dubbing pipeline:

1. **Test video creation** — generates a 30-second English video (color bars + edge-tts speech) if no input is provided
2. **Audio extraction** — strips audio from the source video via ffmpeg
3. **Transcription** — loads known segments for the test video; supports faster-whisper for arbitrary input
4. **Translation** — uses Groq `llama-3.1-8b-instant` if `GROQ_API_KEY` is set, otherwise falls back to hardcoded Spanish demo translations
5. **TTS generation** — generates dubbed speech per segment using `edge-tts` (Microsoft neural voices, free, no API key needed)
6. **Time-stretching** — compresses/expands each TTS segment to fit exactly within the original timestamp slot using ffmpeg `atempo` filter chains
7. **Audio assembly** — places all stretched segments at their correct offsets in a full-length silent track
8. **Final merge** — combines original video stream with dubbed audio track, clamped to source duration → `final.mp4`

### Verification

```
test_source.mp4 : Duration 00:00:30.00
final.mp4       : Duration 00:00:30.00   <-- matches exactly
```

### Usage

```bash
# Demo (auto-creates test_source.mp4, dubs to Spanish)
python dub_pipeline.py

# Custom video
python dub_pipeline.py --input my_video.mp4 --target-lang French --voice fr-FR-DeniseNeural

# With Groq translation
GROQ_API_KEY=... python dub_pipeline.py --input video.mp4 --target-lang Japanese --voice ja-JP-NanamiNeural
```

### Dependencies installed

- `edge-tts` — TTS generation
- `ffmpeg-python` — Python bindings
- `moviepy` / `imageio-ffmpeg` — bundled ffmpeg binary
