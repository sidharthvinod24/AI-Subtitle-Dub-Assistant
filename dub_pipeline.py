"""
Dubbing pipeline:
  1. Create a test video (English TTS + color bars) if no input given
  2. Transcribe or load segments
  3. Translate text (Groq if GROQ_API_KEY set, else demo translation)
  4. Generate TTS per segment (edge-tts)
  5. Time-stretch each segment to fit original duration (ffmpeg atempo)
  6. Build full-length dubbed audio track
  7. Merge dubbed audio with original video → final.mp4

Usage:
    python dub_pipeline.py [--input INPUT_VIDEO] [--target-lang LANG] [--voice VOICE]
"""

import os
import sys
import asyncio
import subprocess
import json
import tempfile
import struct
import wave
import math
import argparse
from pathlib import Path

from imageio_ffmpeg import get_ffmpeg_exe

FFMPEG = get_ffmpeg_exe()

# ─── Helpers ──────────────────────────────────────────────────────────────────

def run_ffmpeg(*args, check=True):
    cmd = [FFMPEG, "-y"] + list(args)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"ffmpeg error:\n{r.stderr[-800:]}")
    return r


def get_duration(path: str) -> float:
    """Return duration in seconds using ffprobe bundled alongside ffmpeg."""
    ffprobe = FFMPEG.replace("ffmpeg", "ffprobe").replace("ffmpeg-win", "ffprobe-win")
    if not os.path.exists(ffprobe):
        # Fallback: parse ffmpeg output
        r = subprocess.run(
            [FFMPEG, "-i", path],
            capture_output=True, text=True
        )
        for line in r.stderr.splitlines():
            if "Duration:" in line:
                t = line.split("Duration:")[1].split(",")[0].strip()
                h, m, s = t.split(":")
                return float(h) * 3600 + float(m) * 60 + float(s)
        raise RuntimeError(f"Could not determine duration of {path}")
    r = subprocess.run(
        [ffprobe, "-v", "quiet", "-print_format", "json",
         "-show_streams", path],
        capture_output=True, text=True
    )
    data = json.loads(r.stdout)
    for stream in data.get("streams", []):
        dur = stream.get("duration")
        if dur:
            return float(dur)
    raise RuntimeError(f"Could not determine duration of {path}")


def write_silence(path: str, duration: float, sample_rate: int = 24000):
    """Write a silent WAV file."""
    n_samples = int(sample_rate * duration)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_samples)


# ─── Step 1: Create test video ────────────────────────────────────────────────

async def create_test_video(output_path: str = "test_source.mp4"):
    """Generate a 30-second test video with English speech + color bars."""
    import edge_tts

    segments = [
        (0.0,  5.0,  "Hello, welcome to this demonstration of the automated dubbing pipeline."),
        (5.5,  11.0, "This system transcribes speech, translates the text, and regenerates audio."),
        (11.5, 17.0, "The result is a dubbed video where the speech duration matches the original."),
        (17.5, 22.0, "You can use this with any video to create a dubbed version automatically."),
        (22.5, 28.0, "This is the end of the demonstration. Thank you for watching."),
    ]
    total_duration = 30.0

    print("Generating source English audio with edge-tts...")
    with tempfile.TemporaryDirectory() as tmp:
        # Generate TTS for each segment
        seg_paths = []
        for i, (start, end, text) in enumerate(segments):
            seg_path = os.path.join(tmp, f"seg_{i}.mp3")
            communicate = edge_tts.Communicate(text, voice="en-US-JennyNeural")
            await communicate.save(seg_path)
            seg_paths.append((start, end, seg_path))

        # Build a 30-second audio track by placing segments at their timestamps
        sr = 44100
        total_samples = int(total_duration * sr)
        audio_data = bytearray(total_samples * 2)  # 16-bit PCM

        for start, end, seg_path in seg_paths:
            # Convert mp3 to raw PCM
            raw_path = seg_path.replace(".mp3", ".raw")
            run_ffmpeg(
                "-i", seg_path,
                "-f", "s16le", "-ar", str(sr), "-ac", "1",
                raw_path
            )
            with open(raw_path, "rb") as f:
                seg_data = f.read()
            # Limit to available slot
            slot_samples = int((end - start) * sr)
            slot_bytes = slot_samples * 2
            seg_data = seg_data[:slot_bytes]
            offset = int(start * sr) * 2
            audio_data[offset:offset + len(seg_data)] = seg_data

        # Write combined WAV
        audio_wav = os.path.join(tmp, "source_audio.wav")
        with wave.open(audio_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(bytes(audio_data))

        # Create color-bar video + audio → mp4
        print(f"Creating test video: {output_path}")
        run_ffmpeg(
            "-f", "lavfi", "-i", f"color=c=blue:size=640x360:duration={total_duration}:rate=25",
            "-i", audio_wav,
            "-shortest",
            "-c:v", "libx264", "-crf", "28",
            "-c:a", "aac", "-b:a", "128k",
            output_path
        )

    print(f"Test video created: {output_path}")
    return segments, total_duration


# ─── Step 2: Extract audio ────────────────────────────────────────────────────

def extract_audio(video_path: str, out_wav: str):
    print(f"Extracting audio from {video_path}...")
    run_ffmpeg(
        "-i", video_path,
        "-vn", "-ac", "1", "-ar", "16000",
        "-f", "wav", out_wav
    )
    print(f"Audio extracted -> {out_wav}")


# ─── Step 3: Transcribe ───────────────────────────────────────────────────────

def transcribe_audio(wav_path: str) -> list[dict]:
    """Use faster-whisper if available, else raise with instructions."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise ImportError("faster-whisper not installed. Run: pip install faster-whisper")

    print("Loading Whisper model (base)...")
    model = WhisperModel("base", device="cpu", compute_type="int8")
    raw_segments, info = model.transcribe(wav_path, beam_size=5, word_timestamps=False)
    segments = [
        {"start": s.start, "end": s.end, "text": s.text.strip()}
        for s in raw_segments
    ]
    print(f"Transcribed {len(segments)} segments. Language: {info.language}")
    return segments


# ─── Step 4: Translate ────────────────────────────────────────────────────────

def translate_segments(segments: list[dict], target_language: str) -> list[dict]:
    """Translate segments. Uses Groq if GROQ_API_KEY is set, else simple demo."""
    groq_key = os.getenv("GROQ_API_KEY")

    if groq_key:
        print(f"Translating {len(segments)} segments via Groq...")
        try:
            from groq import Groq
            client = Groq(api_key=groq_key)
            translated = []
            for i, seg in enumerate(segments):
                response = client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": (
                            f"Translate the following English subtitle text to {target_language}. "
                            "Output ONLY the translated text, nothing else."
                        )},
                        {"role": "user", "content": seg["text"]}
                    ],
                    model="llama-3.1-8b-instant"
                )
                translated_text = response.choices[0].message.content.strip()
                translated.append({**seg, "text": translated_text})
                print(f"  [{i+1}/{len(segments)}] {seg['text'][:40]} -> {translated_text[:40]}")
            return translated
        except Exception as e:
            print(f"Groq translation failed: {e}. Falling back to demo translation.")

    # Demo: wrap text in brackets to show translation happened
    print(f"No GROQ_API_KEY set. Using demo mode (Spanish placeholders).")
    demo_map = {
        "Hello, welcome to this demonstration of the automated dubbing pipeline.":
            "Hola, bienvenido a esta demostración del sistema de doblaje automatizado.",
        "This system transcribes speech, translates the text, and regenerates audio.":
            "Este sistema transcribe el habla, traduce el texto y regenera el audio.",
        "The result is a dubbed video where the speech duration matches the original.":
            "El resultado es un video doblado donde la duración del habla coincide con el original.",
        "You can use this with any video to create a dubbed version automatically.":
            "Puedes usar esto con cualquier video para crear una versión doblada automáticamente.",
        "This is the end of the demonstration. Thank you for watching.":
            "Este es el final de la demostración. Gracias por ver.",
    }
    return [
        {**seg, "text": demo_map.get(seg["text"], f"[{seg['text']}]")}
        for seg in segments
    ]


# ─── Step 5: Generate TTS ─────────────────────────────────────────────────────

async def generate_tts(text: str, voice: str, out_path: str):
    """Generate TTS audio for text using edge-tts."""
    import edge_tts
    communicate = edge_tts.Communicate(text, voice=voice)
    await communicate.save(out_path)


# ─── Step 6: Time-stretch ─────────────────────────────────────────────────────

def get_wav_duration(path: str) -> float:
    with wave.open(path, "rb") as wf:
        return wf.getnframes() / wf.getframerate()


def timestretch_to_duration(input_path: str, output_path: str, target_duration: float):
    """Stretch/compress audio to match target_duration using ffmpeg atempo."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        pcm_in = f.name

    # Convert to WAV first
    run_ffmpeg("-i", input_path, "-f", "wav", "-ac", "1", "-ar", "24000", pcm_in)
    actual = get_wav_duration(pcm_in)

    if actual <= 0 or target_duration <= 0:
        # Just copy silence
        write_silence(output_path, target_duration, 24000)
        os.unlink(pcm_in)
        return

    ratio = actual / target_duration  # >1 means need to speed up, <1 slow down

    # atempo supports 0.5..2.0; chain filters for extreme ratios
    if abs(ratio - 1.0) < 0.01:
        # No stretch needed
        run_ffmpeg("-i", pcm_in, "-c", "copy", output_path)
    else:
        # Build atempo filter chain
        filters = []
        r = ratio
        while r > 2.0:
            filters.append("atempo=2.0")
            r /= 2.0
        while r < 0.5:
            filters.append("atempo=0.5")
            r *= 2.0
        filters.append(f"atempo={r:.6f}")
        af = ",".join(filters)
        run_ffmpeg("-i", pcm_in, "-filter:a", af, "-f", "wav", output_path)

    os.unlink(pcm_in)


# ─── Step 7: Build dubbed audio track ────────────────────────────────────────

async def build_dubbed_track(
    segments: list[dict],
    video_duration: float,
    voice: str,
    out_path: str,
):
    """Generate TTS for each segment, stretch to fit, assemble full track."""
    sr = 24000
    total_samples = int(video_duration * sr)
    track = bytearray(total_samples * 2)  # 16-bit mono silence

    with tempfile.TemporaryDirectory() as tmp:
        for i, seg in enumerate(segments):
            start = seg["start"]
            end = seg["end"]
            slot_dur = end - start
            text = seg["text"].strip()

            if not text:
                continue

            print(f"  Segment {i+1}/{len(segments)}: [{start:.1f}s-{end:.1f}s] {text[:50]}")

            # Generate TTS
            mp3_path = os.path.join(tmp, f"tts_{i}.mp3")
            await generate_tts(text, voice, mp3_path)

            # Stretch to slot duration
            stretched_path = os.path.join(tmp, f"stretched_{i}.wav")
            timestretch_to_duration(mp3_path, stretched_path, slot_dur)

            # Read stretched WAV
            with wave.open(stretched_path, "rb") as wf:
                seg_sr = wf.getframerate()
                seg_data = wf.readframes(wf.getnframes())

            # Resample to track sr if needed
            if seg_sr != sr:
                resampled = os.path.join(tmp, f"resampled_{i}.wav")
                run_ffmpeg("-i", stretched_path, "-ar", str(sr), resampled)
                with wave.open(resampled, "rb") as wf:
                    seg_data = wf.readframes(wf.getnframes())

            # Place into track at correct offset
            offset_bytes = int(start * sr) * 2
            end_bytes = min(offset_bytes + len(seg_data), len(track))
            actual_len = end_bytes - offset_bytes
            if actual_len > 0:
                track[offset_bytes:end_bytes] = seg_data[:actual_len]

    # Write final dubbed WAV
    with wave.open(out_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(track))

    print(f"Dubbed audio track saved -> {out_path}")


# ─── Step 8: Merge video + dubbed audio ──────────────────────────────────────

def merge_final(video_path: str, dubbed_audio_path: str, output_path: str = "final.mp4"):
    """Replace original audio with dubbed audio, preserving video duration."""
    video_dur = get_duration(video_path)
    print(f"Merging video ({video_dur:.2f}s) with dubbed audio -> {output_path}")
    run_ffmpeg(
        "-i", video_path,
        "-i", dubbed_audio_path,
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "128k",
        "-t", str(video_dur),  # Ensure output matches source duration exactly
        output_path
    )
    out_dur = get_duration(output_path)
    print(f"Final output: {output_path} | Duration: {out_dur:.2f}s (source: {video_dur:.2f}s)")
    return video_dur, out_dur


# ─── Main ─────────────────────────────────────────────────────────────────────

async def main_async(args):
    input_video = args.input
    target_lang = args.target_lang
    voice = args.voice

    # Step 1: Use or create test video
    hardcoded_segments = None
    if not input_video or not os.path.exists(input_video):
        print("No input video found. Creating test video...")
        input_video = "test_source.mp4"
        hardcoded_segments, _ = await create_test_video(input_video)
        # Convert to dict format
        hardcoded_segments = [
            {"start": s, "end": e, "text": t}
            for s, e, t in hardcoded_segments
        ]

    video_duration = get_duration(input_video)
    print(f"Source video: {input_video} ({video_duration:.2f}s)")

    # Step 2 & 3: Get segments
    if hardcoded_segments:
        print("Using known segments from test video (skipping transcription).")
        segments = hardcoded_segments
    else:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            audio_wav = f.name
        extract_audio(input_video, audio_wav)

        # Check for existing SRT
        srt_path = Path(input_video).with_suffix(".srt")
        if srt_path.exists():
            print(f"Loading segments from SRT: {srt_path}")
            segments = parse_srt(str(srt_path))
        else:
            print("Transcribing audio...")
            segments = transcribe_audio(audio_wav)
        os.unlink(audio_wav)

    print(f"\nLoaded {len(segments)} segments.")

    # Step 4: Translate
    print(f"\nTranslating to {target_lang}...")
    translated_segments = translate_segments(segments, target_lang)

    # Step 5-7: Build dubbed audio track
    print("\nGenerating TTS and building dubbed audio track...")
    dubbed_audio = "dubbed_audio.wav"
    await build_dubbed_track(translated_segments, video_duration, voice, dubbed_audio)

    # Step 8: Merge
    print("\nMerging final video...")
    source_dur, final_dur = merge_final(input_video, dubbed_audio, "final.mp4")

    # Cleanup
    if os.path.exists(dubbed_audio):
        os.remove(dubbed_audio)

    print("\n" + "="*60)
    print("DONE!")
    print(f"  Source duration : {source_dur:.3f}s")
    print(f"  Final duration  : {final_dur:.3f}s")
    match = abs(source_dur - final_dur) < 1.0
    print(f"  Duration match  : {'YES' if match else 'NO'}")
    print(f"  Output file     : final.mp4")
    print("="*60)


def parse_srt(srt_path: str) -> list[dict]:
    """Parse an SRT file into segments."""
    segments = []
    with open(srt_path, encoding="utf-8") as f:
        content = f.read()
    import re
    pattern = re.compile(
        r"\d+\n(\d{2}:\d{2}:\d{2},\d{3}) --> (\d{2}:\d{2}:\d{2},\d{3})\n(.*?)(?=\n\n|\Z)",
        re.DOTALL
    )
    def ts(t):
        h, m, rest = t.split(":")
        s, ms = rest.split(",")
        return int(h)*3600 + int(m)*60 + int(s) + int(ms)/1000
    for m in pattern.finditer(content):
        segments.append({
            "start": ts(m.group(1)),
            "end": ts(m.group(2)),
            "text": m.group(3).replace("\n", " ").strip()
        })
    return segments


def main():
    parser = argparse.ArgumentParser(description="Automated dubbing pipeline")
    parser.add_argument("--input", "-i", default=None, help="Input video file")
    parser.add_argument("--target-lang", "-l", default="Spanish", help="Target language")
    parser.add_argument("--voice", "-v", default="es-ES-AlvaroNeural",
                        help="edge-tts voice for target language")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
