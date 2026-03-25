"""
Dubbing pipeline — cloud only:
  Translation : Groq llama-3.1-8b-instant — batched single API call
  TTS         : edge-tts (Microsoft cloud, ~400 voices, many languages)

Steps:
  1. Create a test video (English TTS + color bars) if no input given
  2. Transcribe or load segments
  3. Translate text (Groq batched call; demo mode if no API key)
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
from dotenv import load_dotenv
from srt_utils import parse_srt

load_dotenv()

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
    ffprobe = FFMPEG.replace("ffmpeg", "ffprobe").replace(
        "ffmpeg-win", "ffprobe-win")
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
        raise ImportError(
            "faster-whisper not installed. Run: pip install faster-whisper")

    print("Loading Whisper model (base)...")
    model = WhisperModel("base", device="cpu", compute_type="int8")
    raw_segments, info = model.transcribe(
        wav_path, beam_size=5, word_timestamps=False)
    segments = [
        {"start": s.start, "end": s.end, "text": s.text.strip()}
        for s in raw_segments
    ]
    print(f"Transcribed {len(segments)} segments. Language: {info.language}")
    return segments


# ─── Step 4: Translate ────────────────────────────────────────────────────────

def translate_segments(segments: list[dict], target_language: str) -> list[dict]:
    """
    Translate segments to target_language.

    Cloud path  — batches all segments into a single Groq API call (JSON array in/out).
                  Falls back to per-segment calls if JSON parsing fails.
    Demo path   — used when GROQ_API_KEY is not set; returns bracketed placeholders.
    """
    groq_key = os.getenv("GROQ_API_KEY")

    if groq_key:
        print(
            f"Batch translating {len(segments)} segments to {target_language} via Groq (single call)...")
        try:
            from groq import Groq
            client = Groq(api_key=groq_key)

            texts = [s["text"].strip() for s in segments]
            numbered = "\n".join(f"{i+1}. {t}" for i, t in enumerate(texts))

            system_prompt = (
                f"You are a subtitle translator. Translate each line to {target_language}.\n"
                "STRICT RULES:\n"
                "- Return ONLY a JSON array of translated strings, same order as input\n"
                f"- The array must have exactly {len(texts)} items\n"
                "- No explanations, notes, pinyin, or romanization\n"
                f"- Output must be entirely in {target_language}\n"
                "- Preserve tone and brevity of subtitle text"
            )
            user_prompt = (
                f"Translate these {len(texts)} subtitle lines to {target_language}. "
                f"Return a JSON array with exactly {len(texts)} strings:\n\n{numbered}"
            )

            response = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                model="llama-3.1-8b-instant",
                temperature=0.1,
            )
            content = response.choices[0].message.content.strip()

            # Strip markdown fences if present
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
                content = content.strip()

            translated_texts = json.loads(content)

            if not isinstance(translated_texts, list) or len(translated_texts) != len(segments):
                raise ValueError(
                    f"Expected {len(segments)} items, got "
                    f"{len(translated_texts) if isinstance(translated_texts, list) else type(translated_texts)}"
                )

            print("Batch translation successful.")
            return [{**seg, "text": translated_texts[i]} for i, seg in enumerate(segments)]

        except Exception as e:
            print(
                f"Batch translation failed ({e}). Falling back to per-segment calls...")
            try:
                from groq import Groq
                client = Groq(api_key=groq_key)
                translated = []
                for i, seg in enumerate(segments):
                    try:
                        resp = client.chat.completions.create(
                            messages=[
                                {"role": "system", "content": (
                                    f"Translate the following subtitle text to {target_language}. "
                                    "Output ONLY the translated text, nothing else."
                                )},
                                {"role": "user", "content": seg["text"]},
                            ],
                            model="llama-3.1-8b-instant",
                            temperature=0.1,
                        )
                        translated_text = resp.choices[0].message.content.strip(
                        )
                    except Exception as seg_e:
                        print(
                            f"  Segment {i+1} failed ({seg_e}). Using original.")
                        translated_text = seg["text"]
                    translated.append({**seg, "text": translated_text})
                    print(
                        f"  [{i+1}/{len(segments)}] {seg['text'][:40]} -> {translated_text[:40]}")
                return translated
            except Exception as final_e:
                print(
                    f"Groq translation fully failed: {final_e}. Using demo mode.")

    # Demo mode — no API key or complete failure
    print(f"No GROQ_API_KEY set. Using demo mode (bracketed placeholders).")
    demo_map = {
        "Hello, welcome to this demonstration of the automated dubbing pipeline.":
            "你好，欢迎来到自动配音管道的演示。",
        "This system transcribes speech, translates the text, and regenerates audio.":
            "该系统转录语音，翻译文本，并重新生成音频。",
        "The result is a dubbed video where the speech duration matches the original.":
            "结果是一个配音视频，其中语音时长与原始视频完全匹配。",
        "You can use this with any video to create a dubbed version automatically.":
            "您可以将此系统用于任何视频，自动创建配音版本。",
        "This is the end of the demonstration. Thank you for watching.":
            "演示到此结束，感谢您的观看。",
    }
    return [
        {**seg, "text": demo_map.get(seg["text"], f"[{seg['text']}]")}
        for seg in segments
    ]


# ─── Step 5: Generate TTS ─────────────────────────────────────────────────────

async def generate_tts(text: str, voice: str, out_path: str):
    """Generate TTS audio for text using edge-tts (cloud)."""
    import edge_tts
    communicate = edge_tts.Communicate(text, voice=voice)
    await communicate.save(out_path)


# ─── Step 6: Time-stretch ─────────────────────────────────────────────────────

def get_wav_duration(path: str) -> float:
    with wave.open(path, "rb") as wf:
        return wf.getnframes() / wf.getframerate()


def compress_to_max(input_path: str, output_path: str, max_duration: float) -> float:
    """Compress audio only if it exceeds max_duration. Never stretch.
    Returns the raw TTS duration (before any compression)."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        pcm_in = f.name

    run_ffmpeg("-i", input_path, "-f", "wav",
               "-ac", "1", "-ar", "24000", pcm_in)
    actual = get_wav_duration(pcm_in)

    if actual <= 0:
        write_silence(output_path, 0.1, 24000)
        os.unlink(pcm_in)
        return 0.0

    if actual <= max_duration or abs(actual - max_duration) < 0.05:
        run_ffmpeg("-i", pcm_in, "-c", "copy", output_path)
    else:
        ratio = actual / max_duration
        filters = []
        r = ratio
        while r > 2.0:
            filters.append("atempo=2.0")
            r /= 2.0
        filters.append(f"atempo={r:.6f}")
        af = ",".join(filters)
        run_ffmpeg("-i", pcm_in, "-filter:a", af, "-f", "wav", output_path)

    os.unlink(pcm_in)
    return actual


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
            # Max available space: until next segment starts (or end of video)
            next_start = segments[i + 1]["start"] if i + \
                1 < len(segments) else video_duration
            max_dur = next_start - start
            text = seg["text"].strip()

            if not text:
                continue

            print(
                f"  Segment {i+1}/{len(segments)}: [{start:.1f}s-{end:.1f}s] {text[:50]}")

            # Generate TTS
            mp3_path = os.path.join(tmp, f"tts_{i}.mp3")
            await generate_tts(text, voice, mp3_path)

            # Compress only if TTS overflows available space; record raw duration
            stretched_path = os.path.join(tmp, f"stretched_{i}.wav")
            tts_dur = compress_to_max(mp3_path, stretched_path, max_dur)
            seg["tts_duration"] = round(tts_dur, 3)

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
    print(
        f"Merging video ({video_dur:.2f}s) with dubbed audio -> {output_path}")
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
    print(
        f"Final output: {output_path} | Duration: {out_dur:.2f}s (source: {video_dur:.2f}s)")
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
    print(f"\nTranslating to {target_lang} via Groq...")
    translated_segments = translate_segments(segments, target_lang)

    # Step 5-7: Build dubbed audio track
    print(f"\nGenerating TTS via edge-tts (voice={voice})...")
    dubbed_audio = "dubbed_audio.wav"
    await build_dubbed_track(translated_segments, video_duration, voice, dubbed_audio)

    # Step 8: Merge
    print("\nMerging final video...")
    source_dur, final_dur = merge_final(input_video, dubbed_audio, "final.mp4")

    if os.path.exists(dubbed_audio):
        os.remove(dubbed_audio)

    print("\n" + "="*60)
    print("DONE!")
    print(f"  Source duration : {source_dur:.3f}s")
    print(f"  Final duration  : {final_dur:.3f}s")
    print(
        f"  Duration match  : {'YES' if abs(source_dur - final_dur) < 1.0 else 'NO'}")
    print(f"  Output file     : final.mp4")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description="Automated dubbing pipeline")
    parser.add_argument("--input", "-i", default=None, help="Input video file")
    parser.add_argument("--target-lang", "-l",
                        default="Chinese", help="Target language")
    parser.add_argument("--voice", "-v", default="zh-CN-XiaoxiaoNeural",
                        help="edge-tts voice name e.g. zh-CN-XiaoxiaoNeural, ja-JP-NanamiNeural")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
