"""
Subtitle generation module — transcription, translation, and subtitle burning.

Two processor options:
  - LocalSubtitleProcessor  : Faster Whisper (transcription) + Qwen3-4B via llama-cpp (translation) — fully offline
  - GroqSubtitleProcessor   : Groq Whisper API (transcription) + Groq llama-3.3-70b-versatile (translation) — cloud

Usage:
    processor = LocalSubtitleProcessor(...)   # or GroqSubtitleProcessor(...)
    results, base_name = processor.transcribe_audio()
    processor.add_subtitles_to_video(...)

GPU install for llama-cpp-python (Windows):
    $env:CMAKE_ARGS="-DGGML_CUDA=ON" # If you have an NVIDIA GPU and CUDA installed
    pip install llama-cpp-python --force-reinstall --no-cache-dir
    
For the subtitle burning, There is the option between hard subtitles (burned into the video) or soft subtitles (embedded seperately)
The important caveat is that hard subtitles takes time since it needs to re-encode the video, thus we recommend using soft subtitles for 
longer videos and use hard subtitles for shorter videos or when you want to share the video on platforms that don't support soft subtitles.
"""
import os
import re
import sys
import time
import json
from abc import ABC, abstractmethod
from typing import Literal
from pathlib import Path

from dotenv import load_dotenv
import ffmpeg
import yt_dlp
import subprocess

load_dotenv()
sys.stdout.reconfigure(encoding='utf-8')

# =============================================================================
# Base class — all shared logic
# =============================================================================


class BaseSubtitleProcessor(ABC):
    def __init__(
        self,
        video_opts: dict,
        mode: Literal['youtube', 'local'] = None,
        url: str = None,
        desired_language: str = "en",
        transcription_prompt_path: str = "transcription_prompt.md",
        subtitle_encoding: str = None
    ):
        self.video_opts = video_opts
        self.mode = mode
        self.url = url
        self.desired_language = desired_language
        self.transcription_prompt_path = transcription_prompt_path
        self.setup_folders()
        self.download_content()
        self.subtitle_encoding = subtitle_encoding

    # -------------------------------------------------------------------------
    # Abstract methods — subclasses must implement these
    # -------------------------------------------------------------------------

    @abstractmethod
    def transcribe_audio(self, target_file: str = None) -> tuple[dict, str]:
        """Transcribe audio file(s) and return SRT results."""
        ...

    @abstractmethod
    def translate_segment(self, source_language: str, text: str, retries: int = 3) -> str:
        """Translate a single subtitle segment."""
        ...

    # -------------------------------------------------------------------------
    # Shared helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def normalize_language_code(language: str) -> str:
        """Normalize language names/codes to a canonical 2-letter code."""
        if not language:
            return ""

        s = str(language).strip().lower().replace("_", "-")

        # Region codes: en-us -> en, zh-cn -> zh
        if "-" in s:
            s = s.split("-", 1)[0]

        if len(s) == 2 and s.isalpha():
            return s

        mapping = {
            "english": "en",
            "spanish": "es",
            "french": "fr",
            "german": "de",
            "japanese": "ja",
            "chinese": "zh",
            "korean": "ko",
            "arabic": "ar",
            "hindi": "hi",
            "italian": "it",
            "portuguese": "pt",
            "brazilian portuguese": "pt",
        }
        return mapping.get(s, s[:2])

    def detect_gpu_encoder(self):
        encoders = {
            'h264_nvenc': 'NVIDIA',
            'h264_amf':   'AMD',
            'h264_qsv':   'Intel',
            'h264_videotoolbox': 'Apple'
        }

        result = subprocess.run(['ffmpeg', '-encoders'],
                                capture_output=True, text=True)
        if result.returncode == 0:
            for encoder, gpu in encoders.items():
                if encoder in result.stdout:
                    print(f"Detected GPU encoder: {encoder} ({gpu})")
                    return encoder
        print("No GPU encoder detected.")
        return "libx264"  # Fallback to CPU encoding

    def setup_folders(self):
        for folder in ['VIDEOS', 'AUDIO', 'TRANSCRIPTION']:
            os.makedirs(folder, exist_ok=True)
            print(f"Folder ready: {folder}")

    def download_content(self):
        if self.mode == 'youtube' and self.url:
            self._download_from_url(self.url)
        elif self.mode == 'local' and self.url:
            self.local_videofile_handling(self.url)
        else:
            print("Invalid mode or URL not provided.")

    def sanitize_filename(self, name: str) -> str:
        name = re.sub(r"['\"]", "", name)
        name = re.sub(r'[^\w\s\-.]', '', name)
        name = re.sub(r'\s+', '_', name)
        return name.strip()

    def format_timestamp(self, seconds: float) -> str:
        millis = int((seconds - int(seconds)) * 1000)
        return time.strftime(f"%H:%M:%S,{millis:03d}", time.gmtime(seconds))

    def load_prompt_template(self, template_path: str) -> str:
        try:
            with open(template_path, 'r') as f:
                return f.read()
        except FileNotFoundError:
            print(f"Prompt template not found at {template_path}.")
            return ""

    def _download_from_url(self, url: str):
        with yt_dlp.YoutubeDL(self.video_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            video_filename = ydl.prepare_filename(info)

        base_name = Path(video_filename).stem
        audio_path = f"AUDIO/{base_name}.wav"

        ffmpeg.input(video_filename).output(
            audio_path, format='wav', acodec='pcm_s16le', ac=1, ar=16000
        ).overwrite_output().run()
        print(f"Downloaded and extracted audio -> {audio_path}")

    def local_videofile_handling(self, filepath: str):
        if not os.path.exists(filepath):
            print(f"Local video file not found: {filepath}")
            return None, None

        base_name = self.sanitize_filename(
            os.path.splitext(os.path.basename(filepath))[0])
        video_output_path = f"VIDEOS/{base_name}.mp4"
        audio_output_path = f"AUDIO/{base_name}.wav"

        ffmpeg.input(filepath).output(
            video_output_path, **{'c:v': 'copy', 'an': None}
        ).overwrite_output().run()

        ffmpeg.input(filepath).output(
            audio_output_path, format='wav', acodec='pcm_s16le',
            ac=1, ar=16000, af='loudnorm'
        ).overwrite_output().run()

        print(
            f"Extracted video -> {video_output_path} | audio -> {audio_output_path}")
        return video_output_path, audio_output_path

    def _write_srt_files(
        self,
        segments: list,
        base_name: str,
        needs_translation: bool,
        translated_texts: dict,
        source_language: str,
        source_duration: float,
        source_language_probability: float,
        audio_file: str,
    ) -> tuple[str, str]:
        SRT_FILENAME = f"TRANSCRIPTION/{base_name}.srt"
        SRT_TRANSLATED_FILENAME = f"TRANSCRIPTION/{base_name}_translated.srt"
        JSON_FILENAME = f"TRANSCRIPTION/{base_name}.json"

        transcription_data = {
            "name": base_name,
            "file_path": f"{os.getcwd()}/AUDIO/{audio_file}",
            "language": source_language,
            "duration": source_duration,
            "language_probability": round(source_language_probability * 100, 2),
            "segments": []
        }

        ctx = open(SRT_TRANSLATED_FILENAME, 'w',
                   encoding='utf-8') if needs_translation else None

        with open(SRT_FILENAME, 'w', encoding='utf-8') as srt_file:
            try:
                for i, segment in enumerate(segments, start=1):
                    start_time = self.format_timestamp(segment['start'])
                    end_time = self.format_timestamp(segment['end'])
                    original_text = segment['text'].strip()

                    srt_file.write(
                        f"{i}\n{start_time} --> {end_time}\n{original_text}\n\n")

                    if needs_translation and ctx:
                        translated = translated_texts.get(i - 1, original_text)
                        ctx.write(
                            f"{i}\n{start_time} --> {end_time}\n{translated}\n\n")

                    seg_data = {
                        'seg_id': segment.get('id'),
                        'seek': segment.get('seek'),
                        'start': round(segment['start'], 2),
                        'end': round(segment['end'], 2),
                        'text': original_text,
                    }
                    if segment.get('words'):
                        seg_data['words'] = [{
                            'word': w.get('word') or w.get('text', ''),
                            'start': round(w['start'], 2),
                            'end': round(w['end'], 2),
                            'probability': round(w['probability'] * 100, 2) if w.get('probability') else None
                        } for w in segment['words']]

                    transcription_data['segments'].append(seg_data)
            finally:
                if ctx:
                    ctx.close()

        with open(JSON_FILENAME, 'w', encoding='utf-8') as f:
            json.dump(transcription_data, f, ensure_ascii=False, indent=2)

        print(f"SRT saved -> {SRT_FILENAME}")
        if needs_translation:
            print(f"Translated SRT saved -> {SRT_TRANSLATED_FILENAME}")
        print(f"JSON saved -> {JSON_FILENAME}")

        return SRT_FILENAME, SRT_TRANSLATED_FILENAME

    def _translate_all_segments(self, segments: list, source_language: str) -> dict:
        all_texts = [s['text'].strip() for s in segments]
        print(f"Translating {len(all_texts)} segments...")
        translated = {}
        t = time.time()
        for j, text in enumerate(all_texts):
            translated[j] = self.translate_segment(source_language, text)
            print(f"  Translated segment {j + 1} / {len(all_texts)}")
        print(f"Translation completed in {round(time.time() - t, 2)}s.")
        return translated

    # -------------------------------------------------------------------------
    # Subtitle burning — shared for both processors
    # -------------------------------------------------------------------------

    def add_subtitles_to_video(
        self,
        video_path: str,
        audio_path: str,
        srt_path: str,
        output_path: str,
        style: Literal['youtube', 'netflix',
                       'aesthetic', 'anime'] = 'youtube'
    ):
        styles = {
            'youtube':   'Fontname=Roboto,OutlineColour=&H40000000,BorderStyle=3',
            'netflix':   'Fontname=Consolas,BackColour=&H80000000,Spacing=0.2,Outline=0,Shadow=0.75',
            'aesthetic': 'PrimaryColour=&H03fcff,Italic=1,Spacing=0.8',
            'anime':     'Fontname=Trebuchet MS',
        }

        if style not in styles:
            print(f"Invalid style. Choose from: {', '.join(styles.keys())}")
            return

        print(f"Burning subtitles | VIDEO: {video_path} | SRT: {srt_path}")
        t = time.time()

        # Auto-detect GPU encoder and set ffmpeg parameters accordingly
        encoder = self.detect_gpu_encoder()
        preset = 'p4' if 'nvenc' in encoder else 'fast'
        extra = {'b:v': '5M'} if encoder != 'libx264' else {'crf': '23'}

        if self.subtitle_encoding == "hard":
            print("Using hard subtitles (burned into the video)")

            (
                ffmpeg
                .output(
                    ffmpeg.input(video_path).video.filter(
                        'subtitles', srt_path, force_style=styles[style]),
                    ffmpeg.input(audio_path).audio,
                    output_path,
                    vcodec=encoder,
                    acodec='aac',
                    audio_bitrate='192k',
                    preset=preset,
                    **extra
                )
                .overwrite_output()
                .run()
            )
        else:
            print("Using soft subtitles (embedded separately)")
            (
                ffmpeg.output(
                    ffmpeg.input(video_path).video,
                    ffmpeg.input(audio_path).audio,
                    ffmpeg.input(srt_path),
                    output_path,
                    **{'c:v': 'copy', 'c:a': 'aac', 'b:a': '192k', 'c:s': 'mov_text'}
                ).overwrite_output().run()
            )

        print(
            f"Video with subtitles saved -> {output_path} ({round(time.time() - t, 2)}s)")


# =============================================================================
# Local processor — Faster Whisper + llama-cpp (Qwen3)
# =============================================================================

class LocalSubtitleProcessor(BaseSubtitleProcessor):
    def __init__(
        self,
        transcription_model_size: str,
        video_opts: dict,
        mode: Literal['youtube', 'local'] = None,
        url: str = None,
        desired_language: str = "en",
        transcription_prompt_path: str = "transcription_prompt.md",
        subtitle_encoding: str = None
    ):
        self.transcription_model_size = transcription_model_size
        self._transcription_model = None
        self._translation_model = None
        self.subtitle_encoding = subtitle_encoding
        super().__init__(video_opts, mode, url, desired_language,
                         transcription_prompt_path, subtitle_encoding)

    # -------------------------------------------------------------------------
    # Whisper (local)
    # -------------------------------------------------------------------------

    def _get_transcription_model(self):
        if self._transcription_model is None:
            from faster_whisper import WhisperModel
            try:
                self._transcription_model = WhisperModel(
                    self.transcription_model_size, device="cuda", compute_type="float16",
                    num_workers=4, cpu_threads=8
                )
                print(
                    f"GPU detected. Loaded Whisper {self.transcription_model_size} on GPU.")
            except Exception as e:
                self._transcription_model = WhisperModel(
                    self.transcription_model_size, device="cpu", compute_type="int8",
                    num_workers=4, cpu_threads=8
                )
                print(
                    f"No GPU ({e}). Loaded Whisper {self.transcription_model_size} on CPU.")
        return self._transcription_model

    # -------------------------------------------------------------------------
    # Qwen3 via llama-cpp (local)
    # -------------------------------------------------------------------------

    def _get_translation_model(self):
        if self._translation_model is None:
            from llama_cpp import Llama
            from huggingface_hub import hf_hub_download

            model_name = "unsloth/Qwen3-4B-Instruct-2507-GGUF"
            cache_base = Path.home() / ".cache" / "huggingface" / "hub"
            snapshot_dir = cache_base / \
                f"models--{model_name.replace('/', '--')}" / "snapshots"

            model_path = None
            if snapshot_dir.exists():
                snapshots = list(snapshot_dir.iterdir())
                if snapshots:
                    gguf_files = list(snapshots[0].glob("*.gguf"))
                    if gguf_files:
                        model_path = str(gguf_files[0])
                        print(f"Model found in cache: {model_path}")

            if not model_path:
                print("Model not found in cache. Downloading from Hugging Face Hub...")
                model_path = hf_hub_download(
                    repo_id=model_name,
                    filename="Qwen3-4B-Instruct-2507-Q4_0.gguf"
                )
                print(f"Model downloaded to: {model_path}")

            self._translation_model = Llama(
                model_path=model_path, n_gpu_layers=-1, seed=42, verbose=False, n_ctx=4096
            )
        return self._translation_model

    # -------------------------------------------------------------------------
    # Translate (local Qwen3)
    # -------------------------------------------------------------------------

    def translate_segment(self, source_language: str, text: str, retries: int = 3) -> str:
        if not re.search(r'\w', text):
            return text

        model = self._get_translation_model()
        system_prompt = (
            f"You are a subtitle translator. Translate from {source_language} to {self.desired_language}.\n\n"
            "STRICT RULES:\n"
            "- Output ONLY the translated text, nothing else\n"
            "- No explanations, notes, alternatives, or commentary\n"
            "- No parentheses with pinyin or romanization\n"
            "- No translator notes in any language\n"
            "- No 'Note:', 'Alternative:', 'Translation:' prefixes\n"
            f"- Output must be entirely in {self.desired_language} with no words from other languages\n"
            "- Preserve tone and brevity of subtitle text\n"
            "- Prioritize natural, conversational phrasing over literal translation"
        )

        for attempt in range(retries):
            try:
                response = model.create_chat_completion(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"{text}"}
                    ],
                    max_tokens=min(100, len(text) * 2),
                    stop=["\n"],
                    repeat_penalty=1.1,
                    temperature=0.0,
                    seed=42
                )
                return response['choices'][0]['message']['content'].strip()
            except Exception as e:
                print(f"Translation error (attempt {attempt + 1}): {e}")

        print("Translation failed after retries. Using original text.")
        return text

    # -------------------------------------------------------------------------
    # Transcribe (local Faster Whisper)
    # -------------------------------------------------------------------------

    def transcribe_audio(self, target_file: str = None) -> tuple[dict, str]:
        model = self._get_transcription_model()
        prompt_template = self.load_prompt_template(
            self.transcription_prompt_path)

        all_files = [f for f in os.listdir('AUDIO') if f.endswith(".wav")]
        audio_files = [target_file] if target_file else all_files
        print(
            f"Found {len(audio_files)} audio file(s). Starting transcription...")

        results = {}
        base_name = None

        for audio_file in audio_files:
            time_start = time.time()
            base_name = self.sanitize_filename(
                os.path.splitext(os.path.basename(audio_file))[0])

            t = time.time()
            raw_segments, info = model.transcribe(
                f"AUDIO/{audio_file}",
                initial_prompt=prompt_template,
                beam_size=5,
                best_of=5,
                task="transcribe",
                temperature=0.0,
                word_timestamps=True,
                condition_on_previous_text=False,
                vad_filter=True
            )
            raw_segments = list(raw_segments)
            print(f"Transcription completed in {round(time.time() - t, 2)}s.")
            print(
                f"Language: {info.language} | Duration: {info.duration:.1f}s | Segments: {len(raw_segments)}")

            # Normalise to dict format for shared _write_srt_files
            segments = [{
                'id': s.id,
                'seek': s.seek,
                'start': s.start,
                'end': s.end,
                'text': s.text,
                'words': [{'word': w.word, 'start': w.start, 'end': w.end, 'probability': w.probability}
                          for w in (s.words or [])]
            } for s in raw_segments]

            source_code = self.normalize_language_code(info.language)
            desired_code = self.normalize_language_code(self.desired_language)
            needs_translation = source_code != desired_code
            if not needs_translation:
                print(
                    f"Already in desired language ({self.desired_language} -> {desired_code}). Skipping translation.")

            translated_texts = self._translate_all_segments(
                segments, info.language) if needs_translation else {}

            srt_path, srt_translated_path = self._write_srt_files(
                segments, base_name, needs_translation, translated_texts,
                info.language, info.duration, info.language_probability, audio_file
            )

            print(
                f"Finished {audio_file} in {round(time.time() - time_start, 2)}s")
            results[audio_file] = srt_translated_path if needs_translation else srt_path

        return results, base_name


# =============================================================================
# Groq processor — Groq Whisper API + Groq llama-3.3-70b-versatile
# =============================================================================

class GroqSubtitleProcessor(BaseSubtitleProcessor):
    def __init__(
        self,
        video_opts: dict,
        groq_api_key: str,
        mode: Literal['youtube', 'local'] = None,
        url: str = None,
        desired_language: str = "en",
        transcription_prompt_path: str = "transcription_prompt.md",
        source_language: str = "en",
        subtitle_encoding: str = None
    ):
        self.groq_api_key = groq_api_key
        self.source_language = source_language
        self.subtitle_encoding = subtitle_encoding
        self._groq_client = None
        super().__init__(video_opts, mode, url, desired_language,
                         transcription_prompt_path, subtitle_encoding)

    def _get_client(self):
        if self._groq_client is None:
            from groq import Groq
            self._groq_client = Groq(api_key=self.groq_api_key)
            print("Groq client initialised.")
        return self._groq_client

    # -------------------------------------------------------------------------
    # Translate (Groq llama-3.3-70b-versatile)
    # -------------------------------------------------------------------------

    def translate_segment(self, source_language: str, text: str, retries: int = 3) -> str:
        if not re.search(r'\w', text):
            return text

        client = self._get_client()
        system_prompt = (
            f"You are a subtitle translator. Translate from {source_language} to {self.desired_language}.\n\n"
            "STRICT RULES:\n"
            "- Output ONLY the translated text, nothing else\n"
            "- No explanations, notes, alternatives, or commentary\n"
            "- No parentheses with pinyin or romanization\n"
            "- No translator notes in any language\n"
            "- No 'Note:', 'Alternative:', 'Translation:' prefixes\n"
            f"- Output must be entirely in {self.desired_language} with no words from other languages\n"
            "- Preserve tone and brevity of subtitle text\n"
            "- Prioritize natural, conversational phrasing over literal translation"
        )

        for attempt in range(retries):
            try:
                from groq import RateLimitError
                response = client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": text}
                    ],
                    model="llama-3.3-70b-versatile"
                )
                return response.choices[0].message.content.strip()
            except Exception as e:
                # Handle rate limiting with exponential backoff
                if 'RateLimitError' in type(e).__name__:
                    wait = 2 ** attempt
                    print(
                        f"Rate limited. Retrying in {wait}s... (attempt {attempt + 1}/{retries})")
                    time.sleep(wait)
                else:
                    print(f"Translation error: {e}")
                    break

        print("Translation failed after retries. Using original text.")
        return text

    # -------------------------------------------------------------------------
    # Transcribe (Groq Whisper API)
    # -------------------------------------------------------------------------

    def transcribe_audio(self, target_file: str = None) -> tuple[dict, str]:
        client = self._get_client()
        prompt_template = self.load_prompt_template(
            self.transcription_prompt_path)

        all_files = [f for f in os.listdir('AUDIO') if f.endswith(".wav")]
        audio_files = [target_file] if target_file else all_files
        print(
            f"Found {len(audio_files)} audio file(s). Starting Groq transcription...")

        results = {}
        base_name = None

        for audio_file in audio_files:
            time_start = time.time()
            base_name = self.sanitize_filename(
                os.path.splitext(os.path.basename(audio_file))[0])

            print(f"Transcribing {audio_file} via Groq Whisper API...")
            t = time.time()

            with open(f"AUDIO/{audio_file}", "rb") as f:
                transcription = client.audio.transcriptions.create(
                    file=f,
                    model="whisper-large-v3",
                    prompt=prompt_template or None,
                    response_format="verbose_json",
                    timestamp_granularities=["word", "segment"],
                    temperature=0.0
                )

            print(f"Transcription completed in {round(time.time() - t, 2)}s.")

            # Normalise Groq response to shared dict format
            raw_segments = transcription.segments or []
            detected_language = getattr(
                transcription, 'language', self.source_language)
            detected_language = detected_language.lower()
            duration = getattr(transcription, 'duration', 0.0)

            segments = [{
                'id': i,
                'seek': None,
                'start': s.get('start', 0),
                'end': s.get('end', 0),
                'text': s.get('text', ''),
                'words': [{'word': w.get('word', ''), 'start': w.get('start', 0),
                           'end': w.get('end', 0), 'probability': None}
                          for w in s.get('words', [])]
            } for i, s in enumerate(raw_segments)]

            print(
                f"Language: {detected_language} | Duration: {duration:.1f}s | Segments: {len(segments)}")

            source_code = self.normalize_language_code(detected_language)
            desired_code = self.normalize_language_code(self.desired_language)
            needs_translation = source_code != desired_code
            print(
                f"Detected language: {detected_language} ({source_code}) | Desired language: {self.desired_language} ({desired_code})")
            if not needs_translation:
                print(
                    f"Already in desired language ({self.desired_language} -> {desired_code}). Skipping translation.")

            translated_texts = self._translate_all_segments(
                segments, detected_language) if needs_translation else {}

            srt_path, srt_translated_path = self._write_srt_files(
                segments, base_name, needs_translation, translated_texts,
                detected_language, duration, 1.0, audio_file
            )

            print(
                f"Finished {audio_file} in {round(time.time() - time_start, 2)}s")
            results[audio_file] = srt_translated_path if needs_translation else srt_path

        return results, base_name


# =============================================================================
# Entry point
# =============================================================================

def main():
    GROQ_API_KEY = os.getenv('GROQ_API_KEY')
    USE_LOCAL = False  # Set to False to use Groq

    video_opts = {
        'format': 'bestvideo+bestaudio/best',
        'outtmpl': 'VIDEOS/%(title)s.%(ext)s',
        'restrictfilenames': True,
        'merge_output_format': 'mp4'
    }

    if USE_LOCAL:
        processor = LocalSubtitleProcessor(
            transcription_model_size="large-v3",
            video_opts=video_opts,
            mode="youtube",
            desired_language="japanese",
            transcription_prompt_path="transcription_prompt.md",
            url="https://www.youtube.com/watch?v=_K-L9uhsBLM",
            subtitle_encoding="hard"
        )
    else:
        processor = GroqSubtitleProcessor(
            video_opts=video_opts,
            groq_api_key=GROQ_API_KEY,
            mode="youtube",
            desired_language="korean",
            transcription_prompt_path="transcription_prompt.md",
            url="https://www.youtube.com/watch?v=9t5m33ccUYA",
            subtitle_encoding="soft"
        )

    srt_results, base_name = processor.transcribe_audio()

    for audio_file, srt_path in srt_results.items():
        print(f"\nGenerated SRT for {audio_file}: {srt_path}")
        print("Video exists:", os.path.exists(f"VIDEOS/{base_name}.mp4"))
        print("Audio exists:", os.path.exists(f"AUDIO/{base_name}.wav"))
        print("SRT exists:  ", os.path.exists(srt_path))

        processor.add_subtitles_to_video(
            video_path=f"VIDEOS/{base_name}.mp4",
            audio_path=f"AUDIO/{base_name}.wav",
            srt_path=srt_path,
            output_path=f"VIDEOS/{base_name}_subtitled.mp4",
            style="aesthetic"
        )


if __name__ == "__main__":
    main()
