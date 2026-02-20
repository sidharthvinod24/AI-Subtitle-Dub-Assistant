import os
import re
import sys
import time
import json
from typing import Literal
from dotenv import load_dotenv
from faster_whisper import WhisperModel
import yt_dlp
import ffmpeg
from groq import Groq, RateLimitError
from pathlib import Path

load_dotenv()
sys.stdout.reconfigure(encoding='utf-8')

class Setup:
    def __init__(
        self,
        model_size: str,
        video_opts: dict,
        mode: Literal['youtube', 'local'] = None,
        url: str = None,
        groq_api_key: str = None,
        desired_language: str = "en",
        transcription_prompt_path: str = "transcription_prompt.md"
    ):
        self.model_size = model_size
        self.video_opts = video_opts
        self.mode = mode
        self.url = url
        self.groq_api_key = groq_api_key
        self.desired_language = desired_language
        self.transcription_prompt_path = transcription_prompt_path
        self._model = None
        self._translation_client = None
        self.setup_folders()
        self.download_content()

    # -------------------------------------------------------------------------
    # Model loading
    # -------------------------------------------------------------------------

    def get_model(self) -> WhisperModel:
        if self._model is None:
            self._model = self._load_whisper()
        return self._model

    def _load_whisper(self) -> WhisperModel:
        try:
            model = WhisperModel(
                self.model_size, device="cuda", compute_type="float16",
                num_workers=4, cpu_threads=8
            )
            print(f"GPU detected. Loaded {self.model_size} on GPU.")
            return model
        except Exception as e:
            model = WhisperModel(
                self.model_size, device="cpu", compute_type="int8",
                num_workers=4, cpu_threads=8
            )
            print(f"No GPU ({e}). Loaded {self.model_size} on CPU.")
            return model

    def get_translation_client(self) -> Groq:
        if self._translation_client is None:
            self._translation_client = Groq(api_key=self.groq_api_key)
            print("Groq translation client initialised.")
        return self._translation_client

    # -------------------------------------------------------------------------
    # Translation
    # -------------------------------------------------------------------------

    SYSTEM_PROMPT = """You are a subtitle translator. Translate from {source_language} to {target_language}.

STRICT RULES:
- Output ONLY the translated text, nothing else
- No explanations, notes, alternatives, or commentary
- No parentheses with pinyin or romanization
- No translator notes in any language
- No "Note:", "Alternative:", "Translation:" prefixes
- If the source contains foreign words mixed in, translate everything to {target_language}
- Output must be entirely in {target_language} with no words from other languages
- Preserve tone and brevity of subtitle text
- Prioritize natural, conversational phrasing over literal translation"""

    def translate_segment(self, source_language: str, text: str, retries: int = 3) -> str:
        """Translate a single subtitle line."""
        if not re.search(r'\w', text):
            return text

        client = self.get_translation_client()

        for attempt in range(retries):
            try:
                response = client.chat.completions.create(
                    messages=[
                        {
                            "role": "system",
                            "content": self.SYSTEM_PROMPT.format(
                                source_language=source_language,
                                target_language=self.desired_language
                            )
                        },
                        {
                            "role": "user",
                            "content": text
                        }
                    ],
                    model="llama-3.1-8b-instant"
                )
                return response.choices[0].message.content.strip()

            except RateLimitError:
                wait = 2 ** attempt
                print(
                    f"Rate limited. Retrying in {wait}s... (attempt {attempt + 1}/{retries})")
                time.sleep(wait)
            except Exception as e:
                print(f"Translation error: {e}")
                break

        print("Translation failed after retries. Using original text.")
        return text

    # -------------------------------------------------------------------------
    # Setup helpers
    # -------------------------------------------------------------------------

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
        """Remove characters that cause issues with FFmpeg and file systems."""
        name = re.sub(
            r"['\"]", "", name)        # remove apostrophes and quotes
        name = re.sub(r'[^\w\s\-.]', '', name)   # remove special chars
        name = re.sub(r'\s+', '_', name)         # spaces to underscores
        return name.strip()

    def _download_from_url(self, url: str):
        # Only download the video and extract the audio afterwards with FFmpeg to ensure we have the best quality for transcription
        with yt_dlp.YoutubeDL(self.video_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            video_filename = ydl.prepare_filename(info)

        video_path = Path(video_filename)
        base_name = video_path.stem

        print(f"Video downloaded -> {video_filename}")
        print(f"Base name for files: {base_name}")
        audio_path = f"AUDIO/{base_name}.wav"

        ffmpeg.input(video_filename).output(
            audio_path, format='wav', acodec='pcm_s16le', ac=1, ar=16000
        ).overwrite_output().run()
        print(f"Downloaded content from {url}.")

    def local_videofile_handling(self, filepath: str):
        if not os.path.exists(filepath):
            print(f"Local video file not found: {filepath}")
            return None, None

        base_name = self.sanitize_filename(
            os.path.splitext(os.path.basename(filepath))[0])
        video_output_path = f"VIDEOS/{base_name}.mp4"
        audio_output_path = f"AUDIO/{base_name}.wav"

        ffmpeg.input(filepath).output(video_output_path, **
                                      {'c:v': 'copy', 'an': None}).overwrite_output().run()
        ffmpeg.input(filepath).output(
            audio_output_path, format='wav', acodec='pcm_s16le',
            ac=1, ar=16000, af='loudnorm'
        ).overwrite_output().run()

        print(
            f"Extracted video -> {video_output_path} | audio -> {audio_output_path}")
        return video_output_path, audio_output_path

    def load_prompt_template(self, template_path: str) -> str:
        try:
            with open(template_path, 'r') as f:
                template = f.read()
            print(f"Loaded prompt template from {template_path}")
            return template
        except FileNotFoundError:
            print(f"Prompt template not found at {template_path}.")
            return ""

    def format_timestamp(self, seconds: float) -> str:
        millis = int((seconds - int(seconds)) * 1000)
        return time.strftime(f"%H:%M:%S,{millis:03d}", time.gmtime(seconds))

    # -------------------------------------------------------------------------
    # Transcription
    # -------------------------------------------------------------------------

    def transcribe_audio(self, target_file: str = None) -> tuple[dict, str]:
        model = self.get_model()
        prompt_template = self.load_prompt_template(self.transcription_prompt_path)
        
        all_files = [f for f in os.listdir('AUDIO') if f.endswith(".wav")]
        audio_files = [target_file] if target_file else all_files
        
        print(f"Found {len(audio_files)} audio file(s). Starting transcription...")

        results = {}
        base_name = None

        for audio_file in audio_files:
            time_start = time.time()
            base_name = self.sanitize_filename(
                os.path.splitext(os.path.basename(audio_file))[0])

            SRT_FILENAME = f"TRANSCRIPTION/{base_name}.srt"
            SRT_TRANSLATED_FILENAME = f"TRANSCRIPTION/{base_name}_translated.srt"
            JSON_FILENAME = f"TRANSCRIPTION/{base_name}.json"

            # --- Transcribe ---
            t = time.time()
            segments, info = model.transcribe(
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
            segments = list(segments)
            print(f"Transcription completed in {round(time.time() - t, 2)}s.")
            print(
                f"Transcribed {audio_file} | Language: {info.language} | Duration: {info.duration:.1f}s | Segments: {len(segments)}")

            needs_translation = info.language != self.desired_language
            if not needs_translation:
                print(
                    f"Already in desired language ({self.desired_language}). Skipping translation.")

            # --- Translate segments one by one ---
            translated_texts = {}
            if needs_translation:
                all_texts = [s.text.strip() for s in segments]
                print(f"Translating {len(all_texts)} segments...")

                t = time.time()
                for j, text in enumerate(all_texts):
                    translated_texts[j] = self.translate_segment(
                        info.language, text)
                    print(f"  Translated segment {j + 1} / {len(all_texts)}")
                print(
                    f"Translation completed in {round(time.time() - t, 2)}s.")

            # --- Write SRT files ---
            transcription_data = {
                "name": base_name,
                "file_path": f"{os.getcwd()}/AUDIO/{audio_file}",
                "language": info.language,
                "duration": info.duration,
                "language_probability": round(info.language_probability * 100, 2),
                "segments": []
            }

            ctx = open(SRT_TRANSLATED_FILENAME, 'w',
                       encoding='utf-8') if needs_translation else None

            with open(SRT_FILENAME, 'w', encoding='utf-8') as srt_file:
                try:
                    for i, segment in enumerate(segments, start=1):
                        start_time = self.format_timestamp(segment.start)
                        end_time = self.format_timestamp(segment.end)
                        original_text = segment.text.strip()

                        srt_file.write(
                            f"{i}\n{start_time} --> {end_time}\n{original_text}\n\n")

                        if needs_translation and ctx:
                            translated = translated_texts.get(
                                i - 1, original_text)
                            ctx.write(
                                f"{i}\n{start_time} --> {end_time}\n{translated}\n\n")

                        seg_data = {
                            'seg_id': segment.id,
                            'seek':   segment.seek,
                            'start':  round(segment.start, 2),
                            'end':    round(segment.end, 2),
                            'text':   original_text
                        }
                        if segment.words:
                            seg_data['words'] = [{
                                'word':        word.word,
                                'start':       round(word.start, 2),
                                'end':         round(word.end, 2),
                                'probability': round(word.probability * 100, 2) if word.probability else None
                            } for word in segment.words]

                        transcription_data['segments'].append(seg_data)
                finally:
                    if ctx:
                        ctx.close()

            print(f"SRT saved -> {SRT_FILENAME}")
            if needs_translation:
                print(f"Translated SRT saved -> {SRT_TRANSLATED_FILENAME}")

            with open(JSON_FILENAME, 'w', encoding='utf-8') as f:
                json.dump(transcription_data, f, ensure_ascii=False, indent=2)
            print(f"JSON saved -> {JSON_FILENAME}")

            elapsed = round(time.time() - time_start, 2)
            print(f"Finished {audio_file} in {elapsed}s")

            results[audio_file] = SRT_TRANSLATED_FILENAME if needs_translation else SRT_FILENAME

        return results, base_name

    # -------------------------------------------------------------------------
    # Subtitle burning
    # -------------------------------------------------------------------------

    def add_subtitles_to_video(
        self,
        video_path: str,
        audio_path: str,
        srt_path: str,
        output_path: str,
        style: Literal['youtube', 'netflix', 'aesthetic', 'anime']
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

        video = ffmpeg.input(video_path)
        audio = ffmpeg.input(audio_path)

        print(f"VIDEO: {video_path} | AUDIO: {audio_path} | SRT: {srt_path}")
        t = time.time()

        (
            ffmpeg
            .output(
                video.video.filter('subtitles', srt_path,
                                   force_style=styles[style]),
                audio.audio,
                output_path,
                vcodec='libx264',       # was h264_nvenc
                acodec='aac',
                audio_bitrate='192k',
                preset='fast',          # was p1
                crf='23'
            )
            .overwrite_output()
            .run()
        )
        print(f"Video with subtitles saved -> {output_path}")
        print(f"Subtitle burning completed in {round(time.time() - t, 2)}s.")

# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------


def main():
    GROQ_API_KEY = os.getenv('GROQ_API_KEY')

    video_opts = {
        'format': 'bestvideo+bestaudio/best',
        'outtmpl': 'VIDEOS/%(title)s.%(ext)s',
        'restrictfilenames': True,  # yt-dlp built-in: removes special chars automatically
        'merge_output_format': 'mp4'
    }

    setup = Setup(
        model_size="large-v3",
        video_opts=video_opts,
        mode="youtube",
        groq_api_key=GROQ_API_KEY,
        desired_language="en",
        transcription_prompt_path="transcription_prompt.md",
        url="https://www.youtube.com/watch?v=_K-L9uhsBLM"
        # url="./transformer.mp4"
        # url="https://www.youtube.com/watch?v=JMHRcpV089I"
    )

    srt_results, base_name = setup.transcribe_audio()

    for audio_file, srt_path in srt_results.items():
        print(f"Generated SRT for {audio_file}: {srt_path}")
        print("CWD:", os.getcwd())
        print("Video exists:", os.path.exists(f"VIDEOS/{base_name}.mp4"))
        print("Audio exists:", os.path.exists(f"AUDIO/{base_name}.wav"))
        print("SRT exists:", os.path.exists(srt_path))
        setup.add_subtitles_to_video(
            video_path=f"VIDEOS/{base_name}.mp4",
            audio_path=f"AUDIO/{base_name}.wav",
            srt_path=srt_path,
            output_path=f"VIDEOS/{base_name}_subtitled.mp4",
            style="aesthetic"
        )


if __name__ == "__main__":
    main()
