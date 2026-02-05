import os
from faster_whisper import WhisperModel
import yt_dlp
import ffmpeg
from typing import Literal
import time
import math
import json


class Setup:
    def __init__(self, model_size: str, audio_opts: dict, video_opts: dict, mode: Literal['youtube', 'local'] = None, url: str = None):
        self.model_size = model_size
        self.audio_opts = audio_opts
        self.video_opts = video_opts
        self.mode = mode
        self.url = url
        self.setup_folders()
        self.download_content()

    def load_model(self):
        try:
            model = WhisperModel(
                self.model_size, device="cuda", compute_type="float16")
            print(
                f"Available GPU detected. Loaded {self.model_size} model on GPU.")
            return model
        except Exception as e:
            model = WhisperModel(
                self.model_size, device="cpu", compute_type="int8") # Change to int8 if float16 not supported
            print(
                f"No GPU detected or error occurred: {e}. Loaded {self.model_size} model on CPU.")
            return model

    def load_prompt_template(self, template_path: str) -> str:
        try:
            with open(f"{template_path}", 'r') as file:
                template = file.read()
                print(f"Loaded prompt template from {template_path}")
                return template
        except FileNotFoundError:
            print(f"Prompt template file not found at {template_path}.")
            return ""

    def setup_folders(self):
        folders = ['VIDEOS', 'AUDIO', 'TRANSCRIPTION']
        for folder in folders:
            if not os.path.exists(folder):
                os.makedirs(folder)
                print(f"Created folder: {folder}")
            else:
                print(f"Folder already exists: {folder}")

    def download_content(self):
        if self.mode == 'youtube' and self.url:
            self.download_content_from_url(self.url)
        elif self.mode == 'local' and self.url:
            self.local_videofile_handling(self.url)
        else:
            print("Invalid mode or URL not provided.")

    def download_content_from_url(self, url: str):
        with yt_dlp.YoutubeDL(self.video_opts) as ydl:
            ydl.download([url])
        with yt_dlp.YoutubeDL(self.audio_opts) as ydl:
            ydl.download([url])
        print(
            f"Downloaded content from {url} and saved to respective folders.")

    def local_videofile_handling(self, filepath: str):
        if os.path.exists(filepath):
            print(f"Local video file found: {filepath}")
            base_name = os.path.splitext(os.path.basename(filepath))[0]
            video_output_path = f"VIDEOS/{base_name}.mp4"
            audio_output_path = f"AUDIO/{base_name}.wav"
            (
                ffmpeg
                .input(filepath)
                .output(video_output_path, **{'c:v': 'copy', 'an': None})
                .overwrite_output()
                .run()
            )

            # Extract audio only (wav, 16kHz, mono, s16)
            (
                ffmpeg
                .input(filepath)
                .output(
                    audio_output_path,
                    format='wav',
                    acodec='pcm_s16le',
                    ac=1,
                    ar=16000,
                    af='loudnorm'  # Normalize audio
                )
                .overwrite_output()
                .run()
            )
            print(
                f"Extracted video to {video_output_path} and audio to {audio_output_path}.")
            return video_output_path, audio_output_path
        else:
            print(f"Local video file not found: {filepath}")

    def transcribe_audio(self, model: WhisperModel, prompt_template: str):
        audio_files = [f for f in os.listdir('AUDIO') if f.endswith(".wav")]
        for audio_file in audio_files:
            time_start = time.time()
            segments, info = model.transcribe(
                f"AUDIO/{audio_file}",
                initial_prompt=prompt_template,
                beam_size=5,
                task="transcribe",
                temperature=0.0,
                word_timestamps=True,
                condition_on_previous_text=False,
                vad_filter=True
            )
            time_end = time.time()
            print(
                f"Transcription completed in {time_end - time_start} seconds for {audio_file}")
            print(
                f"Language detected: {info.language} Duration: {info.duration}s")
            dict = {
                "name": os.path.splitext(os.path.basename(audio_file))[0],
                "file_path": f"{os.getcwd()}/AUDIO/{audio_file}",
                "language": info.language,
                "duration": info.duration,
                "language_probability": round(info.language_probability * 100, 2),
                "segments": []
            }
            for segment in segments:
                seg_data = {
                    'seg_id': segment.id,
                    'seek': segment.seek,
                    'start': round(segment.start, 2),
                    'end': round(segment.end, 2),
                    'text': segment.text
                }
                if segment.words:
                    seg_data['words'] = [{
                        'word': word.word,
                        'start': round(word.start, 2),
                        'end': round(word.end, 2),
                        'probability': round(word.probability * 100, 2) if word.probability else None
                    } for word in segment.words]
                dict['segments'].append(seg_data)
            with open(f"TRANSCRIPTION/{os.path.splitext(os.path.basename(audio_file))[0]}.json", 'w', encoding='utf-8') as f:
                json.dump(dict, f, ensure_ascii=False, indent=2)
            print(
                f"Transcription data saved to TRANSCRIPTION/{os.path.splitext(os.path.basename(audio_file))[0]}.json")


def main():
    video_opts = {
        'format': 'bestvideo',
        'outtmpl': f'VIDEOS/%(title)s.%(ext)s',
    }

    audio_opts = {
        'format': 'bestaudio',
        'outtmpl': f'AUDIO/%(title)s.%(ext)s',
        'postprocessors': [
            {
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'wav',
            }
        ],
        'postprocessor_args': [
            '-ar', '16000',
            '-ac', '1',
            '-sample_fmt', 's16',
            '-af', 'loudnorm'
        ],
    }

    setup = Setup(
        model_size="small",
        audio_opts=audio_opts,
        video_opts=video_opts,
        mode="youtube",
        url="https://www.youtube.com/watch?v=D9N7QaIOkG8"


    )
    model = setup.load_model()
    prompt_template = setup.load_prompt_template("transcription_prompt.md")
    setup.transcribe_audio(model, prompt_template)


if __name__ == "__main__":
    main()
