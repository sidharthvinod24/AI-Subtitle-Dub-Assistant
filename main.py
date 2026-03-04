"""
Entry point for the FastAPI backend.

Subtitle processors (subtitle.py):
  - LocalSubtitleProcessor  : Faster Whisper + Qwen3-4B via llama-cpp  — fully offline
  - GroqSubtitleProcessor   : Groq Whisper API + llama-3.1-8b-instant  — cloud

RAG processors (ragmodel.py):
  - LocalRAGProcessor  : Qwen3-Embedding-0.6B + Qwen3-4B via llama-cpp — fully offline
  - CloudRAGProcessor  : Gemini Embedding API + Groq llama-3.1-8b-instant — cloud

Toggle use_local per request to switch between local and cloud for both pipelines.
  Local  — slower, private, requires a beefy GPU.
  Cloud  — faster, less private, works on any machine.
"""

import traceback
import sys
import os
import json
import glob
import threading
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from subtitle import LocalSubtitleProcessor, GroqSubtitleProcessor
from ragmodel import LocalRAGProcessor, CloudRAGProcessor, BaseRAGProcessor
from dub_pipeline import (
    translate_segments, build_dubbed_track, merge_final, get_duration,
    create_test_video, extract_audio
)

load_dotenv()
sys.stdout.reconfigure(encoding='utf-8')

try:
    import uvicorn
except Exception as e:
    traceback.print_exc()
    input("Press Enter to exit...")

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="AI Subtitle & RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

#  Global state
state = {
    "status": "idle",       # idle | downloading | transcribing | burning | done | error
    "message": "",
    "base_name": None,
    "rag_processor": None,  # LocalRAGProcessor or CloudRAGProcessor instance
    "use_local": False,     # remembered so /restore uses the same processor type
}

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Dub state (separate from subtitle pipeline state)
dub_state = {
    "status": "idle",   # idle | dubbing | done | error
    "message": "",
    "output": None,     # path to final.mp4
}

video_opts = {
    "format": "bestvideo+bestaudio/best",
    "outtmpl": "VIDEOS/%(title)s.%(ext)s",
    "restrictfilenames": True,
    "merge_output_format": "mp4",
}


# Pydantic models

class YouTubeRequest(BaseModel):
    url: str
    style: str = "aesthetic"
    desired_language: str = "en"
    subtitle_encoding: str = "soft"
    use_local: bool = False


class QuestionRequest(BaseModel):
    question: str


class DubRequest(BaseModel):
    target_language: str = "Chinese"
    voice: str = "zh-CN-XiaoxiaoNeural"


class StatusResponse(BaseModel):
    status: str
    message: str
    base_name: Optional[str] = None


# Pipeline

def run_pipeline(
    url: str,
    mode: str,
    style: str,
    desired_language: str,
    subtitle_encoding: str = "soft",
    use_local: bool = False,
):
    """Runs the full subtitle + RAG pipeline in a background thread."""
    try:
        state.update({
            "status": "downloading",
            "message": "Downloading video...",
            "base_name": None,
            "rag_processor": None,
            "use_local": use_local,
        })

        # Subtitle processor
        if use_local:
            processor = LocalSubtitleProcessor(
                transcription_model_size="large-v3",
                video_opts=video_opts,
                mode=mode,
                url=url,
                desired_language=desired_language,
                transcription_prompt_path="transcription_prompt.md",
                subtitle_encoding=subtitle_encoding,
            )
        else:
            if not GROQ_API_KEY:
                raise EnvironmentError(
                    "GROQ_API_KEY is not set in your .env file.")
            processor = GroqSubtitleProcessor(
                video_opts=video_opts,
                groq_api_key=GROQ_API_KEY,
                mode=mode,
                url=url,
                desired_language=desired_language,
                transcription_prompt_path="transcription_prompt.md",
                subtitle_encoding=subtitle_encoding,
            )

        #  Transcribe
        state["status"] = "transcribing"
        state["message"] = "Transcribing audio... this may take a few minutes."

        wav_files = glob.glob("AUDIO/*.wav")
        if not wav_files:
            raise FileNotFoundError(
                "No WAV files found in AUDIO/ after download.")
        target_file = os.path.basename(max(wav_files, key=os.path.getmtime))

        srt_results, base_name = processor.transcribe_audio(
            target_file=target_file)
        state["base_name"] = base_name

        #  Burn subtitles
        state["status"] = "burning"
        state["message"] = "Burning subtitles into video..."

        for audio_file, srt_path in srt_results.items():
            video_path = f"VIDEOS/{base_name}.mp4"
            audio_path = f"AUDIO/{base_name}.wav"
            output_path = f"VIDEOS/{base_name}_subtitled.mp4"

            if os.path.exists(video_path) and os.path.exists(srt_path):
                processor.add_subtitles_to_video(
                    video_path=video_path,
                    audio_path=audio_path,
                    srt_path=srt_path,
                    output_path=output_path,
                    style=style,
                )

        #  RAG index
        state["message"] = "Building RAG index..."
        json_path = f"TRANSCRIPTION/{base_name}.json"

        if os.path.exists(json_path):
            rag = LocalRAGProcessor(json_path=json_path) if use_local \
                else CloudRAGProcessor(json_path=json_path)
            rag.build()
            state["rag_processor"] = rag

        state["status"] = "done"
        state["message"] = "Processing complete!"

    except Exception as e:
        state["status"] = "error"
        state["message"] = str(e)
        traceback.print_exc()


#  Routes
@app.get("/status", response_model=StatusResponse)
def get_status():
    return StatusResponse(
        status=state["status"],
        message=state["message"],
        base_name=state["base_name"],
    )


@app.post("/process/youtube")
def process_youtube(req: YouTubeRequest):
    if state["status"] in ("downloading", "transcribing", "burning"):
        raise HTTPException(
            status_code=409, detail="Already processing a video.")

    state.update({"status": "idle", "message": "",
                 "base_name": None, "rag_processor": None})

    threading.Thread(
        target=run_pipeline,
        args=(req.url, "youtube", req.style, req.desired_language,
              req.subtitle_encoding, req.use_local),
        daemon=True,
    ).start()
    return {"message": "Processing started."}


@app.post("/process/local")
async def process_local(
    file: UploadFile = File(...),
    style: str = Form("aesthetic"),
    desired_language: str = Form("en"),
    subtitle_encoding: str = Form("soft"),
    use_local: bool = Form(False),
):
    if state["status"] in ("downloading", "transcribing", "burning"):
        raise HTTPException(
            status_code=409, detail="Already processing a video.")

    upload_path = f"VIDEOS/{file.filename}"
    with open(upload_path, "wb") as f:
        f.write(await file.read())

    state.update({"status": "idle", "message": "",
                 "base_name": None, "rag_processor": None})

    threading.Thread(
        target=run_pipeline,
        args=(upload_path, "local", style, desired_language,
              subtitle_encoding, use_local),
        daemon=True,
    ).start()
    return {"message": "Processing started."}


@app.get("/download/video")
def download_video():
    base_name = state.get("base_name")
    if not base_name:
        raise HTTPException(status_code=404, detail="No video processed yet.")

    path = f"VIDEOS/{base_name}_subtitled.mp4"
    if not os.path.exists(path):
        path = f"VIDEOS/{base_name}.mp4"
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Video file not found.")

    return FileResponse(path, media_type="video/mp4", filename=f"{base_name}_subtitled.mp4")


@app.get("/download/srt")
def download_srt():
    base_name = state.get("base_name")
    if not base_name:
        raise HTTPException(status_code=404, detail="No video processed yet.")

    for suffix in ("_translated.srt"):
        path = f"TRANSCRIPTION/{base_name}{suffix}"
        if os.path.exists(path):
            return FileResponse(path, media_type="text/plain", filename=f"{base_name}.srt")

    raise HTTPException(status_code=404, detail="SRT file not found.")


@app.post("/ask")
def ask_question(req: QuestionRequest):
    rag: BaseRAGProcessor = state.get("rag_processor")
    if rag is None or rag.index is None:
        raise HTTPException(
            status_code=400, detail="RAG index not ready. Process a video first.")
    return {"answer": rag.ask(req.question)}


@app.get("/transcript")
def get_transcript():
    base_name = state.get("base_name")
    if not base_name:
        raise HTTPException(status_code=404, detail="No transcript available.")

    path = f"TRANSCRIPTION/{base_name}.json"
    if not os.path.exists(path):
        raise HTTPException(
            status_code=404, detail="Transcript file not found.")

    with open(path) as f:
        return json.load(f)


@app.get("/restore")
def restore_state():
    """Called on page load — rebuilds RAG from the most recent transcript if one exists."""
    json_files = list(Path("TRANSCRIPTION").glob("*.json"))
    if not json_files:
        return {"restored": False}

    latest = max(json_files, key=lambda f: f.stat().st_mtime)
    base_name = latest.stem
    use_local = state.get("use_local", False)

    rag = LocalRAGProcessor(json_path=str(latest)) if use_local \
        else CloudRAGProcessor(json_path=str(latest))
    rag.build()

    state.update({
        "rag_processor": rag,
        "base_name": base_name,
        "status": "done",
        "message": "Processing complete!",
    })
    return {"restored": True, "base_name": base_name}


# ── Dubbing pipeline ──────────────────────────────────────────────────────────

def _run_dub(video_path: str, segments: list, target_language: str, voice: str):
    import asyncio
    try:
        dub_state.update({"status": "dubbing", "message": "Translating segments...", "output": None})
        translated = translate_segments(segments, target_language)

        dub_state["message"] = "Generating TTS and building dubbed audio..."
        video_duration = get_duration(video_path)
        dubbed_wav = "dubbed_audio.wav"
        asyncio.run(build_dubbed_track(translated, video_duration, voice, dubbed_wav))

        dub_state["message"] = "Merging final video..."
        out_path = "final.mp4"
        merge_final(video_path, dubbed_wav, out_path)

        if os.path.exists(dubbed_wav):
            os.remove(dubbed_wav)

        dub_state.update({"status": "done", "message": "Dubbing complete!", "output": out_path})
    except Exception as e:
        dub_state.update({"status": "error", "message": str(e), "output": None})
        traceback.print_exc()


@app.post("/dub")
def dub_video(req: DubRequest):
    if dub_state["status"] == "dubbing":
        raise HTTPException(status_code=409, detail="Dubbing already in progress.")

    # Resolve source video and segments
    base_name = state.get("base_name")
    if base_name:
        video_path = f"VIDEOS/{base_name}.mp4"
        json_path = f"TRANSCRIPTION/{base_name}.json"
        if not os.path.exists(video_path):
            raise HTTPException(status_code=404, detail="Source video not found.")
        with open(json_path) as f:
            data = json.load(f)
        segments = [{"start": s["start"], "end": s["end"], "text": s["text"]}
                    for s in data.get("segments", [])]
    else:
        raise HTTPException(status_code=400, detail="Process a video first to get a transcript.")

    dub_state.update({"status": "dubbing", "message": "Starting...", "output": None})
    threading.Thread(
        target=_run_dub,
        args=(video_path, segments, req.target_language, req.voice),
        daemon=True,
    ).start()
    return {"message": "Dubbing started."}


@app.get("/dub/status")
def get_dub_status():
    return dub_state


@app.get("/download/dubbed")
def download_dubbed():
    out = dub_state.get("output")
    if not out or not os.path.exists(out):
        raise HTTPException(status_code=404, detail="Dubbed video not ready.")
    return FileResponse(out, media_type="video/mp4", filename="final.mp4")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
