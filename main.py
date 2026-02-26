import traceback
from groq import Groq
from ragmodel import load_segments, build_index, ask
from main import Setup
from dotenv import load_dotenv
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
import sys
import os
import json
import asyncio
import glob
import threading
from pathlib import Path
from typing import Optional

sys.stdout.reconfigure(encoding='utf-8')


load_dotenv()

# ── Import your existing modules ──────────────────────────────────────────────
# ragmodel.py functions (copy them or import directly)

try:
    import uvicorn
except Exception as e:
    traceback.print_exc()
    input("Press Enter to exit...")

app = FastAPI(title="AI Subtitle & RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173",
                   "http://localhost:3000"],  # React dev servers
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global state (simple in-memory, good enough for single-user local app) ────
state = {
    "status": "idle",          # idle | downloading | transcribing | burning | done | error
    "message": "",
    "base_name": None,
    "rag_index": None,
    "rag_chunks": None,
}

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
groq_client = Groq(api_key=GROQ_API_KEY)

video_opts = {
    'format': 'bestvideo+bestaudio/best',
    'outtmpl': 'VIDEOS/%(title)s.%(ext)s',
    'restrictfilenames': True,
    'merge_output_format': 'mp4'
}


# ── Pydantic models ───────────────────────────────────────────────────────────

class YouTubeRequest(BaseModel):
    url: str
    style: str = "aesthetic"
    desired_language: str = "en"


class QuestionRequest(BaseModel):
    question: str


class StatusResponse(BaseModel):
    status: str
    message: str
    base_name: Optional[str] = None


# ── Background processing ─────────────────────────────────────────────────────

def run_pipeline(url: str, mode: str, style: str, desired_language: str):
    """Runs the full pipeline in a background thread."""
    try:
        state.update({
            "status": "downloading",
            "message": "Downloading video...",
            "base_name": None,
            "rag_index": None,
            "rag_chunks": None
        })

        setup = Setup(
            model_size="large-v3",
            video_opts=video_opts,
            mode=mode,
            url=url,
            groq_api_key=GROQ_API_KEY,
            desired_language=desired_language,
            transcription_prompt_path="transcription_prompt.md"
        )

        state["status"] = "transcribing"
        state["message"] = "Transcribing audio... this may take a few minutes."

        wav_files = glob.glob("AUDIO/*.wav")
        # most recently created
        latest_wav = max(wav_files, key=os.path.getmtime)
        target_file = os.path.basename(latest_wav)

        srt_results, base_name = setup.transcribe_audio(
            target_file=target_file)
        state["base_name"] = base_name

        state["status"] = "burning"
        state["message"] = "Burning subtitles into video..."

        for audio_file, srt_path in srt_results.items():
            video_path = f"VIDEOS/{base_name}.mp4"
            audio_path = f"AUDIO/{base_name}.wav"
            output_path = f"VIDEOS/{base_name}_subtitled.mp4"

            if os.path.exists(video_path) and os.path.exists(srt_path):
                setup.add_subtitles_to_video(
                    video_path=video_path,
                    audio_path=audio_path,
                    srt_path=srt_path,
                    output_path=output_path,
                    style=style
                )

        # Build RAG index
        state["message"] = "Building RAG index..."
        json_path = f"TRANSCRIPTION/{base_name}.json"
        if os.path.exists(json_path):
            chunks = load_segments(json_path, chunk_size=5)
            index, _ = build_index(chunks)
            state["rag_index"] = index
            state["rag_chunks"] = chunks

        state["status"] = "done"
        state["message"] = "Processing complete!"

    except Exception as e:
        state["status"] = "error"
        state["message"] = str(e)
        print(f"Pipeline error: {e}")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/status", response_model=StatusResponse)
def get_status():
    return StatusResponse(
        status=state["status"],
        message=state["message"],
        base_name=state["base_name"]
    )


@app.post("/process/youtube")
def process_youtube(req: YouTubeRequest):
    if state["status"] in ("downloading", "transcribing", "burning"):
        raise HTTPException(
            status_code=409, detail="Already processing a video.")

    # Reset state
    state.update({"status": "idle", "message": "", "base_name": None,
                  "rag_index": None, "rag_chunks": None})

    thread = threading.Thread(
        target=run_pipeline,
        args=(req.url, "youtube", req.style, req.desired_language),
        daemon=True
    )
    thread.start()
    return {"message": "Processing started."}


@app.post("/process/local")
async def process_local(
    file: UploadFile = File(...),
    style: str = Form("aesthetic"),
    desired_language: str = Form("en")
):
    if state["status"] in ("downloading", "transcribing", "burning"):
        raise HTTPException(
            status_code=409, detail="Already processing a video.")

    # Save uploaded file temporarily
    upload_path = f"VIDEOS/{file.filename}"
    with open(upload_path, "wb") as f:
        content = await file.read()
        f.write(content)

    state.update({"status": "idle", "message": "", "base_name": None,
                  "rag_index": None, "rag_chunks": None})

    thread = threading.Thread(
        target=run_pipeline,
        args=(upload_path, "local", style, desired_language),
        daemon=True
    )
    thread.start()
    return {"message": "Processing started."}


@app.get("/download/video")
def download_video():
    base_name = state.get("base_name")
    if not base_name:
        raise HTTPException(status_code=404, detail="No video processed yet.")

    path = f"VIDEOS/{base_name}_subtitled.mp4"
    if not os.path.exists(path):
        # Fall back to original if subtitled doesn't exist
        path = f"VIDEOS/{base_name}.mp4"
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Video file not found.")

    return FileResponse(path, media_type="video/mp4", filename=f"{base_name}_subtitled.mp4")


@app.get("/download/srt")
def download_srt():
    base_name = state.get("base_name")
    if not base_name:
        raise HTTPException(status_code=404, detail="No video processed yet.")

    # Prefer translated SRT, fall back to original
    for suffix in ("_translated.srt", ".srt"):
        path = f"TRANSCRIPTION/{base_name}{suffix}"
        if os.path.exists(path):
            return FileResponse(path, media_type="text/plain", filename=f"{base_name}.srt")

    raise HTTPException(status_code=404, detail="SRT file not found.")


@app.post("/ask")
def ask_question(req: QuestionRequest):
    if state["rag_index"] is None or state["rag_chunks"] is None:
        raise HTTPException(
            status_code=400, detail="RAG index not ready. Process a video first.")

    answer = ask(req.question, state["rag_index"],
                 state["rag_chunks"], groq_client)
    return {"answer": answer}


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
        data = json.load(f)
    return data


@app.get("/restore")
def restore_state():
    """Called on page load to check if a processed video already exists."""
    transcription_folder = Path("TRANSCRIPTION")
    json_files = list(transcription_folder.glob("*.json"))

    if not json_files:
        return {"restored": False}

    # Pick the most recently modified JSON
    latest = max(json_files, key=lambda f: f.stat().st_mtime)
    base_name = latest.stem

    # Rebuild RAG index
    chunks = load_segments(str(latest), chunk_size=5)
    index, _ = build_index(chunks)
    state["rag_index"] = index
    state["rag_chunks"] = chunks
    state["base_name"] = base_name
    state["status"] = "done"
    state["message"] = "Processing complete!"

    return {"restored": True, "base_name": base_name}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
