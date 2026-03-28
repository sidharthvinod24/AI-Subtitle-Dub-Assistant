"""
Entry point for the FastAPI backend.

Subtitle processors (subtitle.py):
  - LocalSubtitleProcessor  : Faster Whisper + Qwen3-4B via llama-cpp  — fully offline
  - GroqSubtitleProcessor   : Groq Whisper API + llama-3.3-70b-versatile  — cloud

RAG processors (ragmodel.py):
  - LocalRAGProcessor  : Qwen3-Embedding-0.6B + Qwen3-4B via llama-cpp — fully offline
  - CloudRAGProcessor  : Gemini Embedding API + Groq llama-3.3-70b-versatile — cloud

Subtitle evaluation (sub_eval.py):
  GET  /evaluate/subtitle — WER + chrF + timing (auto-run after processing)

RAG evaluation (rag_evaluator.py):
  POST /evaluate/rag  — auto-generates questions, runs LLM-as-judge scoring
  GET  /evaluate/rag  — returns cached report from last run
  Metrics: context_precision, faithfulness, answer_relevance, adversarial_refusal

Dubbing evaluation (dub_eval.py):
  GET  /evaluate/dub — timing + DNSMOS + chrF (auto-run after dubbing)

Dubbing pipeline (dub_pipeline.py):
  - Cloud only : Groq translation (batched) + edge-tts TTS

Toggle use_local per request to switch subtitle & RAG between local and cloud.
  Local  — slower, fully private, no API keys required, needs a GPU for reasonable speed.
  Cloud  — faster, requires GROQ_API_KEY (+ GEMINI_API_KEY for RAG embeddings).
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
from evaluators.rag_evaluator import evaluate_rag
from evaluators.sub_evaluator import evaluate_subtitles
from evaluators.dub_evaluator import evaluate_dubbing
from dub_pipeline import (
    translate_segments, build_dubbed_track,
    merge_final, get_duration,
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
    allow_origins=["http://localhost:5173", "http://localhost:5174", "http://localhost:3000"],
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
    # cached subtitle processor — reused by /dub for its Groq client
    "subtitle_processor": None,
    "use_local": False,     # remembered so /restore uses the same processor type
    "url": None,            # YouTube URL — kept for evaluation reference download
    "source_language": "en",  # detected language from Whisper
    "desired_language": "en",  # user-requested subtitle language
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
    voice: str = "zh-CN-XiaoxiaoNeural"   # edge-tts voice e.g. zh-CN-XiaoxiaoNeural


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
            "subtitle_processor": None,
            "use_local": use_local,
            "url": url if mode == "youtube" else None,
            "desired_language": desired_language,
            "source_language": "en",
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

        # Cache the processor so /dub can reuse its already-initialised Groq client
        state["subtitle_processor"] = processor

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

        #  Subtitle evaluation (runs automatically, errors are non-fatal)
        state["message"] = "Running subtitle evaluation..."
        try:
            # Read detected source language from the JSON transcript
            import json as _json
            src_lang = "en"
            if os.path.exists(json_path):
                with open(json_path, encoding="utf-8") as _f:
                    _td = _json.load(_f)
                src_lang = _td.get("language", "en")
            state["source_language"] = src_lang

            # Resolve Groq client for translation scoring
            _groq_for_eval = None
            _sp = state.get("subtitle_processor")
            if _sp is not None and hasattr(_sp, "_get_client"):
                _groq_for_eval = _sp._get_client()
            elif GROQ_API_KEY:
                from groq import Groq as _Groq
                _groq_for_eval = _Groq(api_key=GROQ_API_KEY)

            _sub_eval_result = evaluate_subtitles(
                base_name=base_name,
                url=state.get("url"),
                source_language=src_lang,
                desired_language=desired_language,
                groq_client=_groq_for_eval,
            )
            _subtitle_eval_cache.update(_sub_eval_result)
            print("Subtitle evaluation complete.")
        except Exception as _e:
            print(f"Subtitle evaluation failed (non-fatal): {_e}")
            traceback.print_exc()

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
                 "base_name": None, "rag_processor": None, "subtitle_processor": None})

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
                 "base_name": None, "rag_processor": None, "subtitle_processor": None})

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

    for suffix in ["_translated.srt", ".srt"]:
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

    with open(path, encoding="utf-8") as f:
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


class EvaluationRequest(BaseModel):
    n_factual: int = 4       # number of factual questions to generate
    n_inferential: int = 3   # number of inferential questions to generate
    n_adversarial: int = 3   # number of adversarial questions to generate


# ── RAG evaluation ────────────────────────────────────────────────────────────

# Stores the most recent evaluation result so it can be re-fetched without re-running
_eval_cache: dict = {}
_subtitle_eval_cache: dict = {}
_dub_eval_cache: dict = {}


@app.post("/evaluate/rag")
def run_rag_evaluation(req: EvaluationRequest):
    """
    Auto-generate questions from the indexed transcript and evaluate the RAG
    pipeline using LLM-as-judge scoring (RAGAS-inspired).

    Metrics returned per question and aggregated:
      - context_precision  : were the retrieved chunks relevant?
      - faithfulness       : is the answer grounded in the retrieved context?
      - answer_relevance   : does the answer address the question?
      - adversarial_refusal: (adversarial only) did the system refuse to hallucinate?

    Runs synchronously — takes ~30–60s depending on question count and Groq latency.
    """
    rag: BaseRAGProcessor = state.get("rag_processor")
    if rag is None or rag.index is None:
        raise HTTPException(
            status_code=400,
            detail="RAG index not ready. Process a video first."
        )

    # Resolve Groq client — reuse from subtitle processor if available,
    # otherwise instantiate a new one from env
    subtitle_processor = state.get("subtitle_processor")
    if subtitle_processor is not None and hasattr(subtitle_processor, '_get_client'):
        groq_client = subtitle_processor._get_client()
    else:
        if not GROQ_API_KEY:
            raise HTTPException(
                status_code=500,
                detail="GROQ_API_KEY not set — required for evaluation."
            )
        from groq import Groq
        groq_client = Groq(api_key=GROQ_API_KEY)

    try:
        report = evaluate_rag(
            rag_processor=rag,
            groq_client=groq_client,
            n_factual=req.n_factual,
            n_inferential=req.n_inferential,
            n_adversarial=req.n_adversarial,
        )
        _eval_cache.update(report)
        return report
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/evaluate/rag")
def get_rag_evaluation():
    """Return the most recent evaluation report without re-running."""
    if not _eval_cache:
        raise HTTPException(
            status_code=404,
            detail="No evaluation has been run yet. POST to /evaluate/rag first."
        )
    return _eval_cache


@app.get("/evaluate/subtitle")
def get_subtitle_evaluation():
    """Return subtitle evaluation report (WER, chrF, timing). Auto-runs after processing."""
    if not _subtitle_eval_cache:
        raise HTTPException(
            status_code=404,
            detail="No subtitle evaluation available. Process a video first."
        )
    return _subtitle_eval_cache


@app.get("/evaluate/dub")
def get_dub_evaluation():
    """Return dubbing evaluation report (timing, DNSMOS, chrF). Auto-runs after dubbing."""
    if not _dub_eval_cache:
        raise HTTPException(
            status_code=404,
            detail="No dubbing evaluation available. Run dubbing first."
        )
    return _dub_eval_cache


# ── Dubbing pipeline ──────────────────────────────────────────────────────────

def _run_dub(video_path: str, segments: list, target_language: str, voice: str):
    """
    Run the full dubbing pipeline in a background thread.

    Translation : reuses the cached Groq client from the subtitle processor when
                  available, sending all segments in a single batched API call.
                  Falls back to translate_segments() if no client is cached.
    TTS         : edge-tts (Microsoft cloud, async).
    """
    import asyncio
    try:
        dub_state.update(
            {"status": "dubbing", "message": "Translating segments...", "output": None})

        # Reuse cached Groq client from subtitle processor — avoids a second
        # client instantiation and batches all segments in one API call.
        subtitle_processor = state.get("subtitle_processor")
        if subtitle_processor is not None and hasattr(subtitle_processor, '_get_client'):
            groq_client = subtitle_processor._get_client()
            translated = _batch_translate_via_groq(
                segments, target_language, groq_client)
        else:
            translated = translate_segments(segments, target_language)

        dub_state["message"] = "Generating TTS (edge-tts)..."
        video_duration = get_duration(video_path)
        dubbed_wav = "dubbed_audio.wav"
        asyncio.run(build_dubbed_track(
            translated, video_duration, voice, dubbed_wav))

        dub_state["message"] = "Merging final video..."
        out_path = "final.mp4"
        merge_final(video_path, dubbed_wav, out_path)

        # ── Dub evaluation (runs automatically, errors are non-fatal) ──────────
        dub_state["message"] = "Running dubbing evaluation..."
        try:
            from dub_pipeline import get_duration as _get_dur
            _vid_dur = _get_dur(video_path)
            # dubbed_wav is already removed at this point; pass final.mp4 path
            # dub_eval will extract audio from final.mp4 if wav is gone
            # Resolve Groq client for dub translation scoring
            _groq_dub = None
            _sp2 = state.get("subtitle_processor")
            if _sp2 is not None and hasattr(_sp2, "_get_client"):
                _groq_dub = _sp2._get_client()
            elif GROQ_API_KEY:
                from groq import Groq as _Groq2
                _groq_dub = _Groq2(api_key=GROQ_API_KEY)

            _dub_report = evaluate_dubbing(
                # dubbed segments (may have tts_duration)
                segments=translated,
                translated_segments=translated,  # text of dubbed segments
                source_segments=segments,       # original source language segments
                video_duration=_vid_dur,
                dubbed_audio_path=dubbed_wav,
                source_language=state.get("source_language", "en"),
                target_language=target_language,
                groq_client=_groq_dub,
            )
            _dub_eval_cache.update(_dub_report)
            print("Dubbing evaluation complete.")
        except Exception as _e:
            print(f"Dubbing evaluation failed (non-fatal): {_e}")
            traceback.print_exc()

        if os.path.exists(dubbed_wav):
            os.remove(dubbed_wav)

        dub_state.update(
            {"status": "done", "message": "Dubbing complete!", "output": out_path})
    except Exception as e:
        dub_state.update(
            {"status": "error", "message": str(e), "output": None})
        traceback.print_exc()


def _batch_translate_via_groq(segments: list, target_language: str, groq_client) -> list:
    """
    Translate all segments in a single Groq API call instead of one call per segment.

    Sends all texts as a numbered JSON array and parses the response back — this is
    ~50x fewer API calls and avoids per-segment round-trip latency.

    Falls back to segment-by-segment translation if JSON parsing fails.
    """
    if not segments:
        return segments

    texts = [s["text"].strip() for s in segments]
    numbered = "\n".join(f"{i+1}. {t}" for i, t in enumerate(texts))

    system_prompt = (
        f"You are a subtitle translator. Translate each line from its source language to {target_language}.\n"
        "STRICT RULES:\n"
        "- Return ONLY a JSON array of translated strings, in the same order as input\n"
        "- The array must have exactly the same number of items as the input\n"
        "- No explanations, notes, or commentary — only the JSON array\n"
        "- No pinyin, romanization, or translator notes\n"
        f"- Output must be entirely in {target_language}\n"
        "- Preserve tone and brevity of subtitle text"
    )

    user_prompt = (
        f"Translate these {len(texts)} subtitle lines to {target_language}. "
        f"Return a JSON array with exactly {len(texts)} strings:\n\n{numbered}"
    )

    print(
        f"Batch translating {len(segments)} segments to {target_language} via Groq (single call)...")
    try:
        response = groq_client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model="llama-3.3-70b-versatile",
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
                f"Expected {len(segments)} items, got {len(translated_texts) if isinstance(translated_texts, list) else type(translated_texts)}"
            )

        print("Batch translation successful.")
        return [{**seg, "text": translated_texts[i]} for i, seg in enumerate(segments)]

    except Exception as e:
        print(
            f"Batch translation failed ({e}). Falling back to per-segment translation...")
        # Per-segment fallback using the same already-initialised client
        translated = []
        for i, seg in enumerate(segments):
            try:
                resp = groq_client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": (
                            f"Translate the following subtitle text to {target_language}. "
                            "Output ONLY the translated text, nothing else."
                        )},
                        {"role": "user", "content": seg["text"]},
                    ],
                    model="llama-3.3-70b-versatile",
                    temperature=0.1,
                )
                translated_text = resp.choices[0].message.content.strip()
            except Exception as seg_e:
                print(
                    f"Segment {i+1} translation failed ({seg_e}). Using original.")
                translated_text = seg["text"]
            translated.append({**seg, "text": translated_text})
            print(f"  [{i+1}/{len(segments)}] done")
        return translated


@app.post("/dub")
def dub_video(req: DubRequest):
    if dub_state["status"] == "dubbing":
        raise HTTPException(
            status_code=409, detail="Dubbing already in progress.")

    # Resolve source video and segments
    base_name = state.get("base_name")
    if base_name:
        video_path = f"VIDEOS/{base_name}.mp4"
        json_path = f"TRANSCRIPTION/{base_name}.json"
        if not os.path.exists(video_path):
            raise HTTPException(
                status_code=404, detail="Source video not found.")
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
        segments = [{"start": s["start"], "end": s["end"], "text": s["text"]}
                    for s in data.get("segments", [])]
    else:
        raise HTTPException(
            status_code=400, detail="Process a video first to get a transcript.")

    dub_state.update(
        {"status": "dubbing", "message": "Starting...", "output": None})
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
