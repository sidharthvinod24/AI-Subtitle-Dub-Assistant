# AI Subtitle & Dub Assistant

An end-to-end video processing pipeline that automatically transcribes, subtitles, translates, dubs, and enables Q&A over video content. Supports both a fully **offline local mode** (open-source models, GPU-accelerated) and a fast **cloud mode** (Groq + Gemini APIs).

---

## Team Members

| Name                     | Student ID |
| ------------------------ | ---------- |
| Sidharth Vinod           | 2400635    |
| Lim Bing Xian            | 2401649    |
| Tan Yu Xuan              | 2400653    |
| Boo Wai Yee Terry        | 2402445    |
| Premanand Aishwarya Shri | 2403053    |

## Features

- **Transcription** — Accurate speech-to-text with word-level timestamps via Whisper
- **Subtitle Generation** — Timed SRT files with optional translation; burn into video (soft or hard encoding)
- **Video Dubbing** — Full audio replacement with translated TTS synced to original timing
- **RAG Q&A** — Ask questions about the video content; answers include timestamp references
- **Dual Mode** — Switch between fully offline (local) and cloud-based processing per request
- **Evaluation** — Automated quality assessment for RAG and dubbing pipelines

---



## Architecture

```
User Input (YouTube URL or local MP4)
        │
        ▼
  [Download / Upload]
  VIDEOS/{name}.mp4  ←──────────────────────────────┐
  AUDIO/{name}.wav                                   │
        │                                            │
        ▼                                            │
  [Transcribe & Translate]                           │
  TRANSCRIPTION/{name}.json                          │
  TRANSCRIPTION/{name}.srt                           │
  TRANSCRIPTION/{name}_translated.srt                │
        │                                            │
        ├──────────────────────────────────────┐     │
        ▼                                      ▼     │
  [Burn Subtitles]                     [RAG Indexing]
  VIDEOS/{name}_subtitled.mp4          FAISS vector index
                                               │
                                               ▼
                                       [Q&A — Ask Questions]
                                       LLM answers with timestamps
        │
        ▼
  [Dub Request]
  Translate → TTS → Time-stretch → Merge
  final.mp4 (dubbed video)
```

---

## Project Structure

```
AI-Subtitle-Dub-Assistant/
├── main.py                     # FastAPI backend — all REST endpoints
├── subtitle.py                 # Transcription, translation, subtitle burning
├── ragmodel.py                 # RAG indexing and Q&A
├── dub_pipeline.py             # Video dubbing pipeline
├── srt_utils.py                # SRT parsing utilities
├── transcription_prompt.md     # System prompt for Whisper transcription
├── requirements.txt            # Python dependencies
├── .env                        # API keys (not committed)
├── evaluators/
│   ├── rag_evaluator.py        # RAG quality assessment
│   └── dub_evaluator.py        # Dubbing quality assessment
├── frontend/                   # React + Vite web UI
│   ├── src/
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
├── VIDEOS/                     # Downloaded/uploaded videos & subtitled outputs
├── AUDIO/                      # Extracted WAV files
└── TRANSCRIPTION/              # JSON transcripts, SRT files, eval outputs
```

---

## Setup

### Prerequisites

- Python 3.10+
- Node.js 18+ (for the frontend)
- FFmpeg on PATH (or installed via `imageio-ffmpeg`)
- CUDA 12.6 compatible GPU — optional, required for fast local inference

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/sidharthvinod24/AI-Subtitle-Dub-Assistant.git
cd AI-Subtitle-Dub-Assistant

# 2. Create and activate a virtual environment
python -m venv env
source env/bin/activate        # Linux / macOS
env\Scripts\activate           # Windows

# 3.If you have a cuda device make sure to install llama-cpp-python via

#Linux and Mac
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python 

# Windows
$env:CMAKE_ARGS = "-DGGML_CUDA=on"
pip install llama-cpp-python

# 4. Install Python dependencies
pip install -r requirements.txt

# 5. Install frontend dependencies
cd frontend
npm install
cd ..
```

### API Keys

Create a `.env` file at the project root (required for cloud mode):

```env
GROQ_API_KEY=gsk_...
GEMINI_API_KEY=AIza...
```

| Key              | Where to get                                       | Used for                                          |
| ---------------- | -------------------------------------------------- | ------------------------------------------------- |
| `GROQ_API_KEY`   | [console.groq.com](https://console.groq.com)       | Cloud transcription, translation, LLM, evaluation |
| `GEMINI_API_KEY` | [aistudio.google.com](https://aistudio.google.com) | Cloud RAG embeddings                              |

Both keys are only required for cloud mode. Local mode runs fully offline.

---

## Running

Start the backend and frontend in separate terminals:

```bash
# Terminal 1 — Backend (http://localhost:8000)
python main.py

# Terminal 2 — Frontend (http://localhost:5173)
cd frontend
npm run dev
```

Then open `http://localhost:5173` in your browser.

---

## Usage

### Web UI

1. Paste a YouTube URL or upload a local MP4 file
2. Choose the target subtitle language and subtitle style
3. Select **Local** (offline, GPU) or **Cloud** (faster, requires API keys)
4. Wait for processing — status updates are shown in real time
5. Download the subtitled video, SRT file, or dubbed video

### REST API

All endpoints are served at `http://localhost:8000`.

#### Process a YouTube video
```http
POST /process/youtube
Content-Type: application/json

{
  "url": "https://www.youtube.com/watch?v=...",
  "desired_language": "spanish",
  "style": "aesthetic",
  "subtitle_encoding": "soft",
  "use_local": false
}
```

#### Process a local video
```http
POST /process/local
Content-Type: multipart/form-data

file=<video.mp4>
desired_language=spanish
style=youtube
subtitle_encoding=soft
use_local=false
```

#### Ask a question about the video
```http
POST /ask
Content-Type: application/json

{
  "question": "What is the main topic discussed?"
}
```

#### Request a dubbed video
```http
POST /dub
Content-Type: application/json

{
  "target_language": "Chinese",
  "voice": "zh-CN-XiaoxiaoNeural"
}
```

#### Download outputs
```http
GET /download/video        # Subtitled MP4
GET /download/srt          # Translated SRT
GET /download/dubbed       # Dubbed MP4
```

---

## Processing Modes

| Capability               | Local Mode                         | Cloud Mode                       |
| ------------------------ | ---------------------------------- | -------------------------------- |
| Transcription            | Faster Whisper large-v3 (CPU/GPU)  | Groq Whisper API                 |
| Translation              | Qwen3-4B GGUF (llama-cpp)          | Groq llama-3.3-70b               |
| RAG Embeddings           | Qwen3-Embedding-0.6B (HuggingFace) | Gemini Embedding API             |
| RAG LLM                  | Qwen3-4B GGUF (llama-cpp)          | Groq llama-3.1-8b-instant        |
| Dubbing TTS              | Edge-TTS (cloud, free)             | Edge-TTS (cloud, free)           |
| API Keys needed          | None                               | `GROQ_API_KEY`, `GEMINI_API_KEY` |
| First-run model download | ~4–5 GB                            | None                             |
| Speed (approx.)          | Slower without GPU                 | Faster                           |

> **Note:** Dubbing translation always uses Groq regardless of mode. Edge-TTS for speech synthesis uses Microsoft's free cloud service in both modes.

---

## Subtitle Styles

| Style       | Description                                  |
| ----------- | -------------------------------------------- |
| `youtube`   | White text, standard positioning             |
| `netflix`   | Bold white with black outline, bottom-center |
| `aesthetic` | Cyan italic, slightly transparent background |
| `anime`     | Large bold white, top or bottom placement    |

Both `soft` (toggle in player) and `hard` (burned into video) encoding are supported.

---

## Evaluation

Evaluation runs automatically after processing and results are cached. Retrieve them via the API.

### RAG Evaluation

Assesses the quality of the retrieval-augmented Q&A system using an LLM-as-judge approach.

**Auto-generated question types:**
- **Factual** — specific facts stated in the video
- **Inferential** — conclusions drawn from the content
- **Adversarial** — questions the video does not answer (tests refusal behavior)

**Metrics (scored 1–5):**

| Metric                | What it measures                                                |
| --------------------- | --------------------------------------------------------------- |
| `context_precision`   | How relevant are the retrieved chunks to the question?          |
| `faithfulness`        | Is the answer grounded in context, or does the LLM hallucinate? |
| `answer_relevance`    | Does the answer actually address the question?                  |
| `adversarial_refusal` | Does the system correctly decline unanswerable questions?       |

**Trigger:**
```http
POST /evaluate/rag
Content-Type: application/json

{
  "n_factual": 4,
  "n_inferential": 3,
  "n_adversarial": 3
}
```

**Retrieve cached result:**
```http
GET /evaluate/rag
```

---

### Dubbing Evaluation

Runs automatically after a dub job completes.

**Metrics:**

| Metric                     | What it measures                                                           |
| -------------------------- | -------------------------------------------------------------------------- |
| `timing`                   | % of segments that are fitted / compressed / over-compressed / silent      |
| `naturalness` (DNSMOS MOS) | Perceptual audio quality of the dubbed track (0–5 scale, Microsoft DNSMOS) |

**Retrieve result:**
```http
GET /evaluate/dub
```

---

## Key Dependencies

| Package               | Purpose                                       |
| --------------------- | --------------------------------------------- |
| `fastapi` + `uvicorn` | REST API server                               |
| `faster-whisper`      | Local speech-to-text                          |
| `llama-cpp-python`    | Local LLM inference (Qwen3-4B)                |
| `transformers`        | HuggingFace model loading (embeddings)        |
| `faiss-cpu`           | Vector index for RAG retrieval                |
| `edge-tts`            | TTS for dubbing (~400 voices, 100+ languages) |
| `yt-dlp`              | YouTube video downloading                     |
| `ffmpeg-python`       | Video/audio processing                        |
| `groq`                | Groq cloud API client                         |
| `google-genai`        | Gemini embedding API                          |
| `speechmos`           | DNSMOS audio quality scoring                  |
| `torch` (CUDA 12.6)   | GPU inference for local mode                  |

---

## Notes

- On first run in local mode, models are downloaded to `~/.cache/huggingface/` (~4–5 GB total).
- Long operations (transcription, dubbing) run in background threads; poll `/status` for progress.
- Groq API calls include exponential backoff on rate-limit errors.
- Dubbing falls back to per-segment translation if a batch call fails, and to a demo mode if no API key is present.
- The `.env` file must never be committed — ensure it is listed in `.gitignore`.
