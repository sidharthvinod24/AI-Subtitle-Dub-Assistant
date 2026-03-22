"""
RAG model for video transcript Q&A.

# Note the faiss can be build only with cpu using pypi, for GPU support refer to the official faiss installation guide:
pip install faiss-cpu

Two processor options:
  - LocalRAGProcessor  : Qwen3-Embedding-0.6B (embeddings) + Qwen3-4B via llama-cpp (LLM) — fully offline
  - CloudRAGProcessor  : Gemini Embedding API (embeddings) + Groq llama-3.1-8b-instant (LLM) — cloud

Usage:
    processor = LocalRAGProcessor(json_path="TRANSCRIPTION/file.json")
    # or
    processor = CloudRAGProcessor(json_path="TRANSCRIPTION/file.json", gemini_api_key=..., groq_api_key=...)
    
    processor.build()
    answer = processor.ask("What did Kevin say about saving time?")
    
"""

import json
import os
import sys
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import faiss
from dotenv import load_dotenv
from google.genai import types
import torch
from transformers import AutoTokenizer, AutoModel
from llama_cpp import Llama
from huggingface_hub import hf_hub_download
from srt_utils import parse_srt
load_dotenv()
sys.stdout.reconfigure(encoding='utf-8')


def _align_translated_text(segments: list[dict], translated_segments: list[dict]) -> int:
    """Align translated text to source segments by timestamp overlap."""
    if not segments or not translated_segments:
        return 0

    aligned = 0
    j = 0

    for seg in segments:
        s_start = float(seg.get("start", 0.0))
        s_end = float(seg.get("end", s_start))
        if s_end < s_start:
            s_end = s_start

        while j < len(translated_segments) and float(translated_segments[j].get("end", 0.0)) < s_start:
            j += 1

        best_idx = None
        best_overlap = 0.0
        k = j
        scan_limit = min(len(translated_segments), j + 8)
        while k < scan_limit:
            t_start = float(translated_segments[k].get("start", 0.0))
            t_end = float(translated_segments[k].get("end", t_start))
            overlap = max(0.0, min(s_end, t_end) - max(s_start, t_start))
            if overlap > best_overlap:
                best_overlap = overlap
                best_idx = k
            if t_start > s_end:
                break
            k += 1

        if best_idx is not None and best_overlap > 0.0:
            txt = translated_segments[best_idx].get("text", "").strip()
            if txt:
                seg["text"] = txt
                aligned += 1
                j = best_idx

    return aligned


# =============================================================================
# Base class — shared chunking, indexing, retrieval, Q&A loop
# =============================================================================

class BaseRAGProcessor(ABC):
    def __init__(self, json_path: str, chunk_size: int = 5, top_k: int = 5):
        self.json_path = json_path
        self.chunk_size = chunk_size
        self.top_k = top_k
        self.chunks = []
        self.index = None

    # -------------------------------------------------------------------------
    # Abstract methods
    # -------------------------------------------------------------------------

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalised embeddings, shape (N, D)."""
        ...

    @abstractmethod
    def generate_answer(self, query: str, context: str) -> str:
        """Call the LLM with the query and retrieved context."""
        ...

    # -------------------------------------------------------------------------
    # Shared: chunking
    # -------------------------------------------------------------------------

    def load_segments(self) -> list[dict]:
        with open(self.json_path, encoding="utf-8") as f:
            data = json.load(f)

        segments = data["segments"]

        # If translation exists, build RAG chunks from translated subtitle text.
        json_file = Path(self.json_path)
        translated_srt = json_file.with_name(
            f"{json_file.stem}_translated.srt")
        if translated_srt.exists():
            # Guard against stale translated files from older runs.
            if translated_srt.stat().st_mtime >= json_file.stat().st_mtime:
                translated_segments = parse_srt(translated_srt)
                if translated_segments:
                    aligned = _align_translated_text(
                        segments, translated_segments)
                    print(
                        f"Using translated SRT for RAG index: {translated_srt.name} ({aligned}/{len(segments)} aligned)"
                    )
            else:
                print(
                    f"Skipping stale translated SRT for RAG index: {translated_srt.name}"
                )

        step = max(1, self.chunk_size // 2)
        chunks = []

        for i in range(0, len(segments), step):
            window = segments[i:i + self.chunk_size]
            if not window:
                continue
            chunks.append({
                "text":      " ".join(s["text"].strip() for s in window),
                "start":     window[0]["start"],
                "end":       window[-1]["end"],
                "file_name": data.get("name", ""),
                "seg_ids":   [s["seg_id"] for s in window],
            })

        return chunks

    # -------------------------------------------------------------------------
    # Shared: build index
    # -------------------------------------------------------------------------

    def build(self):
        print(f"Loading segments from {self.json_path}...")
        self.chunks = self.load_segments()
        print(f"Loaded {len(self.chunks)} chunks. Building index...")

        texts = [c["text"] for c in self.chunks]
        embeddings = self.embed_texts(texts)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        print(f"Index built: {self.index.ntotal} vectors of dim {dim}")

    # -------------------------------------------------------------------------
    # Shared: retrieval
    # -------------------------------------------------------------------------

    def retrieve(self, query: str) -> list[dict]:
        if self.index is None:
            raise RuntimeError("Call build() before retrieve().")

        q_emb = self.embed_texts([query])
        scores, indices = self.index.search(q_emb, self.top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = self.chunks[idx].copy()
            chunk["score"] = float(score)
            results.append(chunk)

        return results

    # -------------------------------------------------------------------------
    # Shared: format timestamp
    # -------------------------------------------------------------------------

    def format_timestamp(self, seconds: float) -> str:
        m, s = divmod(int(seconds), 60)
        h, m = divmod(m, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    # -------------------------------------------------------------------------
    # Shared: ask
    # -------------------------------------------------------------------------

    def ask(self, query: str) -> str:
        relevant = self.retrieve(query)

        context_parts = []
        for r in relevant:
            ts = f"[{self.format_timestamp(r['start'])} → {self.format_timestamp(r['end'])}]"
            context_parts.append(f"{ts}\n{r['text']}")

        context = "\n\n".join(context_parts)
        return self.generate_answer(query, context)

    # -------------------------------------------------------------------------
    # Shared: interactive loop
    # -------------------------------------------------------------------------

    def run(self):
        self.build()
        print("\nRAG ready. Ask anything about the video (type 'quit' to exit)\n")
        while True:
            query = input("You: ").strip()
            if query.lower() in ("quit", "exit", "q"):
                break
            if not query:
                continue
            answer = self.ask(query)
            print(f"\nAssistant: {answer}\n")


# =============================================================================
# Local processor — Qwen3-Embedding-0.6B + llama-cpp Qwen3-4B
# =============================================================================

class LocalRAGProcessor(BaseRAGProcessor):
    def __init__(
        self,
        json_path: str,
        chunk_size: int = 5,
        top_k: int = 5,
        embed_model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        llm_model_name: str = "unsloth/Qwen3-4B-Instruct-2507-GGUF",
        llm_filename: str = "qwen3-4b-instruct-2507-q4_k_m.gguf",
    ):
        super().__init__(json_path, chunk_size, top_k)
        self.embed_model_name = embed_model_name
        self.llm_model_name = llm_model_name
        self.llm_filename = llm_filename
        self._embed_model = None
        self._tokenizer = None
        self._llm = None

    # -------------------------------------------------------------------------
    # Lazy load embedding model
    # -------------------------------------------------------------------------

    def _get_embed_model(self):
        if self._embed_model is None:

            print(f"Loading embedding model: {self.embed_model_name}")
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.embed_model_name)
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._embed_model = AutoModel.from_pretrained(
                self.embed_model_name, torch_dtype=torch.float16
            ).to(self._device).eval()
            print(f"Embedding model loaded on {self._device}.")
        return self._embed_model, self._tokenizer

    # -------------------------------------------------------------------------
    # Lazy load LLM
    # -------------------------------------------------------------------------

    def _get_llm(self):
        if self._llm is None:
            cache_base = Path.home() / ".cache" / "huggingface" / "hub"
            snapshot_dir = cache_base / \
                f"models--{self.llm_model_name.replace('/', '--')}" / \
                "snapshots"

            model_path = None
            if snapshot_dir.exists():
                snapshots = list(snapshot_dir.iterdir())
                if snapshots:
                    gguf_files = list(snapshots[0].glob("*.gguf"))
                    if gguf_files:
                        model_path = str(gguf_files[0])
                        print(f"LLM found in cache: {model_path}")

            if not model_path:
                print("LLM not found in cache. Downloading...")
                model_path = hf_hub_download(
                    repo_id=self.llm_model_name,
                    filename=self.llm_filename
                )
                print(f"LLM downloaded to: {model_path}")

            self._llm = Llama(
                model_path=model_path,
                n_gpu_layers=-1,
                n_ctx=4096,
                seed=42,
                verbose=False
            )
        return self._llm

    # -------------------------------------------------------------------------
    # Embeddings (Qwen3-Embedding-0.6B)
    # -------------------------------------------------------------------------

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        import torch

        model, tokenizer = self._get_embed_model()
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            encoded = tokenizer(
                batch, padding=True, truncation=True,
                max_length=512, return_tensors="pt"
            ).to(self._device)

            with torch.no_grad():
                output = model(**encoded)
                attention_mask = encoded["attention_mask"]
                token_embeddings = output.last_hidden_state
                input_mask_expanded = attention_mask.unsqueeze(
                    -1).expand(token_embeddings.size()).float()
                embeddings = torch.sum(token_embeddings * input_mask_expanded, 1) / \
                    torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                embeddings = torch.nn.functional.normalize(
                    embeddings, p=2, dim=1)

            all_embeddings.append(embeddings.cpu().float().numpy())

        return np.concatenate(all_embeddings, axis=0)

    # -------------------------------------------------------------------------
    # LLM answer (local Qwen3-4B via llama-cpp)
    # -------------------------------------------------------------------------

    def generate_answer(self, query: str, context: str) -> str:
        llm = self._get_llm()

        system_prompt = (
            "You are an assistant that answers questions about video content.\n"
            "You are given relevant transcript excerpts with timestamps.\n"
            "Answer the question based solely on the provided context.\n"
            "Always cite the timestamp range when referencing specific moments.\n"
            "If the answer isn't in the context, say so clearly."
        )

        user_prompt = f"Context from video transcript:\n{context}\n\nQuestion: {query}"

        response = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"/no_think {user_prompt}"}
            ],
            max_tokens=512,
            temperature=0.2,
            repeat_penalty=1.1,
            seed=42
        )

        return response['choices'][0]['message']['content'].strip()


# =============================================================================
# Cloud processor — Gemini Embeddings + Groq LLM
# =============================================================================

class CloudRAGProcessor(BaseRAGProcessor):
    def __init__(
        self,
        json_path: str,
        gemini_api_key: str = None,
        groq_api_key: str = None,
        chunk_size: int = 5,
        top_k: int = 5,
        embedding_dim: int = 768,
    ):
        super().__init__(json_path, chunk_size, top_k)
        self.gemini_api_key = gemini_api_key or os.getenv("GEMINI_API_KEY")
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY")
        self.embedding_dim = embedding_dim
        self._gemini_client = None
        self._groq_client = None

    # -------------------------------------------------------------------------
    # Lazy load clients
    # -------------------------------------------------------------------------

    def _get_gemini_client(self):
        if self._gemini_client is None:
            from google import genai
            self._gemini_client = genai.Client(api_key=self.gemini_api_key)
            print("Gemini client initialised.")
        return self._gemini_client

    def _get_groq_client(self):
        if self._groq_client is None:
            from groq import Groq
            self._groq_client = Groq(api_key=self.groq_api_key)
            print("Groq client initialised.")
        return self._groq_client

    # -------------------------------------------------------------------------
    # Embeddings (Gemini)
    # -------------------------------------------------------------------------

    def embed_texts(self, texts: list[str], batch_size: int = 100) -> np.ndarray:

        client = self._get_gemini_client()
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            result = client.models.embed_content(
                model="gemini-embedding-001",
                contents=batch,
                config=types.EmbedContentConfig(
                    output_dimensionality=self.embedding_dim
                )
            )
            # result.embeddings is a list of ContentEmbedding objects
            batch_embeddings = np.array(
                [e.values for e in result.embeddings], dtype=np.float32)

            # L2 normalise
            norms = np.linalg.norm(batch_embeddings, axis=1, keepdims=True)
            batch_embeddings = batch_embeddings / np.clip(norms, 1e-9, None)
            all_embeddings.append(batch_embeddings)

        return np.concatenate(all_embeddings, axis=0)

    # -------------------------------------------------------------------------
    # LLM answer (Groq llama-3.1-8b-instant)
    # -------------------------------------------------------------------------

    def generate_answer(self, query: str, context: str) -> str:
        client = self._get_groq_client()

        system_prompt = (
            "You are an assistant that answers questions about video content.\n"
            "You are given relevant transcript excerpts with timestamps.\n"
            "Answer the question based solely on the provided context.\n"
            "Always cite the timestamp range when referencing specific moments.\n"
            "If the answer isn't in the context, say so clearly."
        )

        user_prompt = f"Context from video transcript:\n{context}\n\nQuestion: {query}"

        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )

        return response.choices[0].message.content.strip()


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    USE_LOCAL = False  # Set to False to use cloud (Gemini + Groq)

    JSON_PATH = "TRANSCRIPTION/Kevin_s_Small_Talk_-_The_Office_US.json"

    if USE_LOCAL:
        processor = LocalRAGProcessor(
            json_path=JSON_PATH,
            chunk_size=5,
            top_k=5,
        )
    else:
        processor = CloudRAGProcessor(
            json_path=JSON_PATH,
            gemini_api_key=os.getenv("GEMINI_API_KEY"),
            groq_api_key=os.getenv("GROQ_API_KEY"),
            chunk_size=5,
            top_k=5,
            embedding_dim=768,
        )

    processor.run()
