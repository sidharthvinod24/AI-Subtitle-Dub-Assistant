import json
import numpy as np
import faiss
import torch
from transformers import AutoTokenizer, AutoModel
from groq import Groq
import os
import sys
from dotenv import load_dotenv

load_dotenv()
sys.stdout.reconfigure(encoding='utf-8')

# ─────────────────────────────────────────────
# 1. Embedding model (Qwen3-Embedding-0.6B)
# ─────────────────────────────────────────────

MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
embed_model = AutoModel.from_pretrained(MODEL_NAME, torch_dtype=torch.float16)
device = "cuda" if torch.cuda.is_available() else "cpu"
embed_model = embed_model.to(device).eval()


def embed_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Returns L2-normalised embeddings, shape (N, D)."""
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            output = embed_model(**encoded)
            # Mean pool over token dimension
            attention_mask = encoded["attention_mask"]
            token_embeddings = output.last_hidden_state
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            embeddings = torch.sum(token_embeddings * input_mask_expanded, 1) / \
                         torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

        all_embeddings.append(embeddings.cpu().float().numpy())

    return np.concatenate(all_embeddings, axis=0)


# ─────────────────────────────────────────────
# 2. Load & chunk transcription segments
# ─────────────────────────────────────────────

def load_segments(json_path: str, chunk_size: int = 5) -> list[dict]:
    with open(json_path) as f:
        data = json.load(f)

    segments = data["segments"]  # extract nested segments

    chunks = []
    step = max(1, chunk_size // 2)

    for i in range(0, len(segments), step):
        window = segments[i : i + chunk_size]
        if not window:
            continue
        chunks.append({
            "text":      " ".join(s["text"].strip() for s in window),
            "start":     window[0]["start"],
            "end":       window[-1]["end"],
            "file_name": data.get("name", ""),  # grab name from parent object
            "seg_ids":   [s["seg_id"] for s in window],
        })

    return chunks

# ─────────────────────────────────────────────
# 3. Build FAISS index
# ─────────────────────────────────────────────

def build_index(chunks: list[dict]):
    texts = [c["text"] for c in chunks]
    print(f"Embedding {len(texts)} chunks...")
    embeddings = embed_texts(texts)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)   # Inner product == cosine on normalised vecs
    index.add(embeddings)
    print(f"Index built: {index.ntotal} vectors of dim {dim}")
    return index, embeddings


# ─────────────────────────────────────────────
# 4. Retrieve relevant chunks
# ─────────────────────────────────────────────

def retrieve(query: str, index, chunks: list[dict], top_k: int = 5) -> list[dict]:
    q_emb = embed_texts([query])          # shape (1, D)
    scores, indices = index.search(q_emb, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        chunk = chunks[idx].copy()
        chunk["score"] = float(score)
        results.append(chunk)

    return results


# ─────────────────────────────────────────────
# 5. Answer with Groq LLM
# ─────────────────────────────────────────────

def format_timestamp(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def ask(query: str, index, chunks: list[dict], groq_client: Groq, top_k: int = 5) -> str:
    relevant = retrieve(query, index, chunks, top_k=top_k)

    context_parts = []
    for r in relevant:
        ts = f"[{format_timestamp(r['start'])} → {format_timestamp(r['end'])}]"
        context_parts.append(f"{ts}\n{r['text']}")

    context = "\n\n".join(context_parts)

    system_prompt = """You are an assistant that answers questions about video content.
You are given relevant transcript excerpts with timestamps.
Answer the question based solely on the provided context.
Always cite the timestamp range when referencing specific moments.
If the answer isn't in the context, say so clearly."""

    user_prompt = f"""Context from video transcript:
{context}

Question: {query}"""

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        temperature=0.2,
    )

    return response.choices[0].message.content.strip()


# ─────────────────────────────────────────────
# 6. Main – interactive Q&A loop
# ─────────────────────────────────────────────

if __name__ == "__main__":
    JSON_PATH = "TRANSCRIPTION/Kevin_s_Small_Talk_-_The_Office_US.json"

    chunks = load_segments(JSON_PATH, chunk_size=5)
    index, _ = build_index(chunks)

    groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    print("\n Video RAG ready. Ask anything about the video (type 'quit' to exit)\n")
    while True:
        query = input("You: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue
        answer = ask(query, index, chunks, groq_client)
        print(f"\nAssistant: {answer}\n")