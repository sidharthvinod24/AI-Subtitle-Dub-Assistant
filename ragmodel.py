import os
import json
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from sentence_transformers import SentenceTransformer
import faiss
import time


@dataclass
class VideoSegment:
    seg_id: int
    text: str
    start_time: float
    end_time: float
    file_name: str
    words: Optional[List[Dict]] = None
    embedding: Optional[np.ndarray] = None


class FreeVideoRAGSystem:
    
    # Free models that ACTUALLY work with HuggingFace Inference API
    RECOMMENDED_MODELS = {
        "flan-t5-large": "google/flan-t5-large",    # Best quality that works
        "flan-t5-base": "google/flan-t5-base",      # Faster
        "flan-t5-xl": "google/flan-t5-xl",          # Largest (slower)
    }
    
    def __init__(self, 
                 embedding_model_name: str = "all-MiniLM-L6-v2",
                 llm_model_name: str = "google/flan-t5-large",
                 use_local_llm: bool = False,
                 hf_api_token: Optional[str] = None):
        
        print(f"Loading embedding model: {embedding_model_name}...")
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        
        self.index = None
        self.segments: List[VideoSegment] = []
        
        self.llm_model_name = llm_model_name
        self.use_local_llm = use_local_llm
        self.hf_api_token = hf_api_token or os.getenv("HF_API_TOKEN")
        
        if use_local_llm:
            self._load_local_llm()
        else:
            print(f"Using HuggingFace Inference with: {llm_model_name}")
            
            # Always try to initialize client
            try:
                from huggingface_hub import InferenceClient
                
                if not self.hf_api_token:
                    print("⚠️  WARNING: No HF_API_TOKEN found!")
                    print("⚠️  Get one at: https://huggingface.co/settings/tokens")
                    print("⚠️  Then: $env:HF_API_TOKEN='your_token'  (PowerShell)")
                    print("⚠️  Attempting to use without token (limited rate limits)...")
                    self.hf_client = InferenceClient()
                else:
                    print("✓ HuggingFace token found")
                    self.hf_client = InferenceClient(token=self.hf_api_token)
                
                print("✓ Client initialized")
                
            except ImportError:
                print("⚠️  Run: pip install huggingface_hub")
                self.hf_client = None
            except Exception as e:
                print(f"⚠️  Error initializing client: {e}")
                self.hf_client = None
    
    def _load_local_llm(self):
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
            
            print(f"Loading local model: {self.llm_model_name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.llm_model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.llm_model_name,
                device_map="auto",
                torch_dtype="auto"
            )
            
            self.generator = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                max_new_tokens=512
            )
            
            print("✓ Local model loaded!")
            
        except Exception as e:
            print(f"❌ Error loading local model: {e}")
            self.use_local_llm = False
    
    def load_transcriptions(self, transcription_folder: str = "TRANSCRIPTION"):
        print(f"\nLoading transcriptions from {transcription_folder}...")
        json_files = [f for f in os.listdir(transcription_folder) if f.endswith('.json')]
        
        for json_file in json_files:
            file_path = os.path.join(transcription_folder, json_file)
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            file_name = data['name']
            print(f"  Loading: {file_name}")
            
            for segment in data['segments']:
                video_segment = VideoSegment(
                    seg_id=segment['seg_id'],
                    text=segment['text'].strip(),
                    start_time=segment['start'],
                    end_time=segment['end'],
                    file_name=file_name,
                    words=segment.get('words', [])
                )
                self.segments.append(video_segment)
        
        print(f"Loaded {len(self.segments)} segments from {len(json_files)} video(s).")
    
    def create_embeddings(self):
        print("\nGenerating embeddings...")
        texts = [seg.text for seg in self.segments]
        
        embeddings = self.embedding_model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        for i, segment in enumerate(self.segments):
            segment.embedding = embeddings[i]
        
        print(f"Generated {len(embeddings)} embeddings.")
    
    def build_vector_index(self):
        print("\nBuilding FAISS index...")
        
        if not self.segments or self.segments[0].embedding is None:
            raise ValueError("No embeddings found. Run create_embeddings() first.")
        
        embeddings_matrix = np.vstack([seg.embedding for seg in self.segments])
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.index.add(embeddings_matrix.astype('float32'))
        
        print(f"Built index with {self.index.ntotal} vectors.")
    
    def retrieve_relevant_segments(self, query: str, top_k: int = 5) -> List[Tuple[VideoSegment, float]]:
        if self.index is None:
            raise ValueError("Index not built. Run build_vector_index() first.")
        
        query_embedding = self.embedding_model.encode([query], convert_to_numpy=True)
        distances, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            results.append((self.segments[idx], float(dist)))
        
        return results
    
    def format_context_for_llm(self, segments: List[Tuple[VideoSegment, float]]) -> str:
        context_parts = []
        
        for i, (segment, _) in enumerate(segments, 1):
            time_info = f"[{self._format_timestamp(segment.start_time)}-{self._format_timestamp(segment.end_time)}]"
            context_parts.append(f"{time_info} {segment.text}")
        
        return "\n".join(context_parts)
    
    def _format_timestamp(self, seconds: float) -> str:
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes:02d}:{secs:02d}"
    
    def _generate_with_api(self, prompt: str, max_retries: int = 2) -> str:
        if not hasattr(self, 'hf_client') or self.hf_client is None:
            return "[Error: HuggingFace client not initialized. Please restart the script or check your installation.]"
        
        if not self.hf_api_token:
            print("⚠️  Note: Using HuggingFace API without token (limited rate limits)")

        
        for attempt in range(max_retries):
            try:
                # FLAN-T5 uses text_generation
                response = self.hf_client.text_generation(
                    prompt,
                    model=self.llm_model_name,
                    max_new_tokens=256,
                    temperature=0.7,
                    return_full_text=False
                )
                
                return response.strip() if response else "[Empty response]"
                
            except Exception as e:
                error_str = str(e)
                
                # Model is loading - wait and retry
                if ("loading" in error_str.lower() or "503" in error_str) and attempt < max_retries - 1:
                    wait_time = 30 * (attempt + 1)
                    print(f"⏳ Model loading... waiting {wait_time} seconds (attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                    continue
                    
                # Other errors
                if "loading" in error_str.lower() or "503" in error_str:
                    return "[Model still loading... Please wait 1-2 minutes and try again]"
                elif "token" in error_str.lower() or "401" in error_str:
                    return "[Invalid token. Get new one at: https://huggingface.co/settings/tokens]"
                elif "rate" in error_str.lower() or "429" in error_str:
                    return "[Rate limit reached. Wait a minute or try a different model]"
                else:
                    print(f"⚠️  Full error: {error_str}")
                    return f"[Error: {error_str[:200]}]"
        
        return "[Max retries reached. Please try again later]"
    
    def _generate_with_local(self, prompt: str) -> str:
        try:
            result = self.generator(prompt, max_new_tokens=300, do_sample=True, temperature=0.5)
            return result[0]['generated_text'].strip()
        except Exception as e:
            return f"[Error: {str(e)}]"
    
    def answer_question(self, question: str, top_k: int = 5) -> Dict:
        print(f"\nRetrieving top {top_k} relevant segments for: '{question}'")
        retrieved_segments = self.retrieve_relevant_segments(question, top_k)
        
        context = self.format_context_for_llm(retrieved_segments)
        
        # Optimized prompt for Qwen models
        prompt = f"""Based on the following video transcript segments, answer the question concisely and accurately.

Transcript Context:
{context}

Question: {question}

Answer:"""

        print(f"Generating answer using {self.llm_model_name}...")
        
        if self.use_local_llm:
            answer = self._generate_with_local(prompt)
        else:
            answer = self._generate_with_api(prompt)
        
        response = {
            "question": question,
            "answer": answer,
            "retrieved_segments": [
                {
                    "file_name": seg.file_name,
                    "text": seg.text,
                    "start_time": seg.start_time,
                    "end_time": seg.end_time,
                    "timestamp": f"{self._format_timestamp(seg.start_time)} - {self._format_timestamp(seg.end_time)}",
                }
                for seg, dist in retrieved_segments
            ],
            "model_used": self.llm_model_name
        }
        
        return response
    
    def interactive_qa(self):
        print("\n" + "="*60)
        print("FREE VIDEO Q&A - Interactive Mode")
        print(f"Using: {self.llm_model_name}")
        print("="*60)
        print("Type your questions. Enter 'quit' to exit.\n")
        
        while True:
            try:
                question = input("Your question: ").strip()
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                if not question:
                    continue
                
                result = self.answer_question(question)
                
                print("\n" + "-"*60)
                print("ANSWER:")
                print(result['answer'])
                print("\n" + "-"*60)
                print("SOURCE SEGMENTS:")
                for i, seg in enumerate(result['retrieved_segments'], 1):
                    print(f"\n{i}. [{seg['timestamp']}] {seg['file_name']}")
                    print(f"   {seg['text'][:120]}...")
                print("\n" + "="*60 + "\n")
                
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"\nError: {e}\n")
    
    def save_index(self, path: str = "video_rag_index"):
        os.makedirs(path, exist_ok=True)
        faiss.write_index(self.index, os.path.join(path, "faiss.index"))
        
        segments_data = [{
            "seg_id": seg.seg_id,
            "text": seg.text,
            "start_time": seg.start_time,
            "end_time": seg.end_time,
            "file_name": seg.file_name,
            "words": seg.words
        } for seg in self.segments]
        
        with open(os.path.join(path, "segments.json"), 'w', encoding='utf-8') as f:
            json.dump(segments_data, f, ensure_ascii=False, indent=2)
        
        print(f"Saved index to {path}/")
    
    def load_index(self, path: str = "video_rag_index"):
        self.index = faiss.read_index(os.path.join(path, "faiss.index"))
        
        with open(os.path.join(path, "segments.json"), 'r', encoding='utf-8') as f:
            segments_data = json.load(f)
        
        self.segments = [VideoSegment(
            seg_id=seg['seg_id'],
            text=seg['text'],
            start_time=seg['start_time'],
            end_time=seg['end_time'],
            file_name=seg['file_name'],
            words=seg.get('words')
        ) for seg in segments_data]
        
        print(f"Loaded index from {path}/ ({len(self.segments)} segments)")


def main():
    print("="*60)
    print("FREE VIDEO RAG SYSTEM")
    print("="*60)
    
    # Check for existing index
    if os.path.exists("free_video_rag_index"):
        load = input("\nExisting index found. Load it? (y/n, default=y): ").strip().lower()
        if load != 'n':
            rag = FreeVideoRAGSystem()
            rag.load_index("free_video_rag_index")
            rag.interactive_qa()
            return
    
    print("\nOptions:")
    print("1. Use HuggingFace API with FLAN-T5 Large (recommended)")
    print("2. Use HuggingFace API with FLAN-T5 Base (faster)")
    print("3. Use local model (downloads ~1GB first time)")
    
    choice = input("\nChoose (1, 2, or 3, default=1): ").strip() or "1"
    
    if choice == "2":
        model_name = "google/flan-t5-base"
    elif choice == "3":
        model_name = "google/flan-t5-large"
        use_local = True
    else:
        model_name = "google/flan-t5-large"
        use_local = False
    
    use_local = (choice == "3")
    
    if use_local:
        confirm = input("Download ~1GB model? (y/n): ").strip().lower()
        if confirm != 'y':
            use_local = False
    
    # Initialize
    rag = FreeVideoRAGSystem(
        embedding_model_name="all-MiniLM-L6-v2",
        llm_model_name=model_name,
        use_local_llm=use_local
    )
    
    # Build
    rag.load_transcriptions("TRANSCRIPTION")
    rag.create_embeddings()
    rag.build_vector_index()
    rag.save_index("free_video_rag_index")
    
    # Test
    print("\n" + "="*60)
    print("QUICK TEST")
    print("="*60)
    result = rag.answer_question("What is this video about?")
    print(f"\nQ: {result['question']}")
    print(f"A: {result['answer']}\n")
    
    # Interactive
    start = input("Start interactive mode? (y/n): ").strip().lower()
    if start == 'y':
        rag.interactive_qa()


if __name__ == "__main__":
    main()