
from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from pathlib import Path


model_name = "unsloth/Qwen3-4B-Instruct-2507-GGUF"
cache_base = Path.home() / ".cache" / "huggingface" / "hub"
print(f"Cache base directory: {cache_base}")
model_path = f"models--{model_name.replace('/', '--')}"
full_path = cache_base / model_path / "snapshots"
print(f"Looking for model in: {full_path}")


def _load_translation_model():
    model_name = "unsloth/Qwen3-4B-Instruct-2507-GGUF"
    cache_base = Path.home() / ".cache" / "huggingface" / "hub"
    model_path = f"models--{model_name.replace('/', '--')}"
    full_path = cache_base / model_path / "snapshots"

    if full_path.exists():
        snapshots = list(full_path.iterdir())
        if snapshots:
            model = list(snapshots[0].glob("*.gguf"))
            if model:
                print(f"Model found in cache: {model[0]}")
                return Llama(model_path=str(model[0]), n_gpu_layers=-1, verbose=False)

    else:
        print(f"Model not found in cache. Downloading from Hugging Face Hub...")
        try:
            model_path = hf_hub_download(
                repo_id=model_name, filename="qwen3-4b-instruct-2507-q4_k_m.gguf")
            print(f"Model downloaded to: {model_path}")
            return Llama(model_path=model_path, n_gpu_layers=-1, verbose=False)
        except Exception as e:
            print(f"Error downloading model: {e}")
            raise e


model = _load_translation_model()

# japanese_sentences = [
#     "おはようございます、よく眠れましたか？",
#     "今夜の夕食は何が食べたいですか？",
#     "今朝は大雨で電車が遅延しました。",
#     "困難な状況にもかかわらず、チームはプロジェクトを期限内に完了することができました。",
# ]


def test_translation(text):
    source_language = "en"
    target_language = "jp"
    system_prompt = (
        f"You are a subtitle translator. Translate from {source_language} to {target_language}.\n\n"
        "STRICT RULES:\n"
        "- Output ONLY the translated text, nothing else\n"
        "- No explanations, notes, alternatives, or commentary\n"
        "- No parentheses with pinyin or romanization\n"
        "- No translator notes in any language\n"
        "- No 'Note:', 'Alternative:', 'Translation:' prefixes\n"
        f"- Output must be entirely in {target_language} with no words from other languages\n"
        "- Preserve tone and brevity of subtitle text\n"
        "- Prioritize natural, conversational phrasing over literal translation"
    )

    result = model.create_chat_completion(
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": f"{text}"
            }
        ],
        # Limit max tokens to a reasonable amount based on input length
        max_tokens=min(100, len(text) * 2),
        stop=["\n"],
        repeat_penalty=1.3,
        temperature=0.0,
    )
    return result["choices"][0]["message"]['content']


print(test_translation("Good morning, did you sleep well?"))

# for sentence in japanese_sentences:
#     prompt = f"Japanese: {sentence}\nEnglish: /no_think"
#     result = llm.create_chat_completion(
#         messages=[
#             {"role": "system", "content": "You are a translator. Translate to English only. No explanations."},
#             {"role": "user", "content": f"/no_think Translate to English: {sentence}"}
#         ],
#         max_tokens=100,
#         stop=["\n"],
#         repeat_penalty=1.3
#     )
#     print(f"JP: {sentence}")
#     print(result)
#     print()
