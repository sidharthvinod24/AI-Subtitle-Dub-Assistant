def test_llm_load(
    llm_model_name: str = "unsloth/Qwen3-4B-Instruct-2507-GGUF",
    llm_filename: str = "Qwen3-4B-Instruct-2507-Q4_0.gguf"
):
    from pathlib import Path
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama

    print("=" * 50)
    print("Step 1: Resolving model path...")

    model_path = hf_hub_download(repo_id=llm_model_name, filename=llm_filename)
    print(f"  Path   : {model_path}")
    print(f"  Size   : {Path(model_path).stat().st_size / 1e9:.2f} GB")
    print(f"  Exists : {Path(model_path).exists()}")

    print("\nStep 2: Loading model into llama-cpp...")
    try:
        llm = Llama(
            model_path=model_path,
            n_gpu_layers=-1,
            n_ctx=512,        # small ctx just for testing
            seed=42,
            verbose=True      # shows gguf metadata if load succeeds
        )
        print("  ✓ Model loaded successfully!")
    except Exception as e:
        print(f"  ✗ Model failed to load: {e}")
        return

    print("\nStep 3: Running a test inference...")
    try:
        response = llm.create_chat_completion(
            messages=[
                {"role": "user", "content": "Reply with only: hello world"}
            ],
            max_tokens=20,
            temperature=0.0,
        )
        reply = response["choices"][0]["message"]["content"].strip()
        print(f"  ✓ Model replied: {reply!r}")
    except Exception as e:
        print(f"  ✗ Inference failed: {e}")
        return

    print("\n" + "=" * 50)
    print("All checks passed — model is working correctly.")


if __name__ == "__main__":
    test_llm_load()
