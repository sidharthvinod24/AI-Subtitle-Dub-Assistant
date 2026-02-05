import os
import sys
from ragmodel import FreeVideoRAGSystem


def check_prerequisites():
    """Check if required files exist."""
    issues = []
    
    if not os.path.exists("TRANSCRIPTION"):
        issues.append("❌ TRANSCRIPTION folder not found")
    else:
        json_files = [f for f in os.listdir("TRANSCRIPTION") if f.endswith('.json')]
        if not json_files:
            issues.append("❌ No transcription JSON files found")
        else:
            print(f"✓ Found {len(json_files)} transcription file(s)")
    
    # Check for HF token (optional but recommended)
    hf_token = os.getenv("HF_API_TOKEN")
    if not hf_token:
        print("ℹ️  No HF_API_TOKEN set (optional)")
        print("   Get free token at: https://huggingface.co/settings/tokens")
        print("   Without token, you may hit rate limits faster")
    else:
        print("✓ HuggingFace token found")
    
    return issues


def quick_test():
    """Run a quick test of the free RAG system."""
    print("="*60)
    print("FREE VIDEO RAG SYSTEM - QUICK TEST")
    print("No paid APIs required!")
    print("="*60)
    
    # Check prerequisites
    print("\nChecking prerequisites...")
    issues = check_prerequisites()
    
    if issues:
        print("\n⚠ Issues found:")
        for issue in issues:
            print(f"  {issue}")
        print("\nPlease fix these issues before running.")
        return
    
    print("\n✓ All prerequisites met!\n")
    
    # Choose method
    print("-"*60)
    print("How do you want to run the test?")
    print("1. HuggingFace Inference API (fast, free tier, online)")
    print("2. Local model (one-time download ~7GB, unlimited, offline)")
    print("-"*60)
    
    choice = input("\nChoose (1 or 2, default=1): ").strip() or "1"
    
    use_local = (choice == "2")
    
    if use_local:
        print("\n⚠️  Note: First run will download ~7GB model")
        print("This may take 10-20 minutes depending on internet speed.")
        confirm = input("Continue with local model? (y/n): ").strip().lower()
        if confirm != 'y':
            print("Switching to API mode...")
            use_local = False
    
    # Initialize RAG system
    print("\n" + "-"*60)
    print("Initializing FREE RAG system...")
    print("-"*60)
    
    try:
        rag = FreeVideoRAGSystem(
            embedding_model_name="all-MiniLM-L6-v2",
            llm_model_name="mistralai/Mistral-7B-Instruct-v0.2",
            use_local_llm=use_local
        )
        
        # Load transcriptions
        rag.load_transcriptions("TRANSCRIPTION")
        
        # Create embeddings
        rag.create_embeddings()
        
        # Build index
        rag.build_vector_index()
        
        print("\n✓ RAG system initialized successfully!\n")
        
        # Test with a simple question
        print("="*60)
        print("TESTING WITH SAMPLE QUESTION")
        print("="*60)
        
        test_question = "What is this video about?"
        print(f"\nQuestion: {test_question}")
        print("-"*60)
        
        result = rag.answer_question(test_question, top_k=3)
        
        print(f"\nAnswer:\n{result['answer']}\n")
        
        print("-"*60)
        print(f"Retrieved {len(result['retrieved_segments'])} relevant segments:")
        for i, seg in enumerate(result['retrieved_segments'], 1):
            print(f"\n{i}. [{seg['timestamp']}] from {seg['file_name']}")
            print(f"   {seg['text'][:150]}...")
        
        print("\n" + "="*60)
        print("✓ TEST SUCCESSFUL!")
        print("="*60)
        print("\n🎉 Your FREE RAG system is working!")
        print("\nNext steps:")
        print("  1. Run 'python free_rag_system.py' for full interactive mode")
        print("  2. Read FREE_HUGGINGFACE_GUIDE.md for optimization tips")
        print("  3. No costs, no limits - enjoy!")
        
        # Offer interactive mode
        print("\n")
        interactive = input("Start interactive Q&A now? (y/n): ").strip().lower()
        if interactive == 'y':
            rag.interactive_qa()
        
    except Exception as e:
        print(f"\n❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()
        
        print("\n💡 Troubleshooting tips:")
        print("  - If 'rate limit' error: get free HF token or use local model")
        print("  - If 'memory' error: use API instead of local model")
        print("  - If 'import' error: pip install transformers accelerate")
        
        sys.exit(1)


if __name__ == "__main__":
    quick_test()