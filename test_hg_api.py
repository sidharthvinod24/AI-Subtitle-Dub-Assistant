import os
from huggingface_hub import InferenceClient

print("="*60)
print("HUGGINGFACE API TOKEN TEST")
print("="*60)

# Check if token exists
token = os.getenv("HF_API_TOKEN")

if not token:
    print("\n❌ NO TOKEN FOUND")
    print("Token is NOT set in environment variables")
    print("\nTo set it:")
    print("  PowerShell: $env:HF_API_TOKEN='your_token'")
    print("  CMD: set HF_API_TOKEN=your_token")
else:
    print(f"\n✓ Token found: {token[:10]}...{token[-4:]}")
    print(f"  Length: {len(token)} characters")
    
    # Test the token
    print("\n" + "-"*60)
    print("Testing token with HuggingFace API...")
    print("-"*60)
    
    try:
        client = InferenceClient(token=token)
        
        # Try a simple request with FLAN-T5
        print("\nTrying: google/flan-t5-base")
        response = client.text_generation(
            "What is 2+2?",
            model="google/flan-t5-base",
            max_new_tokens=10
        )
        
        print(f"✓ SUCCESS! Response: {response}")
        print(f"\n✓ Your token is WORKING!")
        
    except Exception as e:
        error = str(e)
        print(f"\n❌ ERROR: {error}")
        
        # Print full error for debugging
        import traceback
        print("\nFull error details:")
        traceback.print_exc()
        
        if "401" in error or "token" in error.lower():
            print("\n❌ Your token is INVALID")
            print("Get a new one at: https://huggingface.co/settings/tokens")
        elif "503" in error or "loading" in error.lower():
            print("\n⚠️  Model is loading, try again in 30 seconds")
        elif "rate" in error.lower():
            print("\n⚠️  Rate limit reached")
        elif not error.strip():
            print("\n⚠️  EMPTY ERROR - HuggingFace API is returning nothing")
            print("This means the API is broken/down right now")
        else:
            print("\n⚠️  Unknown error - HuggingFace API might be down")

print("\n" + "="*60)