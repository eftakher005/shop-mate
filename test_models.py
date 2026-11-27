import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import errors

# .env ফাইল থেকে ভেরিয়েবল লোড করা
load_dotenv()

# টেস্ট করার জন্য মডেলের লিস্ট (তোমার ফ্রি টিয়ারে যেগুলো পাওয়া উচিত)
MODELS_TO_TEST = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
    "gemini-1.5-flash-lite",
    "gemini-3.8-flash-lite"
    
]

# টেস্ট করার জন্য প্রশ্ন (বাংলায়)
TEST_PROMPT = "একটি ই-কমার্স দোকানে ডেলিভারি চার্জ সাধারণত কেমন হয়? খুব সংক্ষেপে বাংলায় উত্তর দাও।"

def test_all_models():
    print("=" * 60)
    print("ShopMate - Gemini Model Comparison Test")
    print("=" * 60)
    
    # .env থেকে API Key নেওয়া
    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        print("[FAILED] LLM_API_KEY not found in .env file.")
        return

    # ক্লায়েন্ট তৈরি (একবারই, সব মডেলের জন্য ব্যবহার হবে)
    client = genai.Client(api_key=api_key)
    
    results = []
    
    for model_name in MODELS_TO_TEST:
        print(f"\nTesting model: {model_name} ...", end=" ", flush=True)
        
        try:
            start_time = time.time()
            
            # API কল
            response = client.models.generate_content(
                model=model_name,
                contents=TEST_PROMPT
            )
            
            end_time = time.time()
            latency = end_time - start_time
            
            # উত্তর চেক করা
            if response.text:
                answer_preview = response.text.replace("\n", " ")[:80] + "..."
                results.append({
                    "model": model_name,
                    "status": "SUCCESS",
                    "latency": f"{latency:.2f}s",
                    "answer": answer_preview
                })
                print(f"OK ({latency:.2f}s)")
            else:
                results.append({
                    "model": model_name,
                    "status": "EMPTY RESPONSE",
                    "latency": f"{latency:.2f}s",
                    "answer": "N/A"
                })
                print("EMPTY RESPONSE")
                
        except errors.APIError as e:
            # API থেকে নির্দিষ্ট এরর (যেমন মডেল না পাওয়া, কোটা শেষ)
            results.append({
                "model": model_name,
                "status": f"API ERROR ({e.code})",
                "latency": "N/A",
                "answer": str(e.message)[:50]
            })
            print(f"API ERROR ({e.code})")
        except Exception as e:
            # অন্য যেকোনো এরর
            results.append({
                "model": model_name,
                "status": "FAILED",
                "latency": "N/A",
                "answer": str(e)[:50]
            })
            print("FAILED")
    
    # রিপোর্ট প্রিন্ট করা
    print("\n" + "=" * 60)
    print("FINAL REPORT")
    print("=" * 60)
    print(f"{'Model':<28} | {'Status':<18} | {'Latency':<8} | Answer Preview")
    print("-" * 80)
    for r in results:
        print(f"{r['model']:<28} | {r['status']:<18} | {r['latency']:<8} | {r['answer']}")
    
    # সফল মডেলগুলোর তালিকা
    successful = [r for r in results if r['status'] == 'SUCCESS']
    print("\n" + "=" * 60)
    if successful:
        print(f"✅ {len(successful)} model(s) are working!")
        print("You can use one of these in your .env file:")
        for s in successful:
            print(f"   - {s['model']} (Latency: {s['latency']})")
    else:
        print("❌ No models worked. Please check your API key and internet connection.")
    print("=" * 60)

if __name__ == "__main__":
    test_all_models()