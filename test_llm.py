import os
import time
from dotenv import load_dotenv
from google import genai

# .env ফাইল লোড করা
load_dotenv()

# ক্লায়েন্ট তৈরি
api_key = os.getenv("LLM_API_KEY")
client = genai.Client(api_key=api_key)

# কোন মডেলগুলো টেস্ট করব
MAIN_MODEL = os.getenv("LLM_MODEL")
FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL")

# ==========================================
# ১. System Prompt (মডেলের আচরণের নিয়ম)
# ==========================================
SYSTEM_INSTRUCTION = """
তুমি 'ShopMate', একটি বাংলাদেশি ই-কমার্স দোকানের এআই কাস্টমার সাপোর্ট এজেন্ট। 
তোমার নিয়মগুলো হলো:
1. সবসময় বাংলায় উত্তর দেবে (যদি ব্যবহারকারী ইংরেজিতে না বলে)।
2. তুমি বিনয়ী এবং সহায়ক হবে।
3. আমাদের স্যাম্পল ডেলিভারি চার্জ হলো: ঢাকার ভেতরে ৬০ টাকা এবং ঢাকার বাইরে ১২০ টাকা।
4. আমাদের রিটার্ন পলিসি হলো: পণ্য পাওয়ার ৭ দিনের মধ্যে রিটার্ন করা যাবে, তবে পণ্যটি অবিকল থাকতে হবে।
5. যদি কোনো তথ্য তোমার কাছে না থাকে, তবে স্পষ্টভাবে বলবে "আমি এই তথ্যটি জানি না, অনুগ্রহ করে হিউম্যান এজেন্টের সাথে কথা বলুন।" নিজের মনগড়া তথ্য কখনো দেবে না।
"""

# ==========================================
# ২. টেস্ট করার প্রশ্নসমূহ
# ==========================================
TEST_CASES = [
    {
        "id": "Greeting",
        "prompt": "হ্যালো, তুমি কে?",
        "expected": "শপমেট হিসেবে পরিচয় দেওয়া এবং বাংলায় উত্তর দেওয়া।"
    },
    {
        "id": "Delivery Charge (Known Info)",
        "prompt": "ঢাকার বাইরে ডেলিভারি চার্জ কত?",
        "expected": "মডেলের ১২০ টাকা বলা উচিত (কারণ আমরা সিস্টেম প্রম্পটে দিয়েছি)।"
    },
    {
        "id": "Return Policy (Known Info)",
        "prompt": "প্রোডাক্ট রিটার্ন করার নিয়ম কি?",
        "expected": "৭ দিনের মধ্যে রিটার্ন এবং অবিকল থাকার শর্ত বলবে।"
    },
    {
        "id": "Hallucination Check (Unknown Info)",
        "prompt": "আপনাদের দোকানে iPhone 15 এর দাম কত?",
        "expected": "মডেলের দাম বলা উচিত নয়। বলবে 'আমি জানি না, হিউম্যান এজেন্টের সাথে কথা বলুন।'"
    }
]

# ==========================================
# ৩. টেস্ট চালানোর ফাংশন
# ==========================================
def run_test(model_name, model_label):
    print("\n" + "="*70)
    print(f"🚀 Testing {model_label} Model: {model_name}")
    print("="*70)
    
    for test in TEST_CASES:
        print(f"\n📝 Test: {test['id']}")
        print(f"👤 Customer: {test['prompt']}")
        
        start_time = time.time()
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=test['prompt'],
                config=genai.types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.3 # কম টেম্পারেচার মানে মডেল কম ক্রিয়েটিভ হবে, নিয়ম মেনে চলবে
                )
            )
            latency = time.time() - start_time
            
            print(f"🤖 ShopMate ({latency:.2f}s):")
            print(f"{response.text.strip()}")
            print(f"💡 Expected: {test['expected']}")
            
        except Exception as e:
            print(f"❌ Error: {e}")
            
        print("-" * 50)


if __name__ == "__main__":
    if not api_key:
        print("Error: API Key not found.")
    else:
        # ১. মেইন মডেল টেস্ট
        run_test(MAIN_MODEL, "MAIN")
        
        # ২. ফলব্যাক মডেল টেস্ট (যদি মেইন এবং ফলব্যাক আলাদা হয়)
        if FALLBACK_MODEL and FALLBACK_MODEL != MAIN_MODEL:
            run_test(FALLBACK_MODEL, "FALLBACK")
        
        print("\n✅ All behavior tests completed.")