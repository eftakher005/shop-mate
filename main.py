import os
import json
import logging
from datetime import datetime
from typing import List
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from google import genai
from google.genai import types

# .env ফাইল লোড করা
load_dotenv()

# ==========================================
# ১. লগিং সেটআপ
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("shopmate.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("ShopMate")

app = FastAPI(title="ShopMate API")

# ==========================================
# ২. CORS সেটআপ 
# ==========================================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Gemini ক্লায়েন্ট
api_key = os.getenv("LLM_API_KEY")
client = genai.Client(api_key=api_key)

MAIN_MODEL = os.getenv("LLM_MODEL")
FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL")

# .md ফাইল থেকে নিয়ম পড়া
with open("shop_knowledge.md", "r", encoding="utf-8") as file:
    SYSTEM_INSTRUCTION = file.read()

# ==========================================
# ৩. JSON ফাইল থেকে ডেটা লোড করা
# ==========================================
def load_mock_data():
    """mock_data.json ফাইল থেকে ডেটা পড়ে।"""
    with open("mock_data.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["orders"], data["products"]

# সার্ভার চালু হওয়ার সময় ডেটা লোড হবে
MOCK_ORDERS, MOCK_PRODUCTS = load_mock_data()

# ==========================================
# ৪. ডেটা মডেল
# ==========================================
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=500)
    history: List[ChatMessage] = []

# ==========================================
# ৫. টুল ফাংশনসমূহ
# ==========================================

def get_order_status(order_id: str, verification_name: str = "") -> str:
    logger.info(f"Tool called: get_order_status for ID: {order_id}, Verification: {verification_name}")
    
    order = MOCK_ORDERS.get(order_id.upper())
    if not order:
        return "ERROR: Order not found in the database. DO NOT invent any dates. Tell the customer the order ID does not exist."

    if not verification_name:
        return f"Order found. The customer name is {order['customer']}. Ask the customer to provide the first 3 letters of their name for security verification."

    if verification_name.lower() in order['customer'].lower():
        return f"Verification successful. Order ID: {order_id}, Item: {order['item']}, Status: {order['status']}, Expected Date: {order['date']}"
    else:
        return "Verification failed. The name does not match our records. Tell the customer they must contact a human agent for security reasons."

def search_products(category: str = "", max_price: int = 999999) -> str:
    logger.info(f"Tool called: search_products (Category: {category}, Max Price: {max_price})")
    if max_price <= 0:
        max_price = 999999
        
    results = []
    for product in MOCK_PRODUCTS:
        if product["stock"] and product["price"] <= max_price:
            if category == "":
                results.append(product)
            elif category.lower() in product["category"].lower() or category.lower() in product["name"].lower():
                results.append(product)
    
    if not results:
        return "No products found matching your criteria."
    
    return json.dumps(results, ensure_ascii=False)

def create_support_ticket(issue_description: str, customer_name: str = "Unknown") -> str:
    logger.info(f"Tool called: create_support_ticket. Issue: {issue_description}")
    ticket_id = f"TKT-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    ticket_data = {
        "ticket_id": ticket_id,
        "customer": customer_name,
        "issue": issue_description,
        "status": "Open",
        "created_at": datetime.now().isoformat()
    }
    
    with open("support_tickets.txt", "a", encoding="utf-8") as f:
        f.write(json.dumps(ticket_data, ensure_ascii=False) + "\n")
        
    return f"System Note: A support ticket has been successfully created with ID {ticket_id}. Please inform the customer that a human agent will contact them soon."

# ==========================================
# ৬. এন্ডপয়েন্ট
# ==========================================
@app.get("/health")
def health_check():
    return {"status": "ok", "message": "ShopMate is running!"}

@app.post("/chat")
def chat_with_shopmate(request: ChatRequest):
    logger.info(f"New message received: {request.message}")
    
    contents = []
    for msg in request.history:
        role = "user" if msg.role == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg.content)]))
    
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=request.message)]))
    
    try:
        response = client.models.generate_content(
            model=MAIN_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.3,
                tools=[get_order_status, search_products, create_support_ticket]
            )
        )
        return {
            "status": "success",
            "model_used": MAIN_MODEL,
            "user_message": request.message,
            "shopmate_answer": response.text
        }
    except Exception as e:
        logger.warning(f"Main model failed: {str(e)}. Trying fallback.")
        try:
            response = client.models.generate_content(
                model=FALLBACK_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.3,
                    tools=[get_order_status, search_products, create_support_ticket]
                )
            )
            return {
                "status": "success (fallback)",
                "model_used": FALLBACK_MODEL,
                "user_message": request.message,
                "shopmate_answer": response.text
            }
        except Exception as e2:
            logger.error(f"Both models failed. Main: {str(e)} | Fallback: {str(e2)}")
            return {
                "status": "error",
                "message": f"Main: {str(e)} | Fallback: {str(e2)}"
            }