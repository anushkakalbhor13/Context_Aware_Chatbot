from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict
import os

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from src.inference.generate import Chatbot
from src.memory.memory import ConversationMemoryBuffer
from src.utils.intent import is_greeting, is_definition_query, is_general_knowledge
from src.rag.wiki import get_wikipedia_summary

app = FastAPI(title="Context-Aware Chatbot API")

# Load model (use fine-tuned path if exists, else fallback to base)
MODEL_DIR = os.environ.get("CHATBOT_MODEL_DIR", "models/gpt2-cornell")
TOKENIZER_DIR = os.environ.get("CHATBOT_TOKENIZER_DIR", "models/tokenizer")

try:
    bot = Chatbot(model_path=MODEL_DIR, tokenizer_path=TOKENIZER_DIR)
except Exception:
    # Fallback to base gpt2 if fine-tuned model not present
    bot = Chatbot(model_path="gpt2")

# Per-session memory store
memories: Dict[str, ConversationMemoryBuffer] = {}
DEFAULT_CONTEXT_TURNS = int(os.environ.get("CHATBOT_CONTEXT_TURNS", 4))

# Static frontend
STATIC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    session_id: str
    response: str


class ResetRequest(BaseModel):
    session_id: str


def get_memory(session_id: str) -> ConversationMemoryBuffer:
    if session_id not in memories:
        memories[session_id] = ConversationMemoryBuffer(max_turns=DEFAULT_CONTEXT_TURNS)
    return memories[session_id]


@app.get("/")
async def root():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    text = (req.message or "").strip()
    # Rule-based intents for high-precision responses in simple English
    if is_greeting(text):
        reply = "Hi! How can I help you today?"
        mem = get_memory(req.session_id)
        mem.add_user(text)
        mem.add_assistant(reply)
        return ChatResponse(session_id=req.session_id, response=reply)
    if is_definition_query(text) or is_general_knowledge(text):
        summary = get_wikipedia_summary(text)
        if summary:
            mem = get_memory(req.session_id)
            mem.add_user(text)
            mem.add_assistant(summary)
            return ChatResponse(session_id=req.session_id, response=summary)
    # Fallback to generative chat
    mem = get_memory(req.session_id)
    reply = bot.generate(mem, text)
    return ChatResponse(session_id=req.session_id, response=reply)


@app.post("/reset")
async def reset(req: ResetRequest):
    mem = get_memory(req.session_id)
    mem.reset()
    return {"status": "ok"}
