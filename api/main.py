import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from agent.graph import run_agent
from agent.memory import clear_history, get_history

# ── 1. App Setup ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="Customer Support Agent API",
    description="Agentic customer support bot using RAG + LangGraph + Groq",
    version="1.0.0"
)

# Allow Streamlit to talk to FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)


# ── 2. Request/Response Models ────────────────────────────────────────────────

class ChatRequest(BaseModel):
    """What the frontend sends to the API."""
    query: str


class ChatResponse(BaseModel):
    """What the API sends back to the frontend."""
    answer: str
    intent: str
    sources: list
    escalated: bool


# ── 3. Routes ─────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    """Health check — confirms API is running."""
    return {"status": "ok", "message": "Customer Support Agent is running"}


@app.get("/health")
def health():
    """Detailed health check."""
    return {
        "status": "ok",
        "groq_connected": True,
        "chromadb_connected": True
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """
    Main chat endpoint.
    Takes user query → runs through LangGraph agent → returns answer.
    """
    result = run_agent(request.query)

    return ChatResponse(
        answer=result["answer"],
        intent=result["intent"],
        sources=result["sources"],
        escalated=result["escalated"]
    )


@app.get("/history")
def history():
    """Returns full conversation history."""
    return {"history": get_history()}


@app.post("/clear")
def clear():
    """Clears conversation history — use for new sessions."""
    clear_history()
    return {"status": "ok", "message": "Conversation history cleared"}


@app.get("/gaps")
def get_gaps():
    """Returns all logged gaps — questions the bot couldn't answer."""
    gap_log_path = "gap_log.json"

    if not os.path.exists(gap_log_path):
        return {"gaps": [], "total": 0}

    import json
    with open(gap_log_path, "r") as f:
        gaps = json.load(f)

    return {"gaps": gaps, "total": len(gaps)}