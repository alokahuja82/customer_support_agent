# 🤖 Customer Support Agent

An intelligent customer support agent built with **RAG + LangGraph + Groq** that answers questions from product documentation, detects user intent, escalates to humans when needed, and logs knowledge gaps for continuous improvement.

---

## ✨ Features

- 📚 **RAG Pipeline** — answers questions grounded in your product docs
- 🧠 **Intent Classification** — detects general, billing, complaint, escalation
- 🔀 **Agentic Routing** — LangGraph decides what to do based on intent
- 🚨 **Smart Escalation** — routes frustrated users to human support
- 📊 **Confidence Scoring** — knows when it doesn't know
- 📝 **Gap Logger** — logs unanswered questions for doc improvement
- 💬 **Chat UI** — clean Streamlit interface
- ⚡ **FastAPI Backend** — production-ready REST API

---

## 🏗️ Architecture
```
User Message
     │
     ▼
[Intent Classifier]  ← Groq LLM
     │
     ▼
[LangGraph Orchestrator]
     │
  ┌──┴──────────────────┐
  ▼                     ▼
[RAG Node]        [Escalation Node]
ChromaDB +        Human support
Groq LLM          message
  │                     │
  └──────────┬──────────┘
             ▼
      [Response + Sources]
             │
             ▼
      [Gap Logger]
      gap_log.json
```

---

## 🛠️ Tech Stack

| Layer | Tool |
|---|---|
| LLM | Groq (Llama 3.1 8B) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector DB | ChromaDB (local) |
| Orchestration | LangGraph |
| Framework | LangChain |
| API | FastAPI |
| UI | Streamlit |

> 💡 Fully open source — zero API costs except Groq free tier

---

## 📁 Project Structure
```
customer-support-agent/
├── data/
│   └── docs/              # Product documentation files
├── ingestion/
│   └── ingest.py          # Doc loading, chunking, embedding
├── agent/
│   ├── tools.py           # RAG tool, confidence scoring, gap logger
│   ├── graph.py           # LangGraph orchestrator
│   └── memory.py          # Conversation memory
├── api/
│   └── main.py            # FastAPI backend
├── ui/
│   └── app.py             # Streamlit chat UI
├── config.py              # Settings and environment variables
├── requirements.txt
└── .env.example
```

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/alokahuja82/customer-support-agent.git
cd customer-support-agent
```

### 2. Create virtual environment
```bash
python -m venv .venv

# Mac/Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up environment variables
```bash
cp .env.example .env
# Add your Groq API key to .env
```

Get your free Groq API key at [console.groq.com](https://console.groq.com)

### 5. Add your product docs

Drop any `.pdf`, `.txt`, or `.md` files into `data/docs/`

### 6. Run ingestion
```bash
python ingestion/ingest.py
```

### 7. Start the API
```bash
uvicorn api.main:app --reload --port 8000
```

### 8. Start the UI
```bash
streamlit run ui/app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser. 🎉

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Health check |
| GET | `/health` | Detailed health check |
| POST | `/chat` | Send a message |
| GET | `/history` | Get conversation history |
| POST | `/clear` | Clear conversation history |
| GET | `/gaps` | View unanswered questions |

### Example request
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "How do I reset my password?"}'
```

### Example response
```json
{
  "answer": "To reset your password, go to the login page and click Forgot Password...",
  "intent": "general",
  "sources": ["faq.txt"],
  "escalated": false
}
```

---

## 💡 How It Works

### 1. Document Ingestion
Product docs are loaded, split into 500-token chunks with 100-token overlap, embedded using `all-MiniLM-L6-v2`, and stored in ChromaDB.

### 2. Intent Classification
Every user message is classified by Groq into: `general`, `billing`, `complaint`, or `escalate`.

### 3. Agentic Routing
LangGraph routes complaints and escalation requests to the escalation node, everything else to the RAG node.

### 4. RAG Retrieval
ChromaDB finds the top 3 most semantically similar chunks. Confidence is scored — low confidence triggers fallback instead of hallucination.

### 5. Gap Logging
Unanswered questions are logged to `gap_log.json` creating a feedback loop to improve doc coverage.

---