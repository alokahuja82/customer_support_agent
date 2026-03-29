# RAG, escalation, gap logger tools
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
from datetime import datetime
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from config import *


# ── 1. Load Vectorstore ───────────────────────────────────────────────────────

def load_vectorstore():
    """
    Connects to existing ChromaDB on disk.
    Uses same embedding model as ingestion — must match exactly.
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    vectorstore = Chroma(
        collection_name=CHROMA_COLLECTION,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR
    )
    return vectorstore


# ── 2. Retrieve Relevant Chunks ───────────────────────────────────────────────

def retrieve_chunks(query: str, k: int = 3) -> list:
    """
    Finds top k chunks most relevant to the user query.
    """
    vectorstore = load_vectorstore()
    results = vectorstore.similarity_search(query, k=k)
    return results


# ── 3. Format Chunks into Context ────────────────────────────────────────────

def format_context(chunks: list) -> str:
    """
    Joins retrieved chunks into one context string.
    Adds source info so the LLM can cite where it got the answer.
    """
    context_parts = []

    for i, chunk in enumerate(chunks):
        source = chunk.metadata.get("source", "unknown")
        content = chunk.page_content
        context_parts.append(f"[Source {i+1}: {source}]\n{content}")

    return "\n\n".join(context_parts)


# ── 4. Generate Answer Using Groq ────────────────────────────────────────────

def rag_tool(query: str) -> dict:
    """
    Main RAG function:
    1. Retrieve relevant chunks from ChromaDB
    2. Format them as context
    3. Send context + question to Groq
    4. Return answer + sources
    """

    # Step 1 — retrieve
    chunks = retrieve_chunks(query, k=3)

    # Step 2 — format context
    context = format_context(chunks)

    # Step 3 — build prompt
    prompt = ChatPromptTemplate.from_template("""
You are a helpful customer support agent for TechCare Pro.
Answer the user's question using ONLY the context provided below.
If the answer is not in the context, say "I don't have enough information to answer that."
Always be polite, clear and concise.
Mention which source you got the answer from.

Context:
{context}

User Question:
{question}

Answer:
""")

    # Step 4 — load Groq LLM
    llm = ChatGroq(
        api_key=GROQ_API_KEY,
        model_name=GROQ_MODEL,
        temperature=0.2  # low = more factual, less creative
    )

    # Step 5 — chain prompt + llm and invoke
    chain = prompt | llm
    response = chain.invoke({
        "context": context,
        "question": query
    })

    # Step 6 — extract sources from chunks
    sources = list(set([
        chunk.metadata.get("source", "unknown")
        for chunk in chunks
    ]))

    return {
        "answer": response.content,
        "sources": sources,
        "chunks_used": len(chunks)
    }


# ── 5. Test ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_questions = [
        "How do I reset my password?",
        "What is the refund policy?",
        "My CSV import failed what do I do?"
    ]

    for question in test_questions:
        print(f"\n{'='*60}")
        print(f"❓ Question: {question}")
        print(f"{'='*60}")

        result = rag_tool(question)

        print(f"✅ Answer:\n{result['answer']}")
        print(f"\n📚 Sources: {result['sources']}")
        print(f"🔢 Chunks used: {result['chunks_used']}")


# ── Additional functions ───────────────────────────────────────────────────

def rag_tool_with_confidence(query: str) -> dict:
    """
    Enhanced RAG tool that also returns a confidence score.
    Confidence is based on how similar the retrieved chunks are to the query.
    """
    vectorstore = load_vectorstore()

    # similarity_search_with_score returns (document, score) tuples
    # Lower score = more similar in ChromaDB (it uses distance not similarity)
    results_with_scores = vectorstore.similarity_search_with_score(query, k=3)

    if not results_with_scores:
        return {
            "answer": None,
            "sources": [],
            "chunks_used": 0,
            "confidence": 0.0,
            "low_confidence": True
        }

    # Extract chunks and scores separately
    chunks = [doc for doc, score in results_with_scores]
    scores = [score for doc, score in results_with_scores]

    # Average distance score — lower is better in ChromaDB
    avg_score = sum(scores) / len(scores)

    # Convert distance to confidence (0 to 1)
    # Distance of 0 = perfect match = confidence 1.0
    # Distance of 2 = no match = confidence 0.0
    confidence = max(0.0, 1.0 - (avg_score / 2.0))

    print(f"📊 Retrieval confidence: {confidence:.2f} (avg distance: {avg_score:.2f})")

    # Threshold — if confidence below 0.3, we don't trust the answer
    LOW_CONFIDENCE_THRESHOLD = 0.3

    if confidence < LOW_CONFIDENCE_THRESHOLD:
        return {
            "answer": None,
            "sources": [],
            "chunks_used": len(chunks),
            "confidence": confidence,
            "low_confidence": True
        }

    # High confidence — generate answer normally
    context = format_context(chunks)

    prompt = ChatPromptTemplate.from_template("""
You are a helpful customer support agent for TechCare Pro.
Answer the user's question using ONLY the context provided below.
If the answer is not in the context, say "I don't have enough information to answer that."
Always be polite, clear and concise.
Mention which source you got the answer from.

Context:
{context}

User Question:
{question}

Answer:
""")

    llm = ChatGroq(
        api_key=GROQ_API_KEY,
        model_name=GROQ_MODEL,
        temperature=0.2
    )

    chain = prompt | llm
    response = chain.invoke({
        "context": context,
        "question": query
    })

    sources = list(set([
        chunk.metadata.get("source", "unknown")
        for chunk in chunks
    ]))

    return {
        "answer": response.content,
        "sources": sources,
        "chunks_used": len(chunks),
        "confidence": confidence,
        "low_confidence": False
    }


def log_gap(query: str, confidence: float):
    """
    Logs unanswered questions to gap_log.json.
    This file becomes your roadmap for improving docs.
    """
    gap_log_path = "gap_log.json"

    # Load existing log if it exists
    if os.path.exists(gap_log_path):
        with open(gap_log_path, "r") as f:
            gap_log = json.load(f)
    else:
        gap_log = []

    # Add new entry
    gap_log.append({
        "timestamp": datetime.now().isoformat(),
        "query": query,
        "confidence": round(confidence, 3),
        "status": "unanswered"
    })

    # Save back to file
    with open(gap_log_path, "w") as f:
        json.dump(gap_log, f, indent=2)

    print(f"📝 Gap logged: '{query}' (confidence: {confidence:.2f})")