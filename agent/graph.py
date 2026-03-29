# LangGraph orchestrator
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent.tools import rag_tool, rag_tool_with_confidence, log_gap, load_vectorstore
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from agent.tools import rag_tool, load_vectorstore
from agent.memory import add_message, get_history_as_string
from config import *


# ── 1. Define State ───────────────────────────────────────────────────────────

class AgentState(TypedDict):
    """
    State is shared across all nodes in the graph.
    Every node can read and update this.
    """
    query: str           # user's question
    intent: str          # classified intent
    answer: str          # final answer
    sources: list        # source documents
    should_escalate: bool  # whether to escalate to human


# ── 2. Load LLM (once, reused across nodes) ───────────────────────────────────

llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model_name=GROQ_MODEL,
    temperature=0.2
)

# Load vectorstore once — avoids reloading model 3 times like before
vectorstore = load_vectorstore()


# ── 3. Node 1 — Classify Intent ───────────────────────────────────────────────

def classify_intent(state: AgentState) -> AgentState:
    """
    Classifies the user query into one of these intents:
    - general     → normal support question, use RAG
    - billing     → payment/invoice question, use RAG
    - complaint   → angry user, escalate to human
    - escalate    → explicitly asks for human agent
    """
    query = state["query"]

    prompt = f"""
Classify the following customer support message into exactly one of these categories:
- general
- billing  
- complaint
- escalate

Rules:
- complaint: user is angry, frustrated, or using negative language
- escalate: user explicitly asks for a human, manager, or real agent
- billing: question about payments, invoices, refunds, pricing
- general: everything else

Message: "{query}"

Respond with only the category name, nothing else.
"""

    response = llm.invoke(prompt)
    intent = response.content.strip().lower()

    # Fallback if LLM returns unexpected value
    valid_intents = ["general", "billing", "complaint", "escalate"]
    if intent not in valid_intents:
        intent = "general"

    print(f"🎯 Intent classified: {intent}")

    return {**state, "intent": intent}


# ── 4. Node 2 — Route Decision ────────────────────────────────────────────────

def route(state: AgentState) -> str:
    """
    Decides which node to go to next based on intent.
    This is a conditional edge in LangGraph.
    Returns the name of the next node.
    """
    intent = state["intent"]

    if intent in ["complaint", "escalate"]:
        return "escalate_node"
    else:
        return "rag_node"


# ── 5. Node 3 — RAG Node ─────────────────────────────────────────────────────

def rag_node(state: AgentState) -> AgentState:
    """
    Retrieves relevant chunks and generates answer using Groq.
    Uses conversation history for context.
    """
    query = state["query"]
    history = get_history_as_string()

    # Get answer from RAG tool
    result = rag_tool(query)

    answer = result["answer"]
    sources = result["sources"]

    # Save to memory
    add_message("user", query)
    add_message("assistant", answer)

    print(f"✅ RAG answer generated")

    return {
        **state,
        "answer": answer,
        "sources": sources,
        "should_escalate": False
    }


# ── 6. Node 4 — Escalation Node ──────────────────────────────────────────────

def escalate_node(state: AgentState) -> AgentState:
    """
    Handles complaints and escalation requests.
    Gives a empathetic response and directs to human support.
    """
    query = state["query"]
    intent = state["intent"]

    if intent == "complaint":
        answer = """I'm really sorry to hear you're having this experience. 
That's not the level of service we aim to provide.

I'm connecting you with a senior support specialist who can 
personally look into this for you.

📞 Phone: 1-800-456-7890 (Mon-Fri, 9am-6pm EST)
📧 Email: support@techcarepro.com
💬 Live Chat: Available on our website

A human agent will prioritize your case. We apologize for 
the inconvenience."""

    else:  # escalate intent
        answer = """Of course! I'll connect you with a human agent right away.

📞 Phone: 1-800-456-7890 (Mon-Fri, 9am-6pm EST)  
📧 Email: support@techcarepro.com
💬 Live Chat: Available on our website

Average wait time is under 5 minutes. Is there anything 
else I can help you with while you wait?"""

    # Save to memory
    add_message("user", query)
    add_message("assistant", answer)

    print(f"🚨 Escalated to human support")

    return {
        **state,
        "answer": answer,
        "sources": [],
        "should_escalate": True
    }

# ── Add this new node after escalate_node ─────────────────────────────────────

def rag_node(state: AgentState) -> AgentState:
    """
    Updated RAG node — uses confidence scoring.
    Routes to fallback if confidence is too low.
    """
    query = state["query"]

    # Use enhanced RAG tool with confidence
    result = rag_tool_with_confidence(query)

    if result["low_confidence"]:
        # Log the gap
        log_gap(query, result["confidence"])

        fallback_answer = """I'm sorry, I don't have enough information 
in my knowledge base to answer that question accurately.

To get the right answer, please reach out to our support team:
📞 Phone: 1-800-456-7890 (Mon-Fri, 9am-6pm EST)
📧 Email: support@techcarepro.com
💬 Live Chat: Available on our website

I've noted your question and our team will work on 
improving our knowledge base."""

        add_message("user", query)
        add_message("assistant", fallback_answer)

        return {
            **state,
            "answer": fallback_answer,
            "sources": [],
            "should_escalate": False
        }

    # High confidence — use the answer
    add_message("user", query)
    add_message("assistant", result["answer"])

    print(f"✅ RAG answer generated")

    return {
        **state,
        "answer": result["answer"],
        "sources": result["sources"],
        "should_escalate": False
    }

# ── 7. Build the Graph ────────────────────────────────────────────────────────

def build_graph():
    """
    Wires all nodes together into a LangGraph.
    """
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("classify_intent", classify_intent)
    graph.add_node("rag_node", rag_node)
    graph.add_node("escalate_node", escalate_node)

    # Set entry point — first node to run
    graph.set_entry_point("classify_intent")

    # Add conditional edge — route() decides next node
    graph.add_conditional_edges(
        "classify_intent",  # from this node
        route,              # call this function to decide
        {
            "rag_node": "rag_node",           # if route() returns "rag_node"
            "escalate_node": "escalate_node"  # if route() returns "escalate_node"
        }
    )

    # Both rag_node and escalate_node end the graph
    graph.add_edge("rag_node", END)
    graph.add_edge("escalate_node", END)

    return graph.compile()


# ── 8. Run Agent ─────────────────────────────────────────────────────────────

def run_agent(query: str) -> dict:
    """
    Main entry point — takes user query, runs through graph.
    """
    graph = build_graph()

    initial_state = AgentState(
        query=query,
        intent="",
        answer="",
        sources=[],
        should_escalate=False
    )

    result = graph.invoke(initial_state)

    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "intent": result["intent"],
        "escalated": result["should_escalate"]
    }


# ── 9. Test ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_queries = [
        "How do I reset my password?",           # should answer from docs
        "What are your pricing plans?",           # should answer from docs
        "Do you support cryptocurrency payments?", # NOT in docs → gap logged
        "This is ridiculous nobody is helping me!", # complaint → escalate
        "Can I speak to a human agent please?"    # escalate intent
    ]

    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"❓ User: {query}")
        print(f"{'='*60}")

        result = run_agent(query)

        print(f"🎯 Intent:    {result['intent']}")
        print(f"🚨 Escalated: {result['escalated']}")
        print(f"✅ Answer:\n{result['answer']}")
        if result['sources']:
            print(f"📚 Sources: {result['sources']}")

## What LangGraph is doing visually
'''
START
  │
  ▼
[classify_intent]  → reads query, asks Groq to classify
  │
  ▼
[route]  → checks intent
  │
  ├── complaint/escalate ──▶ [escalate_node] ──▶ END
  │
  └── general/billing ────▶ [rag_node] ──────▶ END
'''