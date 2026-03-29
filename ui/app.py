# Streamlit app for customer support agent UI
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import requests

# ── 1. Config ─────────────────────────────────────────────────────────────────

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="TechCare Pro Support",
    page_icon="🤖",
    layout="centered"
)


# ── 2. Header ─────────────────────────────────────────────────────────────────

st.title("🤖 TechCare Pro Support Agent")
st.caption("Powered by RAG + LangGraph + Groq")
st.divider()


# ── 3. Initialize chat history in session state ───────────────────────────────

# session_state persists across reruns within same session
if "messages" not in st.session_state:
    st.session_state.messages = []

if "show_gaps" not in st.session_state:
    st.session_state.show_gaps = False


# ── 4. Sidebar ────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ Controls")

    # Clear conversation button
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        try:
            requests.post(f"{API_URL}/clear")
        except:
            pass
        st.rerun()

    st.divider()

    # Show gap log
    if st.button("📝 View Gap Log", use_container_width=True):
        st.session_state.show_gaps = not st.session_state.show_gaps

    if st.session_state.show_gaps:
        try:
            response = requests.get(f"{API_URL}/gaps")
            data = response.json()
            gaps = data.get("gaps", [])

            if gaps:
                st.warning(f"⚠️ {len(gaps)} unanswered questions")
                for gap in gaps:
                    st.text(f"• {gap['query'][:40]}...")
                    st.caption(f"  Confidence: {gap['confidence']}")
            else:
                st.success("✅ No gaps logged yet")
        except:
            st.error("API not connected")

    st.divider()
    st.caption("Sample questions to try:")
    st.caption("• How do I reset my password?")
    st.caption("• What are your pricing plans?")
    st.caption("• I want to speak to a human")
    st.caption("• Do you accept cryptocurrency?")


# ── 5. Chat History Display ───────────────────────────────────────────────────

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

        # Show metadata for assistant messages
        if message["role"] == "assistant" and "meta" in message:
            meta = message["meta"]

            col1, col2 = st.columns(2)
            with col1:
                intent_color = {
                    "general": "🟢",
                    "billing": "🔵",
                    "complaint": "🔴",
                    "escalate": "🟡"
                }.get(meta.get("intent", ""), "⚪")
                st.caption(f"{intent_color} Intent: {meta.get('intent', 'unknown')}")

            with col2:
                if meta.get("escalated"):
                    st.caption("🚨 Escalated to human")
                elif meta.get("sources"):
                    st.caption(f"📚 Sources: {', '.join(meta['sources'])}")


# ── 6. Chat Input ─────────────────────────────────────────────────────────────

if prompt := st.chat_input("Ask me anything about TechCare Pro..."):

    # Show user message
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.write(prompt)

    # Get response from API
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    f"{API_URL}/chat",
                    json={"query": prompt}
                )
                data = response.json()

                answer = data["answer"]
                intent = data["intent"]
                sources = data["sources"]
                escalated = data["escalated"]

                st.write(answer)

                # Show metadata below answer
                col1, col2 = st.columns(2)
                with col1:
                    intent_color = {
                        "general": "🟢",
                        "billing": "🔵",
                        "complaint": "🔴",
                        "escalate": "🟡"
                    }.get(intent, "⚪")
                    st.caption(f"{intent_color} Intent: {intent}")

                with col2:
                    if escalated:
                        st.caption("🚨 Escalated to human")
                    elif sources:
                        st.caption(f"📚 {', '.join(sources)}")

                # Save to session state with metadata
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "meta": {
                        "intent": intent,
                        "sources": sources,
                        "escalated": escalated
                    }
                })

            except Exception as e:
                st.error(f"❌ Could not connect to API. Is it running?\n{str(e)}")