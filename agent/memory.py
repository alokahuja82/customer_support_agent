# Conversation memory
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# Stores conversation history as a list of messages
# Each message is a dict with role and content
conversation_history = []


def add_message(role: str, content: str):
    """
    Adds a message to conversation history.
    role = "user" or "assistant"
    """
    conversation_history.append({
        "role": role,
        "content": content
    })


def get_history() -> list:
    """Returns full conversation history."""
    return conversation_history


def get_history_as_string() -> str:
    """
    Returns history as readable string.
    Useful for passing context to LLM.
    """
    if not conversation_history:
        return "No previous conversation."

    lines = []
    for msg in conversation_history:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")

    return "\n".join(lines)


def clear_history():
    """Clears conversation history — use for new sessions."""
    conversation_history.clear()