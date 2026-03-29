# Configuration for customer support agent
import os
from dotenv import load_dotenv

load_dotenv()

# Secrets and sensitive values should come from environment variables.
# Keep `.env` in `.gitignore` and never commit real keys.
def get_groq_api_key() -> str:
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY not set.\n" 
            "Add it to your environment or .env file, then restart.\n" 
            "Example: GROQ_API_KEY=sk-xxxx"
        )
    return key

GROQ_API_KEY = get_groq_api_key()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "support_docs")

EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))
