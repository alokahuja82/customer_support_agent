# Chunk -> embed -> store in ChromaDB
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from config import *


def load_documents(docs_dir: str) -> list[Document]:
    documents = []

    for filename in os.listdir(docs_dir):
        filepath = os.path.join(docs_dir, filename)

        if filename.endswith(".pdf"):
            doc = fitz.open(filepath)
            for page_num, page in enumerate(doc):
                text = page.get_text()
                if text.strip():
                    documents.append(Document(
                        page_content=text,
                        metadata={
                            "source": filename,
                            "page": page_num + 1,
                            "type": "pdf"
                        }
                    ))

        elif filename.endswith((".txt", ".md")):
            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read()
            documents.append(Document(
                page_content=text,
                metadata={
                    "source": filename,
                    "page": 1,
                    "type": "text"
                }
            ))

    print(f"✅ Loaded {len(documents)} document pages from '{docs_dir}'")
    return documents


def chunk_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " "]
    )

    chunks = splitter.split_documents(documents)
    print(f"✅ Created {len(chunks)} chunks "
          f"(size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks


def embed_and_store(chunks: list[Document]):
    print(f"⏳ Loading embedding model '{EMBED_MODEL}'...")
    print("   (first run downloads ~80MB, cached after)")

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=CHROMA_COLLECTION,
        persist_directory=CHROMA_DIR
    )

    print(f"✅ Stored {len(chunks)} chunks in ChromaDB at '{CHROMA_DIR}'")
    return vectorstore


if __name__ == "__main__":
    docs_dir = "data/docs"

    if not os.path.exists(docs_dir) or not os.listdir(docs_dir):
        print("⚠️  No docs found in data/docs/")
        print("   Add any PDF, .txt, or .md file and re-run")
        exit()

    docs   = load_documents(docs_dir)
    chunks = chunk_documents(docs)
    embed_and_store(chunks)

    print("\n🎉 Ingestion complete! ChromaDB is ready for querying.")