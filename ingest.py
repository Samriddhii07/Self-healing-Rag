"""
Step 1: Ingestion.

Loads every .txt file in data/, splits into chunks, embeds them, and
persists them to a local Chroma vector store on disk.

Run once (or whenever data/ changes):
    python ingest.py
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document

load_dotenv()

DATA_DIR = Path(__file__).parent / "data"
PERSIST_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "acme_policies"


def get_embeddings():
    """
    Uses Voyage AI embeddings if VOYAGE_API_KEY is set (recommended, pairs
    well with Claude). Falls back to a free local embedding model
    (fastembed — ONNX runtime, no torch/GPU needed) so the project runs
    with zero embedding API cost if you don't have a Voyage key yet.
    """
    if os.getenv("VOYAGE_API_KEY"):
        from langchain_voyageai import VoyageAIEmbeddings
        return VoyageAIEmbeddings(model="voyage-3.5")
    else:
        from langchain_community.embeddings import FastEmbedEmbeddings
        print("[ingest] No VOYAGE_API_KEY found — using local fastembed (BAAI/bge-small-en-v1.5) instead.")
        return FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")


def load_documents() -> list[Document]:
    docs = []
    for path in sorted(DATA_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        docs.append(Document(page_content=text, metadata={"source": path.name}))
    return docs


def chunk_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=75,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def build_vectorstore():
    raw_docs = load_documents()
    print(f"[ingest] Loaded {len(raw_docs)} source documents.")

    chunks = chunk_documents(raw_docs)
    print(f"[ingest] Split into {len(chunks)} chunks.")

    embeddings = get_embeddings()

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(PERSIST_DIR),
    )
    print(f"[ingest] Persisted vector store to {PERSIST_DIR}")
    return vectorstore


def get_vectorstore():
    """Load an existing persisted vector store (used by the app at query time)."""
    embeddings = get_embeddings()
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(PERSIST_DIR),
    )


if __name__ == "__main__":
    build_vectorstore()
