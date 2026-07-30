"""
DocuMind RAG Core — multi-user document ingestion and retrieval.

Each user gets an isolated ChromaDB collection keyed by their Firebase UID.
Chunks documents by heading/section, embeds with sentence-transformers,
and retrieves relevant passages for LLM-augmented Q&A.
"""
import os
import re
import hashlib
import uuid
from pathlib import Path
from typing import List

import chromadb
from sentence_transformers import SentenceTransformer

# ── Config ──────────────────────────────────────────────────────────────────

DB_DIR = Path(__file__).parent / "chroma_db"
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHUNK_MIN_CHARS = 50
TOP_K_DEFAULT = 5

# Singleton embedding model (loaded once per process)
_model = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def _collection_name(user_id: str) -> str:
    """Scoped collection name per user."""
    return f"user_{hashlib.sha256(user_id.encode()).hexdigest()[:16]}"


def _get_client() -> chromadb.PersistentClient:
    DB_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(str(DB_DIR))


# ── Chunking ────────────────────────────────────────────────────────────────

SUPPORTED_EXTENSIONS = {".md", ".txt", ".html", ".json", ".csv", ".py", ".js"}


def _chunk_text(text: str, source: str) -> List[dict]:
    """Split text into chunks by heading boundaries."""
    chunks = []
    # Try heading-based split first
    parts = re.split(r"^(#{1,3}\s.+)$", text, flags=re.MULTILINE)
    current_heading = "Document"
    for piece in parts:
        piece = piece.strip()
        if not piece:
            continue
        if re.match(r"^#{1,3}\s", piece):
            current_heading = piece.lstrip("#").strip()
        elif len(piece) > CHUNK_MIN_CHARS:
            chunks.append({
                "text": piece,
                "source": source,
                "heading": current_heading,
            })

    # Fallback: no chunks from heading split → split by paragraphs
    if not chunks:
        for para in re.split(r"\n\s*\n", text):
            para = para.strip()
            if len(para) > CHUNK_MIN_CHARS:
                chunks.append({
                    "text": para,
                    "source": source,
                    "heading": "Document",
                })

    return chunks


def chunk_file(filename: str, content: str) -> List[dict]:
    """Chunk file content by type."""
    ext = Path(filename).suffix.lower()
    source = filename

    if ext == ".md":
        return _chunk_text(content, source)
    elif ext == ".txt":
        return _chunk_text(content, source)
    elif ext == ".html":
        # Strip tags for HTML
        plain = re.sub(r"<[^>]+>", "", content)
        plain = re.sub(r"\s+", " ", plain).strip()
        return _chunk_text(plain, source)
    else:
        # Plain text for other types
        return _chunk_text(content, source)


# ── Ingestion ───────────────────────────────────────────────────────────────

def ingest_document(user_id: str, doc_id: str, filename: str, content: str) -> int:
    """Chunk, embed, and store a document for a user. Returns chunk count."""
    chunks = chunk_file(filename, content)
    if not chunks:
        return 0

    model = get_model()
    client = _get_client()
    cname = _collection_name(user_id)
    texts = [c["text"] for c in chunks]

    # Get or create collection
    try:
        collection = client.get_or_create_collection(cname)
    except Exception:
        # If it exists, just get it
        existing = [c.name for c in client.list_collections()]
        collection = client.get_collection(cname) if cname in existing else client.create_collection(cname)

    # Generate embeddings
    embeddings = model.encode(texts, show_progress_bar=False).tolist()

    # IDs: doc_id + chunk index
    ids = [f"{doc_id}__{i:05d}" for i in range(len(chunks))]
    metadatas = [
        {"source": c["source"], "heading": c["heading"], "doc_id": doc_id}
        for c in chunks
    ]

    collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
    return len(chunks)


def delete_document(user_id: str, doc_id: str) -> int:
    """Delete all chunks for a document. Returns count deleted."""
    client = _get_client()
    cname = _collection_name(user_id)
    existing = [c.name for c in client.list_collections()]
    if cname not in existing:
        return 0

    collection = client.get_collection(cname)
    results = collection.get(where={"doc_id": doc_id})
    if results and results["ids"]:
        collection.delete(ids=results["ids"])
        return len(results["ids"])
    return 0


def list_documents(user_id: str) -> List[dict]:
    """List all unique documents a user has indexed."""
    client = _get_client()
    cname = _collection_name(user_id)
    existing = [c.name for c in client.list_collections()]
    if cname not in existing:
        return []

    collection = client.get_collection(cname)
    all_meta = collection.get()["metadatas"]
    seen = {}
    for m in all_meta:
        did = m["doc_id"]
        if did not in seen:
            seen[did] = {"id": did, "source": m["source"], "chunks": 1}
        else:
            seen[did]["chunks"] += 1
    return list(seen.values())


# ── Retrieval ───────────────────────────────────────────────────────────────

def retrieve(user_id: str, query: str, top_k: int = TOP_K_DEFAULT) -> List[dict]:
    """Search user's index and return top-k relevant chunks."""
    client = _get_client()
    cname = _collection_name(user_id)
    existing = [c.name for c in client.list_collections()]
    if cname not in existing:
        return []

    model = get_model()
    collection = client.get_collection(cname)

    query_emb = model.encode([query]).tolist()[0]
    results = collection.query(query_embeddings=[query_emb], n_results=top_k)

    chunks = []
    for i in range(len(results["ids"][0])):
        chunks.append({
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "heading": results["metadatas"][0][i]["heading"],
            "doc_id": results["metadatas"][0][i]["doc_id"],
            "score": float(results["distances"][0][i]) if results.get("distances") else 0.0,
        })
    return chunks


def delete_user_index(user_id: str):
    """Remove a user's entire collection."""
    client = _get_client()
    cname = _collection_name(user_id)
    existing = [c.name for c in client.list_collections()]
    if cname in existing:
        client.delete_collection(cname)