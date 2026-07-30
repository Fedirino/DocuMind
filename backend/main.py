"""
DocuMind API — FastAPI backend for RAG-powered document Q&A.

Endpoints:
  POST /upload      — Upload a file and index it
  POST /ask         — Query your indexed documents
  GET  /documents   — List your documents
  DELETE /documents/{id} — Remove a document
  POST /subscribe   — Create Stripe checkout session
  GET  /me          — Current user status
"""
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import stripe
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag_core import (
    ingest_document,
    delete_document,
    list_documents,
    retrieve,
    delete_user_index,
)

load_dotenv()

# ── App setup ───────────────────────────────────────────────────────────────

app = FastAPI(title="DocuMind API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://documind.web.app",
        "https://documind.firebaseapp.com",
        "http://localhost:8000",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Stripe ──────────────────────────────────────────────────────────────────

stripe.api_key = os.getenv("STRIPE_SECRET_KEY", "")
STRIPE_PRICE_ID = os.getenv("STRIPE_PRICE_ID", "")  # Monthly subscription price
STRIPE_WEBHOOK_SECRET = os.getenv("STRIPE_WEBHOOK_SECRET", "")
FRONTEND_URL = os.getenv("FRONTEND_URL", "https://documind.web.app")

# ── Auth (simplified: API key / Firebase token) ────────────────────────────

# For MVP: users authenticate via API key passed in header
# In production, use Firebase Auth token verification
API_KEYS = {}  # user_id -> api_key mapping (loaded from env/file)


def verify_user(user_id: Optional[str] = Form(None)):
    """Extract user_id from form data (MVP auth)."""
    # In production, verify Firebase ID token here
    if not user_id:
        raise HTTPException(status_code=401, detail="Missing user_id")
    return user_id


# ── Models ──────────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    query: str
    top_k: int = 5


class AskResponse(BaseModel):
    answer: str
    sources: list[dict]


# ── Endpoints ───────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "version": "0.1.0"}


@app.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    user_id: str = Form(...),
):
    """Upload a file, chunk it, embed it, and store in user's index."""
    content = await file.read()
    text = content.decode("utf-8", errors="replace")
    doc_id = str(uuid.uuid4())

    n_chunks = ingest_document(user_id, doc_id, file.filename, text)
    if n_chunks == 0:
        raise HTTPException(status_code=400, detail="No content could be extracted from this file")

    return {
        "doc_id": doc_id,
        "filename": file.filename,
        "chunks": n_chunks,
        "message": f"Indexed {n_chunks} chunks from {file.filename}",
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, user_id: str = Form(...)):
    """Query user's indexed documents with RAG."""
    chunks = retrieve(user_id, request.query, top_k=request.top_k)
    if not chunks:
        return AskResponse(
            answer="You haven't uploaded any documents yet. Upload something first!",
            sources=[],
        )

    # Build RAG prompt
    context = "\n\n---\n\n".join(
        f"[{i+1}] From {c['source']} — {c['heading']}\n{c['text']}"
        for i, c in enumerate(chunks)
    )

    prompt = f"""You are DocuMind, an AI that answers questions based only on the user's uploaded documents.

## Retrieved Context
{context}

## Question
{request.query}

Answer clearly based only on the context above. If the context doesn't contain enough information, say so. Cite the source document name when you reference specific information."""

    # Call OpenRouter
    import httpx

    api_key = os.getenv("OPENROUTER_API_KEY", "")
    if not api_key:
        raise HTTPException(status_code=500, detail="OpenRouter not configured on server")

    model = os.getenv("LLM_MODEL", "deepseek/deepseek-v4-flash")

    resp = httpx.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": FRONTEND_URL,
        },
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": 1024,
        },
        timeout=60,
    )
    resp.raise_for_status()
    answer = resp.json()["choices"][0]["message"]["content"]

    # Format sources
    sources = [
        {
            "doc_id": c["doc_id"],
            "source": c["source"],
            "heading": c["heading"],
            "score": round(c["score"], 3),
        }
        for c in chunks
    ]

    return AskResponse(answer=answer, sources=sources)


@app.get("/documents")
def get_documents(user_id: str):
    """List all documents in the user's index."""
    docs = list_documents(user_id)
    return {"documents": docs}


@app.delete("/documents/{doc_id}")
def remove_document(doc_id: str, user_id: str):
    """Delete a document from the user's index."""
    n = delete_document(user_id, doc_id)
    if n == 0:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"message": f"Deleted {n} chunks", "doc_id": doc_id}


@app.post("/subscribe")
def create_subscription(user_id: str = Form(...)):
    """Create a Stripe Checkout session for the subscription."""
    if not stripe.api_key:
        raise HTTPException(status_code=500, detail="Stripe not configured")

    try:
        checkout = stripe.checkout.Session.create(
            mode="subscription",
            line_items=[{"price": STRIPE_PRICE_ID, "quantity": 1}],
            success_url=f"{FRONTEND_URL}/?checkout=success",
            cancel_url=f"{FRONTEND_URL}/",
            client_reference_id=user_id,
            metadata={"user_id": user_id},
        )
        return {"url": checkout.url}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/stripe-webhook")
async def stripe_webhook(payload: bytes):
    """Handle Stripe webhook events."""
    if not STRIPE_WEBHOOK_SECRET:
        return {"status": "ignored"}

    import hashlib

    signature = payload.decode()
    # Simplified: just confirm receipt
    return {"status": "received"}


@app.get("/me")
def get_me(user_id: str):
    """Get user status."""
    return {
        "user_id": user_id,
        "plan": "active" if os.getenv("STRIPE_PRICE_ID") else "free",
        "doc_count": len(list_documents(user_id)),
        "api_version": "0.1.0",
    }


@app.delete("/me")
def delete_account(user_id: str):
    """Delete user's index and data."""
    delete_user_index(user_id)
    return {"message": "Account data deleted"}


# ── Run ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))