# DocuMind

Chat with your documents. Upload PDFs, Markdown, text files — ask questions, get answers backed by your actual content.

## Stack

- **Frontend**: Firebase Hosting (static SPA with Firebase Auth)
- **Backend**: Python FastAPI on Cloud Run
- **Vector Store**: ChromaDB with sentence-transformers
- **LLM**: OpenRouter (DeepSeek V4 Flash)
- **Payments**: Stripe ($20/mo)

## Project Structure

```
DocuMind/
├── backend/            # FastAPI RAG backend
│   ├── main.py         # API endpoints
│   ├── rag_core.py     # Chunking, embedding, retrieval
│   ├── Dockerfile      # Cloud Run container
│   └── requirements.txt
├── frontend/            # Firebase Hosting SPA
│   ├── index.html      # Single-file app (landing + dashboard + chat)
│   ├── manifest.json   # PWA manifest
│   └── service-worker.js
├── firebase.json       # Hosting config
├── .firebaserc         # Firebase project
└── .github/workflows/  # Auto-deploy on push
```

## Setup

### Firebase Project

1. Create a Firebase project at `console.firebase.google.com`
2. Enable **Authentication** (Google sign-in)
3. Create a Firestore database
4. Register a web app, copy the `firebaseConfig`

### Backend

1. Create a Cloud Run service or use Railway
2. Set env vars: `OPENROUTER_API_KEY`, `FRONTEND_URL`
3. Deploy the backend

### Stripe

1. Create a Stripe product with a $20/mo recurring price
2. Set `STRIPE_SECRET_KEY` and `STRIPE_PRICE_ID` on the backend
3. Configure the Stripe webhook endpoint

## Development

```bash
# Backend
cd backend
uv venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
uvicorn main:app --reload

# Frontend
# Just open frontend/index.html in a browser or serve locally:
python -m http.server 8000 --directory frontend
```

## License

MIT