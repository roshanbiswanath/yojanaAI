# YojanaAI Scholarship Bot (Backend Only)

Backend-only FastAPI service using NVIDIA Integrate API for chat and embeddings, with local ChromaDB vector store (RAG) over `scholarship.txt`.

## Features
- Chat responses via NVIDIA open models (default `openai/gpt-oss-120b`).
- Embeddings via NVIDIA (`nvidia/nv-embed-v1` by default).
- Local ChromaDB persistent index (created from `scholarship.txt`).
- Endpoints: `/llm/chat`, `/rag/query`, `/embeddings`.

## Setup

1. Place your `scholarship.txt` at repository root.
2. Create `.env` with:
```
NVIDIA_API_KEY=your_key_here
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_MODEL=openai/gpt-oss-120b
NVIDIA_EMBED_MODEL=nvidia/nv-embed-v1
CHROMA_DIR=./chroma_store
```

3. Install dependencies:
```powershell
pip install -r requirements.txt
```

4. Run the server locally:
```powershell
python -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

## API Usage

- Chat:
```http
POST /llm/chat
{
  "message": "How do I apply for post-matric scholarship?",
  "student_profile": {"class_level": "12", "category": "SC", "family_income": 200000}
}
```

- RAG Query:
```http
POST /rag/query
{
  "query": "Eligibility for SC students",
  "top_k": 5
}
```

- Embeddings:
```http
POST /embeddings
{
  "query": "Post-matric application steps"
}
```

## Oracle Free Cloud Deployment (Outline)
- Create OCI Compute Instance (Ampere A1 or Micro free tier).
- Install Python and dependencies.
- Copy repo files and `scholarship.txt`.
- Configure `.env` with NVIDIA keys.
- Run with `uvicorn` or `gunicorn` + `systemd`.
- Open port 80/443 via OCI Security List / Network Security Group.
- Optional: Put Nginx in front as reverse proxy.

## Notes
- ChromaDB uses persistent storage at `CHROMA_DIR`. Backup the folder for durability.
- If embeddings model is unavailable on NVIDIA, set `NVIDIA_EMBED_MODEL` to a supported slug from your Integrate dashboard.
- For reproducible chunking, adjust `max_chars` in `app.py`.
