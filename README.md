# Legal RAG — Indian Law Research Assistant

Retrieval-Augmented Generation (RAG) system for Indian law. Uses FAISS + BM25 hybrid retrieval over the Constitution of India, IPC, BNS, and CrCP, with an LLM (NVIDIA `openai/gpt-oss-120b`) for grounded answer synthesis.

## Architecture

```
User Query
    │
    ▼
Hybrid Retrieval ──────────────────┐
    ├── FAISS Vector Search        │  Semantic similarity (all-MiniLM-L6-v2)
    └── BM25 Keyword Search        │  Lexical matching
    │                              │
    ▼                              ▼
RRF Fusion (Reciprocal Rank Fusion)
    │
    ▼
Grounded Prompt Construction
    │
    ▼
LLM Generation (NVIDIA OpenAI-compatible API)
    │
    ▼
Guardrails → Confidence → Response
```

## Quick Start

### Backend

```bash
cp .env.example .env
# Edit .env — add NVIDIA_API_KEY

python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Build indexes (process PDFs in data/raw/)
python scripts/build_indexes.py

# Start server
uvicorn src.main:app --port 8000
```

### Frontend

```bash
cd frontend
npm install
cp .env.example .env
# Edit .env — set VITE_API_URL=http://localhost:8000

npm run dev
```

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `NVIDIA_API_KEY` | — | NVIDIA LLM API key |
| `LLM_MAX_TOKENS` | `4096` | Max tokens per LLM response |
| `CONFIDENCE_THRESHOLD` | `0.35` | Minimum confidence to return answer |
| `CORS_ORIGINS` | `http://localhost:3000` | Comma-separated allowed origins |
| `VITE_API_URL` | `http://localhost:8000` | Backend URL for frontend |

## Features

- **Hybrid Search** — FAISS vector search + BM25 keyword matching fused via RRF
- **Ephemeral PDF Upload** — Upload PDFs for in-session analysis; never written to disk; auto-cleaned after 30min
- **Session Isolation** — Each browser session has private vector space for uploaded docs
- **Markdown Responses** — LLM answers rendered with full markdown (lists, bold, tables)
- **Confidence Scoring** — Per-response confidence with color-coded indicator
- **Source Citations** — Every answer cites specific articles/sections with document titles
- **Copy Answer** — One-click copy for any assistant response
- **Clear Chat** — Reset conversation without losing uploaded documents
- **Mobile Responsive** — Works on all screen sizes

## Relevant Files

- `src/api/routes.py` — FastAPI endpoints: `/ask`, `/upload`, `/health`
- `src/retrieval/hybrid.py` — HybridRetriever: FAISS + BM25 + RRF fusion
- `src/generation/templates/grounding.txt` — LLM system prompt template
- `src/pipeline/ephemeral_store.py` — Thread-safe in-memory session store with TTL
- `src/pipeline/orchestrator.py` — PipelineOrchestrator: retrieval → generation → confidence → guardrails
- `scripts/build_indexes.py` — Index builder from PDFs in `data/raw/`
- `frontend/src/components/chat/ChatPage.tsx` — Main workspace UI
- `frontend/src/components/chat/ChatMessage.tsx` — Message rendering with markdown + copy
- `frontend/src/lib/api.ts` — API client with session ID management

## Deployment

### Frontend (Vercel)

```
vercel --prod
```

Set `VITE_API_URL` to your Render backend URL.

### Backend (Render via Docker)

```
docker build -t legal-rag .
docker run -p 8000:8000 -e NVIDIA_API_KEY=... -e CORS_ORIGINS=https://your-app.vercel.app legal-rag
```

The Dockerfile pre-builds indexes and pre-downloads the embedding model during image build.

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Vite + React + Tailwind v4 + Framer Motion |
| Backend | Python 3.12 + FastAPI + Uvicorn |
| Vector Store | FAISS (IndexIDMap over IndexFlatIP, 384-dim) |
| Embedding | all-MiniLM-L6-v2 (sentence-transformers) |
| LLM | NVIDIA `openai/gpt-oss-120b` (OpenAI-compatible) |
| Retrieval | rank-bm25 + RRF fusion |
| Session Store | In-memory dict with TTL cleanup thread |
