# Setup, Deployment & Frontend Integration Guide

---

## 1. Local Setup

### Prerequisites
- Python 3.12+
- Git

### Step 1: Clone & Install

```bash
git clone <your-repo-url>
cd "Legal Rag"

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -e .
```

### Step 2: Configure Environment

```bash
cp .env.example .env
```

Edit `.env` and set your API key:
```
GROQ_API_KEY=gsk_your_actual_groq_api_key
```

Get a free Groq API key at https://console.groq.com

### Step 3: Download NLTK Data (if needed)

```bash
python3 -c "import nltk; nltk.download('punkt_tab'); nltk.download('stopwords')"
```

If this fails with SSL errors on macOS:
```bash
python3 -c "
import ssl
try:
    _create_unverified = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified
import nltk
nltk.download('punkt_tab')
nltk.download('stopwords')
"
```

### Step 4: Place Your Legal Documents

Put all PDFs, DOCX, or TXT files in:

```
data/raw/
├── Fundamental Rights.pdf
├── Bharatiya Nyaya Sanhita (BNS).pdf
├── Indian Penal Code (IPC).pdf
└── (any other legal documents)
```

### Step 5: Download Cross-Encoder Model (Optional — for reranking)

If you want reranking enabled, the model auto-downloads on first use (~400MB):
```bash
python3 -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
```

Skip this step if you don't need reranking — `pipeline.reranker` defaults to `None`.

### Step 6: Run the Full Pipeline

```bash
# Process all documents → build corpus → chunk → embed → build indexes
python3 -c "
import sys; sys.path.insert(0, 'src')
import json
from pathlib import Path
from src.core.logging import setup_logging
setup_logging('INFO')
from src.ingestion import load_document
from src.schema import CorpusBuilder
from src.chunking import HierarchicalChunker
from src.embeddings import EmbeddingPipeline
from src.config.constants import CHUNKS_FILE

raw_dir = Path('data/raw')
pdfs = [f for f in raw_dir.iterdir() if f.suffix == '.pdf']
all_chunks = []
store = None
pipeline = EmbeddingPipeline()
chunker = HierarchicalChunker()

for pdf in pdfs:
    print(f'Processing {pdf.name}...')
    data = load_document(str(pdf))
    doc = CorpusBuilder().build_document(data)
    result = chunker.chunk(doc)
    all_chunks.extend(result.chunks)
    vs = pipeline.embed_chunks(result)
    if store is None: store = vs
    else:
        for vid in vs.vector_ids:
            store.add(vid, vs.get_chunk_id(vid), vs.get_vector(vid))

pipeline.save(store, 'vectors.json')
with open(Path('data/corpus') / CHUNKS_FILE, 'w') as f:
    json.dump([c.model_dump() for c in all_chunks], f)
print(f'Done: {len(all_chunks)} chunks, {len(store)} vectors')
"
```

### Step 7: Build FAISS and BM25 Indexes

```bash
# Build FAISS index
python3 -c "
import sys; sys.path.insert(0, 'src')
import json
from src.retrieval import FAISSIndexManager

with open('data/embeddings/vectors.json') as f: data = json.load(f)
vectors = {item['vector_id']: item['vector'] for item in data['embeddings']}
chunk_map = {item['vector_id']: item['chunk_id'] for item in data['embeddings']}
mgr = FAISSIndexManager()
mgr.build(vectors, chunk_map)
mgr.save()
print('FAISS index built')
"

# Build BM25 index
python3 -c "
import sys; sys.path.insert(0, 'src')
import json
from src.retrieval import BM25Engine

with open('data/corpus/chunks.json') as f: chunks = json.load(f)
engine = BM25Engine()
engine.build(chunks)
engine.save()
print('BM25 index built')
"
```

### Step 8: Start the Server

```bash
uvicorn src.main:app --reload --port 8000
```

The API is available at http://localhost:8000
Swagger docs at http://localhost:8000/docs

---

## 2. Testing

### Run All Tests

```bash
pytest tests/ -v
```

### Run Specific Test Modules

```bash
# Fast tests (no model download)
pytest tests/ -v --ignore=tests/test_embeddings.py --ignore=tests/test_retrieval.py

# Guardrails only
pytest tests/test_guardrails.py -v

# API only
pytest tests/test_api.py -v
```

---

## 3. What to Upload to Git

### Include in Git:
```
Legal Rag/
├── src/                  # All source code
├── tests/                # All tests
├── docs/                 # Documentation
├── data/
│   ├── raw/.gitkeep      # Empty dir placeholder
│   ├── corpus/.gitkeep
│   ├── embeddings/.gitkeep
│   ├── indexes/
│   │   ├── faiss/.gitkeep
│   │   └── bm25/.gitkeep
│   ├── telemetry/.gitkeep
│   ├── evaluation/.gitkeep
│   └── uploads/.gitkeep
├── frontend/             # Vite + React frontend
│   ├── src/              # Components, lib, styles
│   ├── public/           # Static assets
│   ├── package.json
│   └── .env.example
├── pyproject.toml        # Dependencies
├── .env.example          # Template (NOT .env)
├── .gitignore
└── README.md
```

### DO NOT Include in Git:
```
.env                     # API keys, secrets
data/corpus/*.json       # Generated corpus (can be rebuilt)
data/embeddings/*.json   # Generated vectors (can be rebuilt)
data/indexes/faiss/*     # Generated FAISS index (can be rebuilt)
data/indexes/bm25/*      # Generated BM25 index (can be rebuilt)
data/telemetry/*         # Telemetry logs
data/uploads/*           # User-uploaded files
frontend/node_modules/   # Frontend dependencies
frontend/dist/           # Frontend build output
__pycache__/
*.egg-info/
.pytest_cache/
```

All generated data (`corpus/*.json`, `vectors.json`, `index.faiss`, `bm25_index.pkl`) should be in `.gitignore`. Only the raw PDFs go in `data/raw/`.

**If the PDFs are small** (<50MB total), include them in git for easy clone-and-run. Otherwise, provide a download link.

---

## 4. Where to Put Your Files

```
data/
├── raw/                      # Source documents (PDFs, DOCX, TXT, JSON)
│   ├── Fundamental Rights.pdf
│   ├── Bharatiya Nyaya Sanhita (BNS).pdf
│   └── Indian Penal Code (IPC).pdf
├── corpus/
│   ├── legal_corpus.json     # Generated by CorpusBuilder (Phase 3)
│   └── chunks.json           # Generated by HierarchicalChunker (Phase 4)
├── embeddings/
│   └── vectors.json          # Generated by EmbeddingPipeline (Phase 5)
├── indexes/
│   ├── faiss/
│   │   ├── index.faiss       # Generated by FAISSIndexManager (Phase 6)
│   │   └── index_mapping.json
│   └── bm25/
│       ├── bm25_index.pkl    # Generated by BM25Engine (Phase 7)
│       └── bm25_corpus.pkl
├── uploads/
│   └── a1b2c3d4_my-doc.pdf   # User-uploaded documents (via POST /upload)
├── telemetry/
│   └── 2026-06-22.jsonl      # Generated by TelemetryLogger (Phase 13)
└── evaluation/
    └── evaluation_report.json # Generated by RAGASEvaluator (Phase 15)
```

**Workflow:**
1. Drop PDFs in `data/raw/`
2. Run the ingestion → schema → chunking → embedding → indexing pipeline
3. Server uses the built indexes for retrieval
4. To add new documents: drop new PDFs, re-run pipeline, or use `POST /upload` endpoint

---

## 5. Deployment on Render

### Why Render over Vercel?
- **Render** supports Python/FastAPI natively (built-in support for ASGI/WSGI)
- **Vercel** is optimized for frontend (Next.js) and serverless functions — FastAPI on Vercel requires serverless adapter (`vercel-asgi`) which has cold-start issues and 10s timeout limits

### Step-by-Step Render Deployment

#### 1. Create `render.yaml` (in project root):

```yaml
services:
  - type: web
    name: legal-rag-api
    env: python
    buildCommand: pip install -e .
    startCommand: uvicorn src.main:app --host 0.0.0.0 --port $PORT
    envVars:
      - key: GROQ_API_KEY
        sync: false  # Set manually in Render dashboard
```

#### 2. Push to GitHub

```bash
git add .
git commit -m "Ready for deployment"
git push origin main
```

#### 3. Connect Render to GitHub

1. Go to https://dashboard.render.com
2. Click "New +" → "Web Service"
3. Connect your GitHub repo
4. Settings:
   - **Name**: `legal-rag-api`
   - **Environment**: `Python`
   - **Build Command**: `pip install -e .`
   - **Start Command**: `uvicorn src.main:app --host 0.0.0.0 --port $PORT`
   - **Plan**: Free (Starter)
5. Add Environment Variables:
   - `GROQ_API_KEY`: your actual key
   - `LOG_LEVEL`: `INFO`
6. Click "Create Web Service"

#### 4. Important: Build Indexes on Startup

The free Render plan has an ephemeral filesystem — any changes to `data/` after build are lost on restart. You have two options:

**Option A: Include built indexes in git**
Generate indexes locally, add them to git:
```bash
# After running pipeline locally
git add data/corpus/legal_corpus.json data/corpus/chunks.json
git add data/embeddings/vectors.json
git add data/indexes/faiss/ data/indexes/bm25/
git commit -m "Add pre-built indexes"
git push
```

**Option B: Build on startup** (slower, ~2 min startup)
Modify `src/main.py` lifespan to build indexes on first start.

**Option C: Use Render's Disk**
Add a persistent disk via Render dashboard → your service → "Disks" → "Add Disk". Mount it at `/data`.

### Alternative: Railway.app

Even simpler than Render. Auto-detects Python, auto-builds, provides persistent volumes. Same setup, just `railway login` and `railway up`.

---

## 6. Deployment on Vercel (Not Recommended)

Vercel is designed for frontend/serverless. FastAPI works but with limitations:

- **Cold starts**: Every request after inactivity takes 5-10s to load models
- **10s timeout**: Serverless functions timeout at 10s (Vercel Hobby) or 60s (Pro). LLM calls + embedding + search can exceed this
- **No persistent storage**: Can't keep FAISS/BM25 indexes in memory between requests

**If you must use Vercel:**

1. Install `vercel-asgi`:
   ```bash
   pip install vercel-asgi
   ```

2. Create `api/index.py`:
   ```python
   from vercel_asgi import AsgiHandler
   from src.main import app
   handler = AsgiHandler(app)
   ```

3. Create `vercel.json`:
   ```json
   {
     "builds": [
       { "src": "api/index.py", "use": "@vercel/python" }
     ],
     "routes": [
       { "src": "/(.*)", "dest": "api/index.py" }
     ]
   }
   ```

4. Push to Vercel. Expect slow first request.

**Recommendation: Use Render.** It's built for backend Python apps.

---

## 7. Frontend Integration

### Architecture

```
[React/Vue/Next.js Frontend]
       ↓ HTTP (POST / POST / GET)
[FastAPI Backend on Render]
       ↓ internal calls
[PipelineOrchestrator]
       ↓
[FAISS + BM25 + Groq]
```

### Frontend (Vite + React + Tailwind v4)

The frontend lives in `frontend/` and is a standalone Vite + React application with Tailwind CSS v4 and Framer Motion.

#### Setup

```bash
cd frontend
cp .env.example .env   # Edit VITE_API_URL if backend is not on localhost:8000
npm install
```

#### Development

```bash
npm run dev
```

Runs on http://localhost:3000 — CORS is already configured in the backend to allow this origin.

#### Production Build

```bash
npm run build
```

Output goes to `frontend/dist/`. Serve via any static server or configure FastAPI to serve the build:

```python
# To serve the frontend build from FastAPI, add to main.py:
import os
from fastapi.staticfiles import StaticFiles

frontend_dist = os.path.join(os.path.dirname(__file__), "..", "frontend", "dist")
if os.path.isdir(frontend_dist):
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
```

#### Architecture

```
[React Frontend (Vite)]
    ↓ HTTP (POST /ask, POST /upload, GET /health)
[FastAPI Backend on :8000]
    ↓ internal
[PipelineOrchestrator]
    ↓
[LegalQueryExpander → HybridRetriever → LLM → Confidence → Telemetry]
```

#### Key Frontend Components

| Component | Path | Purpose |
|---|---|---|---|
| `LandingPage` | `src/components/landing/` | Hero, knowledge universe, architecture, trust section |
| `ChatPage` | `src/components/chat/` | Main workspace with chat history and document upload |
| `ChatMessage` | `src/components/chat/` | Rendered answer with confidence, sources, citations |
| `ChatInput` | `src/components/chat/` | Search bar with liquid-glass design, upload trigger |
| `UploadDialog` | `src/components/chat/` | PDF upload dialog for session-scoped documents |
| `Hero` | `src/components/landing/` | Landing page hero with search redirect |
| `KnowledgeUniverse` | `src/components/landing/` | Six layers of Indian law indexed |
| `SystemArchitecture` | `src/components/landing/` | Hybrid RAG pipeline visualization |
| `TrustSources` | `src/components/landing/` | Evidence, scoring, and citation transparency |
| `api.ts` | `src/lib/` | Typed API client (`askQuestion`, `uploadDocument`) |

#### Response JSON Format

```json
{
  "answer": "Under Section 302 of IPC, murder is punishable by death or life imprisonment...",
  "confidence": 0.885,
  "confidence_details": {
    "retrieval": 0.713,
    "citation": 1.0,
    "guardrail": 1.0
  },
  "retrieved_documents": [
    {
      "chunk_id": "chk/abc123",
      "heading": "Section 302",
      "document_title": "Indian Penal Code",
      "act_name": "Indian Penal Code",
      "vector_score": 0.75,
      "bm25_score": 15.26,
      "combined_score": 0.85,
      "reranker_score": 0.92
    }
  ],
  "guardrail_results": {
    "injection": true,
    "scope": true,
    "retrieval": true,
    "citation": true
  },
  "disclaimer": "This information is for educational purposes only and does not constitute legal advice...",
  "latency_ms": 1234.56
}
```

### CORS Configuration

The backend already has CORS middleware configured in `src/main.py`. If the frontend runs on a different domain, ensure CORS allows it:

```python
# In main.py lifespan or app setup:
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "https://your-frontend.vercel.app"],
    allow_methods=["*"],
    allow_headers=["*"],
)
```

---

## 8. Quick Deployment Checklist

```
[ ] Clone repo
[ ] Create .env with GROQ_API_KEY
[ ] pip install -e .
[ ] Place PDFs in data/raw/
[ ] Run pipeline (ingest → embed → build indexes)
[ ] Test: uvicorn src.main:app → http://localhost:8000/docs
[ ] git push to GitHub
[ ] Create Render web service from GitHub repo
[ ] Set GROQ_API_KEY env var in Render dashboard
[ ] Deploy
[ ] Test: https://your-app.onrender.com/health
[ ] Build frontend: cd frontend && npm install && npm run build
[ ] Ensure CORS allows frontend origin (already configured for :3000 and :5173)
[ ] If deploying separately, serve frontend/dist via static hosting or FastAPI static mount
```

---

## 9. Environment Variables Reference

| Variable | Required | Default | Description |
|---|---|---|---|
| `GROQ_API_KEY` | **Yes** | — | Your Groq API key |
| `LLM_MODEL_NAME` | No | `llama-3.3-70b-versatile` | Groq model ID |
| `LLM_TEMPERATURE` | No | `0.0` | LLM temperature (0 = deterministic) |
| `LLM_MAX_TOKENS` | No | `2048` | Max response tokens |
| `EMBEDDING_MODEL_NAME` | No | `BAAI/bge-large-en-v1.5` | Sentence transformer model |
| `RETRIEVAL_TOP_K` | No | `10` | Documents returned per query |
| `CONFIDENCE_THRESHOLD` | No | `0.6` | Minimum confidence to answer |
| `LOG_LEVEL` | No | `INFO` | Logging level |
