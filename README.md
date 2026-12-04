# Legal RAG

A production-grade Retrieval-Augmented Generation system for Indian law, combining **hybrid vector + keyword search** (FAISS + BM25) with **multi-layer guardrails** and **quantifiable confidence scoring** to deliver trustworthy legal research assistance.

Unlike generic RAG pipelines that blindly relay LLM outputs, this system evaluates every response before delivery. Answers are scored on retrieval quality, citation accuracy, and guardrail compliance. If confidence drops below a configurable threshold, the system **refuses to answer** rather than hallucinate — a critical distinction for legal domains where accuracy is non-negotiable.

## RAG Evaluation

| Layer | What it measures |
|---|---|
| **Hybrid Retrieval** | FAISS semantic score + BM25 keyword retrieval fused using Reciprocal Rank Fusion (RRF)|
| **Citation Enforcement** | Verifies the LLM response cites content from retrieved documents |
| **Guardrail Scoring** | Prompt injection detection, scope validation, hallucination prevention, and citation verification |
| **Confidence Engine** | Computes a weighted confidence score from retrieval quality, citation validation, and guardrail outcomes. Low-confidence responses are refused. |
| **LangSmith Tracing** | End-to-end tracing, prompt inspection, latency monitoring, and execution logs |
| **LLM-as-Judge** | Automated evaluation of correctness, faithfulness, citation quality, and legal coverage |

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | React (Vercel) |
| Backend | Python 3.12 + FastAPI (Render Docker Web Service) |
| Vector Store | Qdrant Cloud (persistent) + FAISS (384-dim, IndexIDMap) |
| Embedding | all-MiniLM-L6-v2 (sentence-transformers) |
| LLM | Groq Llama 3.3 70B via OpenAI-compatible API |
| Keyword Search | rank-bm25 + RRF fusion |
| Tracing | LangSmith |
| Evaluation | LLM-as-Judge |

## Quick Start

```bash
cp .env.example .env
# Add LLM_API_KEY (Groq or any OpenAI-compatible provider)

python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python scripts/build_indexes.py
uvicorn src.main:app --port 8000
```

```bash
cd frontend
npm install
cp .env.example .env
# Set VITE_API_URL=http://localhost:8000
npm run dev
```

## Environment Variables

| Variable               | Default                                       | Description                                                     |
| ---------------------- | --------------------------------------------- | --------------------------------------------------------------- |
| `LLM_API_KEY`          | —                                             | Groq API key (or any OpenAI-compatible provider)                |
| `LLM_BASE_URL`         | `https://api.groq.com/openai/v1`              | LLM API endpoint                                                |
| `LLM_MODEL_NAME`       | `llama-3.3-70b-versatile`                     | Model ID                                                        |
| `LLM_TEMPERATURE`      | `0.0`                                         | LLM temperature (0 = deterministic)                             |
| `LLM_MAX_TOKENS`       | `4096`                                        | Maximum response tokens                                         |
| `EMBEDDING_MODEL_NAME` | `all-MiniLM-L6-v2`                            | Sentence Transformer embedding model                            |
| `QDRANT_URL`           | —                                             | Qdrant Cloud cluster URL                                        |
| `QDRANT_API_KEY`       | —                                             | Qdrant Cloud API key                                            |
| `QDRANT_COLLECTION`    | `legal_documents`                             | Qdrant collection name                                          |
| `LANGSMITH_API_KEY`    | —                                             | LangSmith API key (enables tracing and evaluation)              |
| `LANGCHAIN_ENDPOINT`   | `https://api.smith.langchain.com`             | LangSmith endpoint (use APAC, EU, or US endpoint as applicable) |
| `LANGSMITH_TRACING`    | `true`                                        | Enable LangSmith tracing                                        |
| `CORS_ORIGINS`         | `http://localhost:3000,http://localhost:5173` | Allowed frontend origins (comma-separated)                      |
| `VITE_API_URL`         | `http://localhost:8000`                       | Backend API URL used by the frontend                            |

## Project Structure

```
src/
├── api/             # FastAPI routes (/ask, /upload, /health)
├── retrieval/       # FAISS + BM25 hybrid search
├── generation/      # Prompt building and LLM client
├── pipeline/        # Orchestrator, session store
├── guardrails/      # Injection detection, scope check, citation
├── confidence/      # Confidence scoring
├── embeddings/      # Vector pipeline
├── ingestion/       # PDF/DOCX loaders
├── chunking/        # Hierarchical chunker
├── schema/          # Document models
├── telemetry/       # Tracing and evaluation
├── config/          # Settings
└── main.py          # App entry point
```

## Deployment

> **Note:** Document ingestion and API deployment are separate operations. The Docker image and FastAPI startup do **not** run document ingestion. Ingest documents into Qdrant Cloud from your local machine first; on startup, the Render backend reconstructs its local FAISS and BM25 indexes from Qdrant Cloud automatically if local index files are absent.

### 1. Qdrant Cloud Setup
1. Create a free-tier cluster on [Qdrant Cloud](https://cloud.qdrant.io/).
2. Copy the cluster **Endpoint URL** (`QDRANT_URL`) and **API Key** (`QDRANT_API_KEY`).
3. Set `QDRANT_URL`, `QDRANT_API_KEY`, and `QDRANT_COLLECTION=legal_documents` in your local `.env`.

### 2. Run Document Ingestion Locally
To ingest documents from `data/raw/` into Qdrant Cloud (idempotent — unchanged files are skipped, changed files replace old chunks safely):
```bash
python scripts/ingest_documents.py
```
If you already have local FAISS indexes built (`data/indexes/faiss/` + `data/corpus/chunks.json`) and want to migrate them directly without re-embedding:
```bash
python scripts/migrate_to_qdrant.py
```
To update or re-ingest documents later, add or modify files in `data/raw/` and re-run `python scripts/ingest_documents.py` (use `--force` to force re-upload).

### 3. Deploy Backend to Render (Docker)
1. Push this repository to GitHub.
2. In Render, create a new **Web Service** (or use the included `render.yaml` Blueprint) pointing to your GitHub repo with **Docker** runtime.
3. Set the required environment variables in Render:
   - `LLM_API_KEY` (your Groq API key)
   - `QDRANT_URL`
   - `QDRANT_API_KEY`
   - `QDRANT_COLLECTION=legal_documents`
   - `CORS_ORIGINS=https://your-vercel-app.vercel.app`
   - `LANGSMITH_API_KEY` (optional, for LangSmith tracing)
4. Render automatically provides `PORT` and runs `uvicorn src.main:app --host 0.0.0.0 --port ${PORT:-10000}`.
5. Verify deployment via `GET https://YOUR-RENDER-BACKEND.onrender.com/health` and `GET https://YOUR-RENDER-BACKEND.onrender.com/health/ready`.

### 4. Configure Frontend on Vercel
Set `VITE_API_URL=https://YOUR-RENDER-BACKEND.onrender.com` in your Vercel project environment variables and redeploy.
