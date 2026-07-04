# Legal RAG

Retrieval-Augmented Generation system for Indian law. Uses hybrid search (FAISS + BM25) over the Constitution of India, IPC, BNS, and CrCP, with an LLM for grounded answer synthesis.

Unlike generic RAG pipelines, this system incorporates a layered guardrail and confidence framework that evaluates every response before delivery — flagging hallucinations, enforcing citation grounding, and refusing low-confidence answers. Each query is scored on retrieval quality, citation accuracy, and guardrail compliance, producing a quantifiable confidence metric alongside every answer.

## RAG Evaluation

| Layer | What it measures |
|---|---|
| **Hybrid Retrieval** | FAISS semantic score + BM25 keyword score fused via RRF |
| **Citation Enforcement** | Verifies the LLM response cites content from retrieved documents |
| **Guardrail Scoring** | Injection detection, scope relevance, citation pass/fail |
| **Confidence Engine** | Weighted composite of retrieval, citation, and guardrail scores; answers below threshold are refused |
| **Telemetry** | End-to-end query tracing with per-stage latency and score logging |

Evaluation uses **RAGAS** (faithfulness, answer relevancy, context precision) for standard RAG quality metrics, and **LangSmith** for continuous regression testing against a 20-pair legal Q&A dataset with keyword-presence and LLM-as-judge evaluators.

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Vite + React + Tailwind v4 + Framer Motion |
| Backend | Python 3.12 + FastAPI + Uvicorn |
| Vector Store | FAISS (384-dim) |
| Embedding | all-MiniLM-L6-v2 (sentence-transformers) |
| LLM | NVIDIA `openai/gpt-oss-120b` |
| Retrieval | rank-bm25 + RRF fusion |

## Quick Start

```bash
cp .env.example .env
# Add NVIDIA_API_KEY to .env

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

| Variable | Default | Description |
|---|---|---|
| `NVIDIA_API_KEY` | — | NVIDIA LLM API key |
| `LANGSMITH_API_KEY` | — | LangSmith API key for tracing and eval |
| `CORS_ORIGINS` | `http://localhost:3000` | Allowed origins (comma-separated) |
| `VITE_API_URL` | `http://localhost:8000` | Backend URL for frontend |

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
├── telemetry/       # Query tracing and logging
├── config/          # Settings
└── main.py          # App entry point
```
