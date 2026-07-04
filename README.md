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
| Frontend | React|
| Backend | Python 3.12 + FastAPI |
| Vector Store | FAISS (384-dim, IndexIDMap) |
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

### Backend (Railway)
The Dockerfile pre-builds indexes and pre-downloads the embedding model during image build. Connect your GitHub repo to Railway; Railway auto-deploys on every push to main.

### Frontend (Vercel)
Set `VITE_API_URL` to your Railway backend URL in Vercel environment variables.
