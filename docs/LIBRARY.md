# Library Choices & Architecture Decisions

## Core Framework

### FastAPI
**Chosen over:** Flask, Django, Starlette

| Criteria | FastAPI | Flask | Django |
|---|---|---|---|
| Async support | Native (async/await) | Limited (Flask 2.x+) | Complex (ASGI setup) |
| Request validation | Automatic (Pydantic) | Manual | Manual |
| Performance | High (Starlette-based) | Moderate | Moderate |
| API documentation | Auto-generated Swagger/OpenAPI | Requires Flasgger | Requires DRF |
| Learning curve | Low | Low | High |
| Type safety | Built-in | None | None |

**Why FastAPI:** Automatic request/response validation via Pydantic eliminates an entire class of bugs. Native async support means the embedding model inference and LLM calls don't block the server. Auto-generated Swagger docs make testing the API trivially easy — no extra tooling needed.

### Uvicorn
**Chosen over:** Gunicorn, Daphne, Hypercorn

ASGI server that natively supports HTTP/2, WebSockets, and graceful shutdown. Chosen because FastAPI is an ASGI framework — WSGI servers (Gunicorn with workers) add latency through the sync-to-async bridge.

### Pydantic v2
**Chosen over:** attrs, dataclasses, marshmallow

Pydantic v2 is 5-50x faster than v1 (core rewrite in Rust via `pydantic-core`). Used everywhere:
- `src/config/settings.py` — `BaseSettings` loads `.env` with full type validation at startup
- `src/schema/legal_document.py` — `LegalDocument` and `LegalCorpus` models
- `src/api/request_models.py` — `AskRequest`, `AskResponse`, `HealthResponse`
- All internal data models (`DocumentChunk`, `RetrievalResult`, `TelemetryEvent`)

**Alternative considered:** Plain `dataclasses` were used for `DocumentData` in the ingestion layer to keep it lightweight — Pydantic overhead is unnecessary for intermediate data that passes through quickly.

### pydantic-settings
**Chosen over:** python-dotenv (manual), os.environ

`BaseSettings` automatically reads from `.env` file, environment variables, and validates types at import time. If `GROQ_API_KEY` is missing or `LLM_TEMPERATURE` is not a float, the app crashes immediately at startup — not at runtime when someone makes a request.

---

## RAG Framework

### LlamaIndex
**Chosen over:** LangChain, Haystack, custom implementation

| Criteria | LlamaIndex | LangChain | Haystack | Custom |
|---|---|---|---|---|
| RAG focus | Native (indexing-centric) | General LLM framework | Search-centric | Full control |
| Data connectors | 150+ | 200+ (via LangChain Hub) | 50+ | Build yourself |
| Ease of use | High | Moderate | Moderate | Low |
| Flexibility | Moderate | High | Moderate | Very High |
| Community | Growing | Very large | Moderate | N/A |

**Why LlamaIndex:** The project's indexing-centric philosophy aligns perfectly with a RAG system — documents are loaded, parsed, indexed, and queried. However, in this project we use LlamaIndex minimally (primarily for its ecosystem compatibility) because the custom pipeline gives us more control over the legal-specific chunking and retrieval.

**Actual usage in this project:** LlamaIndex is declared as a dependency but the retrieval pipeline (FAISS, BM25, hybrid fusion) is built from scratch. LlamaIndex would be used for advanced features like query routing, agents, or when we need its data connectors for additional document formats.

---

## Embeddings

### Sentence-Transformers (BAAI/bge-large-en-v1.5)
**Chosen over:** OpenAI embeddings (text-embedding-3-small/large), Cohere embeddings, Instructor-XL, all-MiniLM-L6-v2

| Criteria | bge-large-en-v1.5 | OpenAI text-embedding-3 | all-MiniLM-L6-v2 |
|---|---|---|---|
| Dimension | 1024 | 1536 | 384 |
| Open source | Yes | No | Yes |
| Cost | Free (local) | $0.13/1M tokens | Free (local) |
| MTEB Score | 64.23 | 62.26 (small) | 57.01 |
| Model size | 1.34 GB | API call | 80 MB |
| Inference speed | ~50ms/doc (MPS) | ~200ms (network) | ~5ms/doc |

**Why BAAI/bge-large-en-v1.5:**
- **No recurring cost** — runs locally, no per-query API fees
- **MTEB leaderboard top** — among the best open-source embedding models
- **1024 dimensions** — good balance of precision and storage (FAISS IndexFlatIP handles this easily)
- **Normalized embeddings by default** — `normalize_embeddings=True` gives L2-normed vectors ready for cosine similarity

**Trade-off:** Larger model means slower inference (~11s for 5 chunks on MPS). For production, you'd either:
1. Pre-compute all embeddings at build time (done in Phase 5)
2. Use a smaller model (e.g., `all-MiniLM-L6-v2`) for real-time queries if latency is critical
3. Move to GPU inference on cloud

---

## Vector Database

### FAISS (IndexFlatIP + IndexIDMap)
**Chosen over:** Pinecone, Weaviate, Qdrant, ChromaDB, Milvus

| Criteria | FAISS (local) | Pinecone | ChromaDB | Qdrant |
|---|---|---|---|---|
| Hosting | Local (file-based) | Cloud SaaS | Local/Embedded | Self-hosted/Cloud |
| Cost | Free | $0.133/hr (starter) | Free | Free tier available |
| Search type | Exact (IndexFlat) | Approximate (HNSW) | Approximate/HNSW | Approximate/HNSW |
| Incremental add | Yes (add_with_ids) | Yes | Yes | Yes |
| Persistence | File (.faiss) | Managed | SQLite | Disk/File |
| Setup complexity | None (pip install) | API key register | None | Docker |

**Why FAISS:**
- **Zero infrastructure** — no server, no Docker, no API keys. A single file on disk.
- **Exact search** — `IndexFlatIP` is brute-force but with only 1638 vectors it's instant (~1ms). No need for approximate search at this scale.
- **IndexIDMap** — keeps our chunk IDs tied to FAISS internal IDs, enabling incremental updates without full rebuild
- **FAISS is NOT the source of truth** — vectors are saved in `data/embeddings/vectors.json` (JSON). The FAISS index is rebuilt from this JSON at any time. If the index gets corrupted, delete the `.faiss` file and rebuild in 2 seconds.

**When to migrate:** When the corpus exceeds ~100K vectors, switch to `IndexFlatIP` → `IndexIVFFlat` (approximate) or migrate to a vector DB like Qdrant.

---

## Keyword Retrieval

### rank-bm25 (BM25Okapi)
**Chosen over:** Elasticsearch, Whoosh, sqlite FTS5, TfidfVectorizer

| Criteria | rank-bm25 | Elasticsearch | Whoosh | sqlite FTS5 |
|---|---|---|---|---|
| Hosting | In-process | Server required | In-process | In-process |
| Setup | pip install | Docker/Cloud | pip install | Built-in |
| BM25 variant | Okapi, L, etc. | Custom BM25 | BM25 | BM25 |
| Persistence | Pickle file | Managed index | File-based | SQLite DB |
| Search speed | ~1ms (1600 docs) | ~10ms | ~50ms | ~20ms |
| Legal abbreviations | Custom (in code) | Analyzer plugins | Custom | Manual |

**Why rank-bm25:**
- **Simple and fast** — `BM25Okapi(chunks).get_scores(query)` is all you need. 1612 documents search in ~1ms.
- **Customizable tokenization** — we expand legal abbreviations (IPC → Indian Penal Code, BNS → Bharatiya Nyaya Sanhita) before BM25 tokenization, which is impossible with Elasticsearch without custom analyzers.
- **Pickle persistence** — the entire BM25 index is a single `.pkl` file. No server, no config, no schema.

**Trade-off:** No distributed search, no relevance tuning UI. For production scale (>100K docs), migrate to Elasticsearch or Meilisearch.

---

## LLM

### Groq (Llama 3.3 70B)
**Chosen over:** OpenAI GPT-4, Anthropic Claude, Google Gemini, Ollama (local), Together AI

| Criteria | Groq (Llama 3.3 70B) | OpenAI GPT-4 | Ollama (local) | Together AI |
|---|---|---|---|---|
| Speed | ~1500 tok/s | ~100 tok/s | ~20 tok/s (CPU) | ~200 tok/s |
| Cost | Free tier available | $0.03/1K tok | Free (compute) | $0.90/1M tok |
| Open model | Yes (Llama 3.3) | No (GPT-4) | Any | Open models |
| API format | OpenAI-compatible | Native | Own SDK | OpenAI-compatible |
| Rate limits | 30 req/min (free) | 500 req/min (T1) | Unlimited | 100 req/min |

**Why Groq:**
- **LPU (Language Processing Unit)** — custom hardware that makes Llama 3.3 70B run at 1500+ tokens/second. A legal answer that would take 10 seconds on OpenAI takes <1 second on Groq.
- **Free tier** — 30 requests/minute and 14,400 requests/day free. Entirely sufficient for development and demo.
- **OpenAI-compatible SDK** — the `groq` Python SDK uses the same interface as OpenAI's. If you want to switch to GPT-4, change one line: `Groq(api_key=...)` → `OpenAI(api_key=...)`.

**Why temperature=0:** Legal answers must be deterministic. Temperature=0 means the same query + same context always produces the same answer. No creativity, no hallucination.

---

## Document Processing

### PyMuPDF (fitz)
**Chosen over:** pdfplumber, PyPDF2, pdfminer, Camelot

| Criteria | PyMuPDF | pdfplumber | PyPDF2 | pdfminer |
|---|---|---|---|---|
| Speed | Fastest (C-based) | Moderate | Moderate | Slow |
| Text extraction | Good | Excellent (with layout) | Basic | Excellent |
| Table extraction | Limited | Good | None | Good |
| Dependencies | None (self-contained) | pdfminer + PIL | None | None |
| License | AGPL (commercial?) | MIT | BSD | MIT |

**Why PyMuPDF:** 10x faster than pdfplumber for text extraction. For legal documents (BNS = 260 pages, IPC = 110 pages), speed matters. The AGPL license is only a concern if you embed PyMuPDF in a proprietary product — not an issue for this open-source project.

### python-docx
The standard library for .docx files. Handles paragraphs, tables, headers, footers. No alternatives worth considering for DOCX.

### NLTK
**Chosen over:** spaCy, stanza, tokenizers (HuggingFace)

NLTK is used ONLY for:
- `word_tokenize` — sentence tokenization for BM25
- `stopwords` — stopword removal for BM25

**Why not spaCy:** Overkill for just tokenization. spaCy loads a full 500MB model pipeline. NLTK loads small text files. For BM25 preprocessing, simple tokenization is all we need.

---

## Logging & Telemetry

### structlog
**Chosen over:** stdlib logging, loguru, python-json-logger

| Criteria | structlog | stdlib logging | loguru | python-json-logger |
|---|---|---|---|---|
| Structured output | Native | Custom Formatter | Native | JSON format |
| Composability | High (processors) | Moderate | Low | Low |
| Performance | Good | Good | Good | Good |
| OpenTelemetry compat | Easy (processors) | Custom | Custom | Custom |
| Popularity | Growing | Standard | Moderate | Low |

**Why structlog:** The processor pipeline architecture is future-proof. When you migrate to OpenTelemetry, you replace the structlog processors (not the log calls). Every log line is structured JSON automatically — no manual `json.dumps()`.

---

## Testing

### pytest
**Chosen over:** unittest, nose

The industry standard. No contest. Fixtures, parametrization, `TestClient`, `pytest-asyncio` for async FastAPI testing. All tests use plain `assert` statements.

### pytest-asyncio
Required for testing async FastAPI routes with `TestClient`. Configured with `asyncio_mode = "auto"` in `pyproject.toml`.

---

## Evaluation

### RAGAS
**Chosen over:** TruLens, DeepEval, custom evaluation

RAGAS provides standard metrics (faithfulness, answer relevancy, context precision, context recall) that are widely recognized. The evaluation pipeline in Phase 15 uses these metrics independently of the inference pipeline — no production impact.

---

## Key Architecture Decisions

### Why JSON corpus as single source of truth?
- FAISS index gets corrupted → delete and rebuild from JSON
- BM25 index gets corrupted → delete and rebuild from JSON
- JSON is human-readable, diff-able in git, parseable by any tool
- No database dependency for the core data
- If you need to migrate to a different vector DB, you read the JSON corpus, not the FAISS file

### Why hybrid retrieval (FAISS + BM25)?
- **Vector search** (FAISS) finds semantically similar content. "What is the punishment for murder?" → matches murder sections even if the word "murder" isn't explicitly in the query (through embedding similarity).
- **Keyword search** (BM25) finds exact matches. "Section 302" → matches documents containing "302". Abbreviation expansion (IPC → Indian Penal Code) ensures even abbreviated queries work.
- **RRF Fusion** combines both robustly. RRF doesn't care about score scale differences (FAISS = 0-1, BM25 = 0-20+). It just uses ranks.

### Cross-encoder Reranking (Optional Post-Fusion Step)
**Library:** `sentence-transformers` (`cross-encoder/ms-marco-MiniLM-L-6-v2`)

After the hybrid fusion step, a cross-encoder can rerank the top-k results. Unlike bi-encoders (which produce a single vector per document), cross-encoders process the query and each candidate document together through a transformer — significantly more accurate but much slower.

| Criteria | Cross-encoder | Bi-encoder (FAISS) |
|---|---|---|
| Speed | ~100ms per query-doc pair | ~50ms for 1000 docs (pre-computed) |
| Accuracy | State-of-the-art (pairwise scoring) | Good (cosine similarity) |
| Use case | Rerank top 10–20 results | Initial retrieval from 1000s of docs |

**Architecture:**
- `Reranker` ABC with `CrossEncoderReranker` (actual model), `NoopReranker` (pass-through)
- Runs only on the top-k results AFTER hybrid fusion — so at most 10–20 pairs
- Default model: `cross-encoder/ms-marco-MiniLM-L-6-v2` (~400MB, auto-downloads on first use)
- Optional: pass `reranker=None` to skip reranking entirely

### Query Rewriting (Pre-Retrieval Step)
**Library:** Custom implementation

A `QueryRewriter` ABC that transforms the user's raw query before it hits the retrieval pipeline. Currently one implementation:

| Implementation | Mechanism | Use case |
|---|---|---|
| `LegalQueryExpander` | Regex-based abbreviation map | IPC→Indian Penal Code, SC→Supreme Court, BNS→Bharatiya Nyaya Sanhita |

Integrated into `PipelineOrchestrator.ask()` as a step between guardrail checks and retrieval — the rewritten query is used for both FAISS vector search and BM25 keyword search.

### User-Uploaded PDFs (POST /upload)
**Endpoint:** `POST /upload` (multipart form-data)

The upload → ingest flow (handled in `src/api/routes.py`):

1. **Save** — uploaded file saved to a temporary directory
2. **Load & chunk** — uses `load_document()` and `HierarchicalChunker`
3. **Embed** — runs through `EmbeddingPipeline` for vector generation
4. **Store** — vectors and chunks saved to an ephemeral session store (TTL: 30 min)

BM25 is NOT incrementally updated (requires full rebuild). For production, schedule periodic BM25 rebuilds or migrate to Elasticsearch for incremental keyword indexing.

**Supported formats:** `.pdf`

### Why custom chunking instead of LlamaIndex's default?
Legal documents have inherent hierarchy (Act → Chapter → Section → Clause). LlamaIndex's default `SentenceSplitter` splits by token count, which breaks legal boundaries. Our `HierarchicalChunker` preserves the legal tree structure.

### Why not Jinja2 for prompt templates?
Python's `string.Template` with `str.replace()` is sufficient for the current prompt structure. Adding Jinja2 would be a dependency for `{% for %}` loops that we handle in Python code anyway. Template files (`.txt`) keep prompts editable by non-developers.

### Why guardrails in layers?
1. **Pre-retrieval** (injection, scope) — cheap regex checks, no model calls
2. **Post-retrieval** (evidence count) — check retrieval quality before calling LLM
3. **Post-generation** (citation enforcement, disclaimer) — verify LLM output before returning

Each layer can independently trigger a refusal response, saving API costs and preventing bad outputs. Confidence scoring (`ConfidenceEngine`) runs across all guardrail results to produce a final score.
