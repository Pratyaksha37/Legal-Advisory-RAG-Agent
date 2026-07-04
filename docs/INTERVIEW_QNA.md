# Interview Questions & Answers — Legal RAG Platform

---

## Architecture & Design

### Q1: Explain the overall architecture of this project.

```
User Query → Guardrails (injection/scope) → Hybrid Retrieval (FAISS + BM25) 
→ Prompt Builder → LLM (Groq) → Guardrails (citation) → Confidence → Response
```

The system has 6 layers:
1. **Ingestion Layer** — Loads PDF/DOCX/TXT/JSON, cleans text, extracts metadata
2. **Schema Layer** — Converts raw text into structured `LegalDocument` objects with typed fields
3. **Chunking Layer** — Splits documents hierarchically (Act → Chapter → Section → Clause)
4. **Retrieval Layer** — Dual-path: FAISS (vector similarity) + BM25 (keyword) fused via RRF
5. **Generation Layer** — Builds grounded prompts, calls Groq LLM, enforces citations
6. **API Layer** — Thin FastAPI endpoints (`POST /ask`, `GET /health`), all logic in orchestration pipeline

Each layer is independently testable, follows the Single Responsibility Principle, and communicates through well-defined data models.

---

### Q2: Why hybrid retrieval? Why not just vector search or just BM25?

| Scenario | FAISS | BM25 | Hybrid |
|---|---|---|---|
| "Punishment for murder" | ✓ (semantic match) | ✗ (no keyword overlap) | ✓ |
| "Section 302" | ✗ (number 302 has no semantic meaning) | ✓ (exact keyword match) | ✓ |
| "BNS provision on theft" | ✓ (theft embedded) | ✓ (BNS expanded to full name) | ✓ (both contribute) |

Vector search is blind to exact section numbers. BM25 is blind to semantic meaning. Hybrid retrieval via RRF (Reciprocal Rank Fusion) takes the best of both: `score = 1/(k + rank_vector) + 1/(k + rank_bm25)`. RRF is parameter-robust and handles score scale differences naturally.

---

### Q3: How does the chunking engine work? Why not use LlamaIndex's default chunking?

LlamaIndex's default `SentenceSplitter` breaks text at token count boundaries — this would split a Section in half. Legal documents have inherent hierarchy:

```
Act
├── Chapter I
│   ├── Section 1
│   │   ├── Clause (a)
│   │   └── Clause (b)
│   └── Section 2
└── Chapter II
    └── Section 3
```

Our `HierarchicalChunker` uses regex patterns to detect boundaries (`Chapter \d+`, `Section \d+`, `Article \d+`, `Rule \d+`, `\([a-z]\)`), creates one chunk per legal unit, and stores parent-child relationships. This preserves legal context — when you retrieve a clause, you know which section and act it belongs to.

---

### Q4: Explain the confidence engine. How is confidence calculated?

Three weighted factors computed by the `ConfidenceEngine`:

```
Confidence = 0.4 × RetrievalScore + 0.3 × CitationScore + 0.3 × GuardrailScore
```

- **RetrievalScore (40%)**: Max vector similarity + max BM25 score + coverage ratio (capped at min(5 docs / 5, 1))
- **CitationScore (30%)**: 1.0 if the LLM response cites the retrieved sections, 0.2 if citations are missing
- **GuardrailScore (30%)**: Fraction of guardrail checks that passed (injection, scope, citation)

If confidence < threshold (default 0.35), the system returns a refusal instead of the LLM response. This prevents the system from answering when it doesn't have reliable evidence.

---

## Technical Decisions

### Q5: Why FAISS over Pinecone/Qdrant/ChromaDB?

This project's corpus is ~1600 chunks — at this scale, a managed vector database is unnecessary overhead. FAISS gives:
- **Zero infrastructure**: A single `.faiss` file on disk, no Docker, no network calls
- **Exact search**: `IndexFlatIP` is brute-force but completes in ~1ms for 1600 vectors
- **Cost**: Free, no API charges

When the corpus grows to >100K vectors, we'd switch to `IndexIVFFlat` (approximate, same codebase) or migrate to Qdrant. The architecture is designed for this — FAISS is built from JSON corpus at any time, so switching vector stores means writing a new `search()` implementation.

---

### Q6: Why Groq over OpenAI/Claude?

Three reasons:
1. **Speed**: Groq's LPU hardware runs Llama 3.3 70B at 1500+ tok/s vs OpenAI's ~100 tok/s. Legal responses in <1 second.
2. **Cost**: Free tier handles 30 req/min, sufficient for development. Production would cost significantly less than OpenAI.
3. **Open model**: Llama 3.3 is open-source. If Groq goes down, switch to Together AI or self-host with a single config change.

The `LLMClient` class is 40 lines and wraps the Groq SDK. To switch LLM providers, you change:
```python
self.client = Groq(api_key=api_key)  # → OpenAI(api_key=api_key)
```

---

### Q7: Explain the guardrails system. What happens if a guardrail fails?

Guardrails are checked in order, and any failure short-circuits the pipeline:

```
Query arrives
├── InjectionDetector: Regex check (11 patterns)
│   └── FAIL → Return refusal immediately (no LLM cost)
├── ScopeChecker: Regex check (8 in-scope + 6 out-of-scope patterns)
│   └── FAIL → Return refusal (no LLM cost)
├── Retrieval: Gets documents
│   └── 0 documents found → Return refusal (no LLM cost)
├── LLM generates answer
  ├── CitationEnforcer: Checks citations in response match retrieved docs
  │   └── FAIL → Lower confidence score
  ├── ConfidenceEngine: Computes overall score (retrieval 40% + citation 30% + guardrail 30%)
  │   └── Below threshold → Replace LLM response with refusal
  └── Disclaimer appended
```

Failures at each stage result in appropriate refusal messages. The user gets a response either way — never a crash.

---

### Q8: How is the system future-proofed for multilingual support?

1. **Prompt templates are files** (`src/generation/templates/grounding.txt`). Adding Hindi support = creating `grounding.hi.txt` with translated instructions.
2. **Embedding model is configurable** — swap `BAAI/bge-large-en-v1.5` for a multilingual model like `intfloat/multilingual-e5-large` in `.env`.
3. **LLM model is configurable** — Groq supports Llama 3.3 which has multilingual capability. Switch to a Hindi-optimized model via `.env`.
4. **Schema fields are language-agnostic** — `LegalDocument.title` and `LegalDocument.text` can hold any UTF-8 content.

No code changes needed — only configuration and content.

---

### Q9: How does the system prevent hallucinations?

Three mechanisms work together:

1. **Prompt-level**: The grounding template explicitly says *"Answer ONLY from the provided context. Do not use your own knowledge."* and *"Do not fabricate statutes, sections, or citations."*
2. **Retrieval-level**: If no relevant documents are found (confidence < 0.6), the system refuses to answer. The LLM never generates from its training data alone.
3. **Post-hoc**: `CitationEnforcer` checks the LLM response contains citations that actually exist in the retrieved context. If citations are missing, confidence drops.

These three layers make it extremely difficult for the LLM to hallucinate undetected.

---

### Q10: How would you scale this system for production?

**Phase 1 — Same architecture, better hardware:**
- Use GPU (A10G or better) for embedding inference — reduces 11s → 200ms
- Increase Groq rate limits (paid tier)
- Use `uvicorn --workers 4` for parallel requests

**Phase 2 — Replace local storage with cloud infrastructure:**
- Move FAISS and BM25 to be built on server startup (not committed to git)
- Telemetry → OpenTelemetry → Grafana/Loki
- Corpus → AWS S3 or HuggingFace Datasets

**Phase 3 — Distributed retrieval:**
- Migrate FAISS → Qdrant/Pinecone for 100K+ vector scaling
- Migrate BM25 → Elasticsearch for distributed keyword search
- Add Redis caching for frequent queries

**Phase 4 — Advanced:**
- Cross-encoder reranking (Cohere rerank or local cross-encoder) for 2nd-pass ranking
- Query rewriting for ambiguous questions
- Graph-based retrieval for case-law reasoning

---

## Code & Implementation

### Q11: Walk through the data flow from PDF to answer.

```
PDF file
  → PDFLoader.load() [PyMuPDF extracts text page by page]
  → TextCleaner.clean() [removes headers/footers, normalizes whitespace]
  → MetadataExtractor.extract() [filename → year, act name; content → doc type]
  → DocumentData(text, metadata)

  → CorpusBuilder.build_document()
  → LegalDocument(id="section/abc", title="BNS", text="...", section_number="302")

  → HierarchicalChunker.chunk()
  → [DocumentChunk(section_302, parent=chapter_16, level=4), ...]

  → EmbeddingPipeline.embed_chunks()
  → VectorStore(vector_id → chunk_id, vector_id → embedding[1024])

  → FAISSIndexManager.build() → index.faiss (IndexIDMap, 1638 vectors)
  → BM25Engine.build() → bm25_index.pkl

  User query "What is murder?"
  → InjectionDetector → ScopeChecker → pass
  → HybridRetriever.retrieve()
    → FAISS search (normalized query embedding → similarity scores)
    → BM25 search (tokenized query → BM25 scores)
    → RRF fusion → deduplication → top-K results
  → PromptBuilder.build_grounded_prompt(query, retrieved_docs)
  → LLMClient.generate(prompt) → response text
  → CitationEnforcer → ConfidenceEngine
  → Disclaimer appended
  → AskResponse returned
```

---

### Q12: What test coverage does the project have? How are tests organized?

110 tests across 9 modules:
- **Unit tests** per layer (ingestion, schema, chunking, embeddings, retrieval, guardrails)
- **Integration tests** (pipeline orchestration, API request/response models)
- **Model-dependent tests** (embedding encode, FAISS build/search) run with the real model

Tests use pytest fixtures (`conftest.py`) with sample legal text, mock DocumentData, and temporary directories. Model-dependent tests are isolated and run on-demand. The FastAPI `TestClient` tests the routes without starting a server.

---

### Q13: How does error handling work across layers?

Every layer has its own exception type inheriting from `LegalRAGError`:

```
LegalRAGError
├── ConfigurationError    (missing API key, bad .env values)
├── IngestionError        (PDF corruption, unsupported format)
├── SchemaValidationError (invalid LegalDocument fields)
├── ChunkingError         (unprocessable text)
├── EmbeddingError        (model load failure)
├── RetrievalError        (FAISS/BM25 not loaded)
├── GenerationError       (LLM timeout, API error)
├── GuardrailError        (injection detected, out of scope)
└── PipelineError         (orchestration failure)
```

Each error is caught at the pipeline level in `PipelineOrchestrator.ask()`, logged with the span_id, and returned as a user-friendly refusal message. The API never returns a 500 error — always a 200 with an error description.

---

### Q14: Why structlog instead of standard Python logging?

Standard logging outputs lines like:
```
INFO:root:Application started
```

structlog outputs:
```json
{"event": "Application started", "app_name": "legal-rag", "timestamp": "2026-06-15T18:26:52", "level": "info"}
```

This is machine-parseable out of the box. When you add OpenTelemetry later, you replace the structlog processor pipeline — not the 200+ `logger.info()` calls throughout the code. The processor architecture makes migration trivial.

---

### Q15: If you had to add user-uploaded PDFs tomorrow, what would you change?

Almost nothing:
1. Add a `POST /upload` endpoint that saves the PDF to `data/raw/` with a unique session ID prefix
2. Run `load_document()` → `CorpusBuilder.build_document()` → `HierarchicalChunker.chunk()` → `EmbeddingPipeline.embed_chunks()` for the new file
3. Call `FAISSIndexManager.add_vectors()` and `BM25Engine.add_chunks()` (incremental methods already exist)
4. The user's session ID filters the search scope

All infrastructure is in place. The `LoaderFactory` is extensible for custom formats. Phase 17 of the plan explicitly prepared for this.
