"""Tests for HttpOnly cookie-based session identification, conversation history, expiry, and CORS/CSRF."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.routes import ephemeral_store
from src.chunking.chunk_models import ChunkResult, DocumentChunk
from src.config.settings import settings
from src.generation import PromptBuilder
from src.guardrails import CitationEnforcer, Disclaimer, InjectionDetector, ScopeChecker
from src.confidence import ConfidenceEngine
from src.pipeline.orchestrator import PipelineOrchestrator
from src.retrieval.retrieval_result import HybridResult, RetrievalResult


@pytest.fixture(autouse=True)
def clear_ephemeral_store():
    ephemeral_store._sessions.clear()
    ephemeral_store._ttl = settings.session_ttl_seconds
    yield
    ephemeral_store._sessions.clear()
    ephemeral_store._ttl = settings.session_ttl_seconds


def _make_test_pipeline():
    pipeline = PipelineOrchestrator.__new__(PipelineOrchestrator)
    pipeline.injection_detector = InjectionDetector()
    pipeline.scope_checker = ScopeChecker()
    pipeline.citation_enforcer = CitationEnforcer()
    pipeline.disclaimer = Disclaimer()
    pipeline.confidence_engine = ConfidenceEngine(threshold=0.35)
    pipeline.prompt_builder = PromptBuilder()
    pipeline.query_rewriter = None
    pipeline.reranker = None
    pipeline.telemetry = MagicMock()

    def _fake_retrieve(query, top_k=None, session_vectors=None, session_chunks=None):
        results = []
        if session_chunks:
            for idx, c in enumerate(session_chunks[:3]):
                results.append(
                    RetrievalResult(
                        chunk_id=c["chunk_id"],
                        text=c["text"],
                        heading=c.get("heading"),
                        document_title=c.get("metadata", {}).get("source_doc_title", "Uploaded"),
                        act_name=c.get("metadata", {}).get("act_name"),
                        vector_score=0.85 - idx * 0.05,
                        combined_score=0.9 - idx * 0.05,
                        metadata=c.get("metadata", {}),
                    )
                )
        else:
            results.append(
                RetrievalResult(
                    chunk_id="chk/const/21",
                    text="Article 21. Protection of life and personal liberty.",
                    heading="Article 21",
                    document_title="Constitution of India",
                    act_name="Constitution of India",
                    vector_score=0.8,
                    combined_score=0.85,
                    metadata={"act_name": "Constitution of India"},
                )
            )
        return HybridResult(query=query, results=results, total_results=len(results))

    pipeline.retriever = MagicMock()
    pipeline.retriever.retrieve.side_effect = _fake_retrieve
    pipeline.llm = MagicMock()
    pipeline.llm.generate.side_effect = lambda prompt: MagicMock(
        text="Under the agreement's termination clause, either party may terminate with 30 days notice."
        if "termination" in prompt.lower()
        else "This employment agreement governs confidentiality and termination terms.",
        model="openai/gpt-oss-120b",
        usage={"total_tokens": 120},
        latency_ms=50.0,
    )
    return pipeline


def _mock_upload_dependencies(doc_text: str):
    fake_chunk = DocumentChunk(
        chunk_id="chk/up/001",
        document_id="doc/up",
        text=doc_text,
        hierarchy_level=1,
        heading="Clause 1: Termination",
        chunk_type="clause",
        metadata={"source_doc_title": "contract.pdf", "act_name": "Employment Contract"},
    )
    fake_chunk_result = ChunkResult(chunks=[fake_chunk], document_id="doc/up", total_chunks=1)
    fake_vs = MagicMock()
    fake_vs.vector_ids = ["vec/001"]
    fake_vs.get_vector.return_value = [0.1] * 384
    fake_vs.get_chunk_id.return_value = "chk/up/001"
    return fake_chunk_result, fake_vs


class TestCookieBasedSessions:
    def test_upload_sets_httponly_cookie_and_followup_uses_history(self):
        from src.main import app

        fake_chunk_result, fake_vs = _mock_upload_dependencies(
            "Employment Agreement: Clause 5 covers termination upon 30 days written notice."
        )

        with (
            patch("src.main.PipelineOrchestrator.initialize", return_value=None),
            patch("src.api.routes.load_document", return_value=MagicMock()),
            patch("src.api.routes.CorpusBuilder") as mock_cb,
            patch("src.api.routes.HierarchicalChunker") as mock_hc,
            patch("src.api.routes.EmbeddingPipeline") as mock_ep,
        ):
            mock_cb.return_value.build_document.return_value = MagicMock()
            mock_hc.return_value.chunk.return_value = fake_chunk_result
            mock_ep.return_value.embed_chunks.return_value = fake_vs

            with TestClient(app) as client:
                app.state.pipeline = _make_test_pipeline()

                # 1-2. Upload sets HttpOnly session cookie
                up = client.post(
                    "/upload",
                    files={"file": ("contract.pdf", b"%PDF-1.4 fake", "application/pdf")},
                )
                assert up.status_code == 200
                set_cookie = up.headers.get("set-cookie", "")
                assert settings.session_cookie_name in set_cookie
                assert "HttpOnly" in set_cookie
                sid = client.cookies.get(settings.session_cookie_name)
                assert sid and len(sid) >= 32

                # 3. Initial question uses uploaded doc automatically via cookie
                r1 = client.post("/ask", json={"query": "What is this document about?"})
                assert r1.status_code == 200
                assert r1.json()["retrieved_documents"][0]["chunk_id"] == "chk/up/001"

                # 4-5. Follow-up with pronoun passes conversation history + uploaded doc
                r2 = client.post("/ask", json={"query": "What about its termination?"})
                assert r2.status_code == 200
                last_prompt = app.state.pipeline.llm.generate.call_args[0][0]
                assert "CONVERSATION HISTORY:" in last_prompt
                assert "What is this document about?" in last_prompt
                assert "termination" in r2.json()["answer"].lower()

                # Retrieval query was enriched with previous user turn due to pronoun "its"
                last_retrieve_query = app.state.pipeline.retriever.retrieve.call_args[0][0]
                assert "What is this document about?" in last_retrieve_query

    def test_https_sets_secure_samesite_none_cookie(self):
        from src.main import app

        fake_chunk_result, fake_vs = _mock_upload_dependencies("Sample clause text.")

        with (
            patch("src.main.PipelineOrchestrator.initialize", return_value=None),
            patch("src.api.routes.load_document", return_value=MagicMock()),
            patch("src.api.routes.CorpusBuilder") as mock_cb,
            patch("src.api.routes.HierarchicalChunker") as mock_hc,
            patch("src.api.routes.EmbeddingPipeline") as mock_ep,
        ):
            mock_cb.return_value.build_document.return_value = MagicMock()
            mock_hc.return_value.chunk.return_value = fake_chunk_result
            mock_ep.return_value.embed_chunks.return_value = fake_vs

            with TestClient(app) as client:
                app.state.pipeline = _make_test_pipeline()
                up = client.post(
                    "/upload",
                    files={"file": ("contract.pdf", b"%PDF-1.4 fake", "application/pdf")},
                    headers={
                        "X-Forwarded-Proto": "https",
                        "Origin": "http://localhost:5173",
                    },
                )
                assert up.status_code == 200
                cookie_header = up.headers.get("set-cookie", "").lower()
                assert "httponly" in cookie_header
                assert "secure" in cookie_header
                assert "samesite=none" in cookie_header

    def test_session_isolation_between_clients(self):
        from src.main import app

        fake_chunk_result, fake_vs = _mock_upload_dependencies("Confidential NDA for Client A.")

        with (
            patch("src.main.PipelineOrchestrator.initialize", return_value=None),
            patch("src.api.routes.load_document", return_value=MagicMock()),
            patch("src.api.routes.CorpusBuilder") as mock_cb,
            patch("src.api.routes.HierarchicalChunker") as mock_hc,
            patch("src.api.routes.EmbeddingPipeline") as mock_ep,
        ):
            mock_cb.return_value.build_document.return_value = MagicMock()
            mock_hc.return_value.chunk.return_value = fake_chunk_result
            mock_ep.return_value.embed_chunks.return_value = fake_vs

            with TestClient(app) as client_a, TestClient(app) as client_b:
                app.state.pipeline = _make_test_pipeline()

                client_a.post(
                    "/upload",
                    files={"file": ("nda.pdf", b"%PDF-1.4 fake", "application/pdf")},
                )
                # Client B has no access to Client A's uploaded doc or history
                r_b = client_b.post("/ask", json={"query": "What is Article 21?"})
                assert r_b.status_code == 200
                assert r_b.json()["retrieved_documents"][0]["chunk_id"] == "chk/const/21"

                st_b = client_b.get("/session").json()
                assert st_b["file_names"] == []

    def test_delete_session_and_expiry_cleanup(self):
        from src.main import app

        fake_chunk_result, fake_vs = _mock_upload_dependencies("Temporary doc.")

        with (
            patch("src.main.PipelineOrchestrator.initialize", return_value=None),
            patch("src.api.routes.load_document", return_value=MagicMock()),
            patch("src.api.routes.CorpusBuilder") as mock_cb,
            patch("src.api.routes.HierarchicalChunker") as mock_hc,
            patch("src.api.routes.EmbeddingPipeline") as mock_ep,
        ):
            mock_cb.return_value.build_document.return_value = MagicMock()
            mock_hc.return_value.chunk.return_value = fake_chunk_result
            mock_ep.return_value.embed_chunks.return_value = fake_vs

            with TestClient(app) as client:
                app.state.pipeline = _make_test_pipeline()

                client.post(
                    "/upload",
                    files={"file": ("temp.pdf", b"%PDF-1.4 fake", "application/pdf")},
                )
                assert client.get("/session").json()["active"] is True

                # Explicit deletion clears memory and cookie
                del_resp = client.delete("/session")
                assert del_resp.status_code == 200
                assert del_resp.json()["status"] == "cleared"
                assert "Max-Age=0" in del_resp.headers.get("set-cookie", "") or 'expires=' in del_resp.headers.get("set-cookie", "").lower()
                assert len(ephemeral_store._sessions) == 0

                # Re-upload then simulate expiry
                client.post(
                    "/upload",
                    files={"file": ("temp2.pdf", b"%PDF-1.4 fake", "application/pdf")},
                )
                sid = client.cookies.get(settings.session_cookie_name)
                ephemeral_store._sessions[sid].last_active -= (settings.session_ttl_seconds + 10)

                # Expired session is rejected immediately and cleaned up
                st = client.get("/session")
                assert st.json()["active"] is False
                assert sid not in ephemeral_store._sessions

    def test_cors_and_csrf_origin_protection(self):
        from src.main import app

        with patch("src.main.PipelineOrchestrator.initialize", return_value=None):
            with TestClient(app) as client:
                app.state.pipeline = _make_test_pipeline()

                # Allowed origin gets credentialed CORS headers
                r_ok = client.post(
                    "/ask",
                    json={"query": "What is Article 21?"},
                    headers={"Origin": "http://localhost:5173"},
                )
                assert r_ok.status_code == 200
                assert r_ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
                assert r_ok.headers.get("access-control-allow-credentials") == "true"

                # Disallowed origin rejected by CSRF check
                r_bad = client.post(
                    "/ask",
                    json={"query": "What is Article 21?"},
                    headers={"Origin": "https://evil.example.com"},
                )
                assert r_bad.status_code == 403
