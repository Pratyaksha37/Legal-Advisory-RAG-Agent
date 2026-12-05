"""Tests for isolated, dynamic uploaded document identification and summarization."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.routes import ephemeral_store
from src.chunking.chunk_models import ChunkResult, DocumentChunk
from src.confidence import ConfidenceEngine
from src.generation import PromptBuilder
from src.guardrails import CitationEnforcer, Disclaimer, InjectionDetector, ScopeChecker
from src.pipeline.orchestrator import PipelineOrchestrator
from src.retrieval.retrieval_result import HybridResult, RetrievalResult


@pytest.fixture(autouse=True)
def reset_store():
    ephemeral_store._sessions.clear()
    yield
    ephemeral_store._sessions.clear()


def _build_pipeline():
    p = PipelineOrchestrator.__new__(PipelineOrchestrator)
    p.injection_detector = InjectionDetector()
    p.scope_checker = ScopeChecker()
    p.citation_enforcer = CitationEnforcer()
    p.disclaimer = Disclaimer()
    p.confidence_engine = ConfidenceEngine(threshold=0.35)
    p.prompt_builder = PromptBuilder()
    p.query_rewriter = None
    p.reranker = None
    p.telemetry = MagicMock()

    # Permanent KB retriever returns an unrelated IPC forgery chunk if called
    kb_chunk = RetrievalResult(
        chunk_id="chk/ipc/463",
        text="Section 463. Forgery. Whoever makes any false document...",
        heading="Section 463: Forgery",
        document_title="Indian Penal Code, 1860",
        act_name="Indian Penal Code, 1860",
        vector_score=0.9,
        combined_score=0.95,
    )
    p.retriever = MagicMock()
    p.retriever.retrieve.return_value = HybridResult(
        query="test", results=[kb_chunk], total_results=1
    )
    p.llm = MagicMock()
    return p


class TestDocumentSummaryIsolation:
    @pytest.mark.parametrize(
        "doc_name,chunk_text,expected_phrase",
        [
            (
                "judgment.pdf",
                "IN THE SUPREME COURT OF INDIA. Civil Appeal No. 1234 of 2024. Appellant: A. Kumar vs Respondent: State of Delhi. Held: Appeal allowed.",
                "court judgment",
            ),
            (
                "statute.pdf",
                "THE DIGITAL PERSONAL DATA PROTECTION ACT, 2023. An Act to provide for the processing of digital personal data. Section 4. Grounds for processing.",
                "statute",
            ),
            (
                "rental_agreement.pdf",
                "RESIDENTIAL RENTAL AGREEMENT between Landlord Priya Sharma and Tenant Rohan Verma for monthly rent of Rs. 25,000 for 11 months.",
                "rental agreement",
            ),
            (
                "legal_notice.pdf",
                "LEGAL NOTICE under Section 138 of the Negotiable Instruments Act. To: M/s ABC Traders. Demand for dishonoured cheque payment within 15 days.",
                "legal notice",
            ),
            (
                "user_manual.pdf",
                "ACME Espresso Machine User Guide. Chapter 1: Water reservoir setup, descaling instructions, and warranty registration.",
                "non-legal user manual",
            ),
        ],
    )
    def test_different_document_types_isolated_from_kb_and_history(
        self, doc_name, chunk_text, expected_phrase
    ):
        pipeline = _build_pipeline()
        captured_prompts: list[str] = []

        def _fake_llm(prompt: str):
            captured_prompts.append(prompt)
            return MagicMock(
                text=f"This document is a {expected_phrase} based on {doc_name}.",
                model="openai/gpt-oss-120b",
                usage={"total_tokens": 100},
                latency_ms=40.0,
            )

        pipeline.llm.generate.side_effect = _fake_llm

        session_chunks = [
            {
                "chunk_id": "chk/doc/1",
                "text": chunk_text,
                "heading": None,
                "chunk_type": "fallback",
                "hierarchy_level": 0,
                "metadata": {
                    "_upload_seq": 1,
                    "_doc_name": doc_name,
                    "source_doc_title": doc_name,
                    "page_number": 1,
                },
            }
        ]
        unrelated_history = [
            {"role": "user", "content": "What is forgery under IPC?"},
            {"role": "assistant", "content": "Section 463 IPC defines forgery and making a false document."},
        ]

        resp = pipeline.ask(
            "What is this document about?",
            session_vectors=np.ones((1, 384), dtype=np.float32),
            session_chunks=session_chunks,
            conversation_history=unrelated_history,
        )

        # Must NOT call permanent KB retriever for document-level summary
        pipeline.retriever.retrieve.assert_not_called()
        assert expected_phrase in resp.answer.lower()
        assert "forgery" not in captured_prompts[0].lower()
        assert "CONVERSATION HISTORY" not in captured_prompts[0]
        assert "[Page 1]" in captured_prompts[0]
        assert resp.retrieved_documents[0].document_title == doc_name

    def test_latest_uploaded_document_isolated_from_previous_upload(self):
        pipeline = _build_pipeline()
        captured_prompts: list[str] = []
        pipeline.llm.generate.side_effect = lambda prompt: (
            captured_prompts.append(prompt)
            or MagicMock(
                text="This document is a rental agreement for Flat 4B.",
                model="openai/gpt-oss-120b",
                usage={"total_tokens": 80},
                latency_ms=30.0,
            )
        )

        session_chunks = [
            {
                "chunk_id": "chk/old/1",
                "text": "Old uploaded NDA regarding software licensing.",
                "metadata": {"_upload_seq": 1, "_doc_name": "old_nda.pdf", "source_doc_title": "old_nda.pdf"},
            },
            {
                "chunk_id": "chk/new/1",
                "text": "Residential Rental Agreement for Flat 4B between Landlord and Tenant.",
                "metadata": {"_upload_seq": 2, "_doc_name": "rental.pdf", "source_doc_title": "rental.pdf"},
            },
        ]
        resp = pipeline.ask(
            "What is this document about?",
            session_vectors=np.ones((2, 384), dtype=np.float32),
            session_chunks=session_chunks,
        )
        assert "old_nda.pdf" not in captured_prompts[0]
        assert "rental.pdf" in captured_prompts[0]
        assert "rental agreement" in resp.answer.lower()

    def test_poorly_extracted_document_reports_limitation(self):
        pipeline = _build_pipeline()
        session_chunks = [
            {
                "chunk_id": "chk/empty/1",
                "text": "Page 1",
                "metadata": {"_upload_seq": 1, "_doc_name": "scan.pdf"},
            }
        ]
        resp = pipeline.ask(
            "What is this document about?",
            session_vectors=np.ones((1, 384), dtype=np.float32),
            session_chunks=session_chunks,
        )
        pipeline.llm.generate.assert_not_called()
        assert "insufficient or poorly extracted text" in resp.answer.lower()

    def test_normal_rag_without_upload_still_uses_retriever(self):
        pipeline = _build_pipeline()
        pipeline.llm.generate.return_value = MagicMock(
            text="Section 463 of the Indian Penal Code, 1860 defines forgery.",
            model="openai/gpt-oss-120b",
            usage={"total_tokens": 90},
            latency_ms=35.0,
        )
        resp = pipeline.ask("What is Section 463 IPC?")
        pipeline.retriever.retrieve.assert_called_once()
        assert "Section 463" in resp.answer

    def test_summary_saved_to_history_for_followup_question(self):
        from src.main import app

        pipeline = _build_pipeline()
        pipeline.llm.generate.side_effect = [
            MagicMock(
                text="This is a residential rental agreement between A and B.",
                model="openai/gpt-oss-120b",
                usage={"total_tokens": 80},
                latency_ms=30.0,
            ),
            MagicMock(
                text="Its termination clause requires 30 days written notice.",
                model="openai/gpt-oss-120b",
                usage={"total_tokens": 80},
                latency_ms=30.0,
            ),
        ]

        fake_chunk = DocumentChunk(
            chunk_id="chk/rent/1",
            document_id="doc/rent",
            text="Rental Agreement: Termination requires 30 days written notice.",
            hierarchy_level=1,
            metadata={"source_doc_title": "rental.pdf", "page_number": 1},
        )
        fake_vs = MagicMock()
        fake_vs.vector_ids = ["v1"]
        fake_vs.get_vector.return_value = [0.1] * 384
        fake_vs.get_chunk_id.return_value = "chk/rent/1"

        with (
            patch("src.main.PipelineOrchestrator.initialize", return_value=None),
            patch("src.api.routes.load_document", return_value=MagicMock()),
            patch("src.api.routes.CorpusBuilder") as mock_cb,
            patch("src.api.routes.HierarchicalChunker") as mock_hc,
            patch("src.api.routes.EmbeddingPipeline") as mock_ep,
        ):
            mock_cb.return_value.build_document.return_value = MagicMock()
            mock_hc.return_value.chunk.return_value = ChunkResult(chunks=[fake_chunk], document_id="doc/rent", total_chunks=1)
            mock_ep.return_value.embed_chunks.return_value = fake_vs

            with TestClient(app) as client:
                app.state.pipeline = pipeline
                client.post("/upload", files={"file": ("rental.pdf", b"%PDF-1.4", "application/pdf")})

                r1 = client.post("/ask", json={"query": "What is this document about?"})
                assert r1.status_code == 200
                assert "rental agreement" in r1.json()["answer"].lower()

                r2 = client.post("/ask", json={"query": "What about its termination?"})
                assert r2.status_code == 200
                followup_prompt = pipeline.llm.generate.call_args[0][0]
                assert "CONVERSATION HISTORY:" in followup_prompt
                assert "What is this document about?" in followup_prompt
