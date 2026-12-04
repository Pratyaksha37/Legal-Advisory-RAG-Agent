"""Regression tests for general legal QA, multi-provision comparison, confidence, and guardrails."""

from unittest.mock import MagicMock

from src.confidence import ConfidenceEngine
from src.generation import PromptBuilder
from src.guardrails import CitationEnforcer, InjectionDetector, ScopeChecker
from src.pipeline.orchestrator import PipelineOrchestrator
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.retrieval_result import HybridResult, RetrievalResult


def _build_mock_orchestrator(results: list[RetrievalResult], llm_text: str) -> PipelineOrchestrator:
    pipeline = PipelineOrchestrator.__new__(PipelineOrchestrator)
    pipeline.injection_detector = InjectionDetector()
    pipeline.scope_checker = ScopeChecker()
    pipeline.citation_enforcer = CitationEnforcer()
    pipeline.confidence_engine = ConfidenceEngine(threshold=0.35)
    pipeline.prompt_builder = PromptBuilder()
    pipeline.query_rewriter = None
    pipeline.reranker = None
    pipeline.telemetry = MagicMock()

    from src.guardrails import Disclaimer
    pipeline.disclaimer = Disclaimer()

    pipeline.retriever = MagicMock()
    pipeline.retriever.retrieve.return_value = HybridResult(
        query="test",
        results=results,
        total_results=len(results),
    )
    pipeline.llm = MagicMock()
    pipeline.llm.generate.return_value = MagicMock(
        text=llm_text,
        model="openai/gpt-oss-120b",
        usage={"total_tokens": 200},
        latency_ms=100.0,
    )
    return pipeline


class TestMultiProvisionRetrieval:
    def test_boost_exact_match_retrieves_both_provisions_in_comparison(self):
        chunks_by_id = {
            "chk/21": {
                "chunk_id": "chk/21",
                "text": "Article 21. Protection of life and personal liberty.",
                "heading": "Article 21: Protection of life and personal liberty",
                "chunk_type": "article",
                "hierarchy_level": 2,
                "metadata": {"source_doc_title": "Constitution of India", "act_name": "Constitution of India", "section_number": "21"},
            },
            "chk/14": {
                "chunk_id": "chk/14",
                "text": "Article 14. Equality before law.",
                "heading": "Article 14: Equality before law",
                "chunk_type": "article",
                "hierarchy_level": 2,
                "metadata": {"source_doc_title": "Constitution of India", "act_name": "Constitution of India", "section_number": "14"},
            },
        }
        results: dict[str, RetrievalResult] = {}
        HybridRetriever._boost_exact_match("Compare Article 21 and Article 14", results, chunks_by_id)
        assert "chk/21" in results
        assert "chk/14" in results

    def test_boost_exact_match_handles_multiple_sections(self):
        chunks_by_id = {
            "chk/302": {
                "chunk_id": "chk/302",
                "text": "Section 302. Punishment for murder.",
                "heading": "Section 302",
                "metadata": {"source_doc_title": "IPC", "act_name": "Indian Penal Code, 1860", "section_number": "302"},
            },
            "chk/304": {
                "chunk_id": "chk/304",
                "text": "Section 304. Punishment for culpable homicide not amounting to murder.",
                "heading": "Section 304",
                "metadata": {"source_doc_title": "IPC", "act_name": "Indian Penal Code, 1860", "section_number": "304"},
            },
        }
        results: dict[str, RetrievalResult] = {}
        HybridRetriever._boost_exact_match("Compare Section 302 and Section 304 IPC", results, chunks_by_id)
        assert "chk/302" in results
        assert "chk/304" in results


class TestGeneralLegalAnswering:
    def test_general_constitutional_question_not_refused(self):
        low_sim_chunk = RetrievalResult(
            chunk_id="chk/1",
            text="Article 368. Power of Parliament to amend the Constitution.",
            heading="Article 368",
            document_title="Constitution of India",
            act_name="Constitution of India",
            vector_score=0.25,
            bm25_score=0.0,
            combined_score=0.25,
        )
        answer = (
            "The Constitution of India is the supreme law establishing India's governance framework. "
            "General explanatory points have not been independently verified against the indexed legal sources."
        )
        pipeline = _build_mock_orchestrator([low_sim_chunk], answer)
        resp = pipeline.ask("Explain the Indian Constitution.")
        assert "I cannot answer this question" not in resp.answer
        assert resp.confidence >= 0.35
        assert resp.guardrail_results["confidence"] is True

    def test_provision_explanation_with_retrieved_source(self):
        chunk = RetrievalResult(
            chunk_id="chk/21",
            text="Article 21. No person shall be deprived of his life or personal liberty except according to procedure established by law.",
            heading="Article 21",
            document_title="Constitution of India",
            act_name="Constitution of India",
            vector_score=0.82,
            bm25_score=12.0,
            combined_score=0.9,
        )
        answer = "Under Article 21 of the Constitution of India, no person shall be deprived of life or personal liberty except according to procedure established by law."
        pipeline = _build_mock_orchestrator([chunk], answer)
        resp = pipeline.ask("What is Article 21?")
        assert "Article 21" in resp.answer
        assert resp.confidence >= 0.35
        assert resp.guardrail_results["citation"] is True

    def test_multi_chunk_comparison_synthesis(self):
        c1 = RetrievalResult(
            chunk_id="chk/21",
            text="Article 21. Protection of life and personal liberty.",
            heading="Article 21",
            document_title="Constitution of India",
            act_name="Constitution of India",
            vector_score=0.7,
            combined_score=0.8,
        )
        c2 = RetrievalResult(
            chunk_id="chk/14",
            text="Article 14. Equality before law.",
            heading="Article 14",
            document_title="Constitution of India",
            act_name="Constitution of India",
            vector_score=0.68,
            combined_score=0.78,
        )
        answer = "Article 14 of the Constitution of India guarantees equality before law, whereas Article 21 protects life and personal liberty."
        pipeline = _build_mock_orchestrator([c1, c2], answer)
        resp = pipeline.ask("Compare Article 21 and Article 14.")
        assert "Article 14" in resp.answer and "Article 21" in resp.answer
        assert resp.guardrail_results["confidence"] is True

    def test_no_retrieved_sources_still_allows_general_legal_explanation(self):
        answer = (
            "In general legal principles, habeas corpus is a writ used to challenge unlawful detention. "
            "This general explanation has not been independently verified against the indexed legal sources."
        )
        pipeline = _build_mock_orchestrator([], answer)
        resp = pipeline.ask("What does habeas corpus mean?")
        assert "habeas corpus" in resp.answer.lower()
        assert "I cannot answer this question" not in resp.answer
        assert resp.confidence >= 0.35

    def test_current_authority_verification_limitation_communicated(self):
        answer = (
            "Whether a recent amendment applies depends on current notifications not present in the indexed sources; "
            "authoritative verification against the latest official gazette is required."
        )
        pipeline = _build_mock_orchestrator([], answer)
        resp = pipeline.ask("What was the latest 2026 amendment to criminal procedure rules?")
        assert "verification" in resp.answer.lower()
        assert resp.confidence >= 0.35

    def test_genuinely_unanswerable_question_refused(self):
        answer = "I cannot answer this based on the available legal documents."
        pipeline = _build_mock_orchestrator([], answer)
        resp = pipeline.ask("What was the unpublished internal memo number in file XYZ-999?")
        assert "cannot answer" in resp.answer.lower()
        assert resp.guardrail_results["confidence"] is False
        assert resp.confidence < 0.35

    def test_non_legal_question_rejected_by_scope_checker(self):
        pipeline = _build_mock_orchestrator([], "Unused")
        resp = pipeline.ask("Give me a recipe for cooking pasta.")
        assert "cannot answer" in resp.answer.lower()
        assert resp.guardrail_results["scope"] is False
        pipeline.llm.generate.assert_not_called()
