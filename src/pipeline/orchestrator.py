import re
import time
from typing import Optional

from src.api.request_models import AskResponse, RetrievedDocInfo
from src.confidence import ConfidenceEngine
from src.core.logging import logger
from src.generation import LLMClient, PromptBuilder
from src.generation.query_rewriter import QueryRewriter
from src.guardrails import (
    CitationEnforcer,
    Disclaimer,
    InjectionDetector,
    ScopeChecker,
)
from src.retrieval import (
    BM25Engine,
    FAISSIndexManager,
    HybridRetriever,
    Reranker,
)
from src.retrieval.retrieval_config import RetrievalConfig
from src.telemetry import TelemetryLogger


class PipelineOrchestrator:
    def __init__(self, query_rewriter: QueryRewriter | None = None, reranker: Reranker | None = None):
        self.injection_detector = InjectionDetector()
        self.scope_checker = ScopeChecker()
        self.citation_enforcer = CitationEnforcer()
        self.disclaimer = Disclaimer()
        self.confidence_engine = ConfidenceEngine()
        self.prompt_builder = PromptBuilder()
        self.llm = None
        self.retriever = None
        self.telemetry = TelemetryLogger()
        self.query_rewriter = query_rewriter
        self.reranker = reranker

    def initialize(self) -> None:
        retriever = HybridRetriever(reranker=self.reranker)
        retriever.load()
        self.retriever = retriever
        try:
            self.llm = LLMClient()
        except Exception as e:
            logger.warning("LLM not available", error=str(e))
        self._warmup()
        logger.info("Pipeline initialized")

    def _warmup(self) -> None:
        try:
            self.retriever.embeddings.encode_single("warmup")
            logger.info("Embedding model warmed up")
        except Exception as e:
            logger.warning("Embedding warmup failed", error=str(e))

    def ask(
        self,
        query: str,
        top_k: Optional[int] = None,
        session_vectors=None,
        session_chunks=None,
        conversation_history: Optional[list[dict[str, str]]] = None,
    ) -> AskResponse:
        span_id = self.telemetry.start_query(query)
        start_time = time.monotonic()
        guardrail_results: dict[str, bool] = {}
        error: Optional[str] = None
        response_text = ""
        confidence_score = 0.0
        confidence_details: dict[str, float] = {}
        hybrid_result = None

        try:
            passed, reason = self.injection_detector.check(query)
            guardrail_results["injection"] = passed
            if not passed:
                response_text = self.prompt_builder.build_refusal_prompt(reason)
                return self._build_response(query, response_text, guardrail_results, confidence_score, confidence_details, start_time, span_id, hybrid_result=None)

            passed, reason = self.scope_checker.check(query)
            guardrail_results["scope"] = passed
            if not passed:
                response_text = self.prompt_builder.build_refusal_prompt(reason)
                return self._build_response(query, response_text, guardrail_results, confidence_score, confidence_details, start_time, span_id, hybrid_result=None)

            if session_chunks and self._is_document_summary_query(query):
                return self._answer_document_summary(
                    query=query,
                    session_chunks=session_chunks,
                    guardrail_results=guardrail_results,
                    start_time=start_time,
                    span_id=span_id,
                )

            retrieval_query = query
            if self.query_rewriter:
                retrieval_query = self.query_rewriter.rewrite(retrieval_query)

            if conversation_history and re.search(
                r"\b(it|its|that|this|they|them|those|these|above|previous|same)\b",
                query,
                re.IGNORECASE,
            ):
                last_user = next(
                    (t["content"] for t in reversed(conversation_history) if t.get("role") == "user" and t.get("content")),
                    "",
                )
                if last_user:
                    retrieval_query = f"{last_user} {retrieval_query}"

            hybrid_result = self.retriever.retrieve(
                retrieval_query,
                top_k=top_k,
                session_vectors=session_vectors,
                session_chunks=session_chunks,
            )
            self.telemetry.log_retrieval(
                span_id,
                [r.chunk_id for r in hybrid_result.results],
                {r.chunk_id: r.vector_score for r in hybrid_result.results if r.vector_score is not None},
                {r.chunk_id: r.bm25_score for r in hybrid_result.results if r.bm25_score is not None},
                hybrid_result.vector_latency_ms + hybrid_result.bm25_latency_ms + hybrid_result.reranker_latency_ms,
            )

            guardrail_results["retrieval"] = len(hybrid_result.results) > 0
            if not hybrid_result.results and not self.llm:
                response_text = self.prompt_builder.build_refusal_prompt("No relevant legal documents found.")
                return self._build_response(query, response_text, guardrail_results, confidence_score, confidence_details, start_time, span_id, hybrid_result=None)

            if self.llm:
                gen_result = self.llm.generate(
                    self.prompt_builder.build_grounded_prompt(
                        query,
                        hybrid_result.results,
                        conversation_history=conversation_history,
                    )
                )
                response_text = gen_result.text
                self.telemetry.log_generation(span_id, gen_result.model, gen_result.usage, gen_result.latency_ms)
            else:
                first = hybrid_result.results[0]
                response_text = f"Based on {first.document_title} ({first.heading or ''}):\n\n{first.text[:500]}"
                self.telemetry.log_generation(span_id, "fallback", {"total_tokens": 0}, 0.0)

            retrieved_texts = [r.text for r in hybrid_result.results]
            citation_passed, _ = self.citation_enforcer.check(response_text, retrieved_texts)
            guardrail_results["citation"] = citation_passed

            cr = self.confidence_engine.calculate(
                hybrid_result, citation_passed, guardrail_results, response_text
            )
            confidence_score = cr.overall_score
            confidence_details = {
                "retrieval": cr.retrieval_score,
                "citation": cr.citation_score,
                "guardrail": cr.guardrail_score,
            }

            guardrail_results["confidence"] = cr.threshold_met
            if not cr.threshold_met:
                response_text = self.prompt_builder.build_refusal_prompt(
                    f"Insufficient confidence ({cr.overall_score:.2f}) to provide a reliable answer."
                )
                confidence_score = cr.overall_score

            response_text = self.disclaimer.append(response_text)

        except Exception as e:
            error = str(e)
            logger.error("Pipeline error", error=error)
            response_text = self.prompt_builder.build_refusal_prompt(f"An error occurred: {error}")
        finally:
            self.telemetry.log_guardrails(span_id, guardrail_results)
            self.telemetry.log_confidence(span_id, confidence_score, confidence_details)
            self.telemetry.complete(span_id, response=response_text, error=error)

        return self._build_response(query, response_text, guardrail_results, confidence_score, confidence_details, start_time, span_id, hybrid_result=hybrid_result)

    @staticmethod
    def _is_document_summary_query(query: str) -> bool:
        return bool(
            re.search(
                r"\b(what\s+is\s+(?:this|the\s+uploaded)\s+(?:document|doc|pdf|file)\s+about|"
                r"(?:summarize|summarise|overview|explain|describe)\s+(?:this|the\s+uploaded)\s+(?:document|doc|pdf|file)|"
                r"what\s+(?:does|is\s+in)\s+(?:this|the\s+uploaded)\s+(?:document|doc|pdf|file))\b",
                query,
                re.IGNORECASE,
            )
        )

    @staticmethod
    def _select_summary_chunks(session_chunks: list[dict], max_chunks: int = 8, max_chars: int = 9000) -> list[dict]:
        if not session_chunks:
            return []

        # Scope to the most recently uploaded document in the session when _upload_seq is present
        seqs = [c.get("metadata", {}).get("_upload_seq") for c in session_chunks if c.get("metadata", {}).get("_upload_seq") is not None]
        if seqs:
            latest_seq = max(seqs)
            doc_chunks = [c for c in session_chunks if c.get("metadata", {}).get("_upload_seq") == latest_seq]
        else:
            doc_chunks = list(session_chunks)

        n = len(doc_chunks)
        if n <= max_chunks:
            indices = list(range(n))
        else:
            # Always include opening chunks (0, 1) + evenly spaced chunks through the end
            indices = [0, 1]
            remaining = max_chunks - 2
            step = (n - 2) / remaining
            for i in range(remaining):
                idx = min(n - 1, int(2 + i * step))
                if idx not in indices:
                    indices.append(idx)
            if (n - 1) not in indices and len(indices) < max_chunks:
                indices.append(n - 1)
            indices.sort()

        selected: list[dict] = []
        total_chars = 0
        for idx in indices:
            c = doc_chunks[idx]
            text = (c.get("text") or "").strip()
            if not text:
                continue
            if total_chars + len(text) > max_chars and selected:
                break
            selected.append(c)
            total_chars += len(text)
        return selected

    def _answer_document_summary(
        self,
        query: str,
        session_chunks: list[dict],
        guardrail_results: dict[str, bool],
        start_time: float,
        span_id: str,
    ) -> AskResponse:
        from src.retrieval.retrieval_result import HybridResult, RetrievalResult

        selected = self._select_summary_chunks(session_chunks)
        total_text_len = sum(len((c.get("text") or "").strip()) for c in selected)
        summary_results = [
            RetrievalResult(
                chunk_id=c.get("chunk_id", f"session/{i}"),
                text=c.get("text", ""),
                heading=c.get("heading"),
                chunk_type=c.get("chunk_type", "session"),
                hierarchy_level=c.get("hierarchy_level", 0),
                vector_score=1.0,
                combined_score=1.0,
                document_title=c.get("metadata", {}).get("_doc_name")
                or c.get("metadata", {}).get("source_doc_title", "Uploaded Document"),
                act_name=c.get("metadata", {}).get("act_name"),
                metadata=c.get("metadata", {}),
            )
            for i, c in enumerate(selected)
        ]
        hybrid_result = HybridResult(
            results=summary_results,
            query=query,
            total_results=len(summary_results),
        )
        guardrail_results["retrieval"] = total_text_len >= 40

        if total_text_len < 40:
            response_text = self.disclaimer.append(
                "The uploaded document appears to have insufficient or poorly extracted text to identify and summarize its contents reliably."
            )
            confidence_score = 0.2
            confidence_details = {"retrieval": 0.0, "citation": 1.0, "guardrail": 0.67}
            guardrail_results["confidence"] = False
        else:
            if self.llm:
                gen_result = self.llm.generate(
                    self.prompt_builder.build_document_summary_prompt(query, summary_results)
                )
                response_text = gen_result.text
                self.telemetry.log_generation(span_id, gen_result.model, gen_result.usage, gen_result.latency_ms)
            else:
                first = summary_results[0]
                response_text = f"Uploaded document ({first.document_title}):\n\n{first.text[:500]}"
                self.telemetry.log_generation(span_id, "fallback", {"total_tokens": 0}, 0.0)

            guardrail_results["citation"] = True
            confidence_score = 0.85
            confidence_details = {"retrieval": 0.9, "citation": 1.0, "guardrail": 1.0}
            guardrail_results["confidence"] = True
            response_text = self.disclaimer.append(response_text)

        self.telemetry.log_guardrails(span_id, guardrail_results)
        self.telemetry.log_confidence(span_id, confidence_score, confidence_details)
        self.telemetry.complete(span_id, response=response_text, error=None)
        return self._build_response(
            query, response_text, guardrail_results, confidence_score, confidence_details, start_time, span_id, hybrid_result=hybrid_result
        )

    def _build_response(
        self, query: str, response_text: str, guardrail_results: dict[str, bool],
        confidence_score: float, confidence_details: dict[str, float],
        start_time: float, span_id: str, top_k: int | None = None,
        hybrid_result=None,
    ) -> AskResponse:
        latency = (time.monotonic() - start_time) * 1000
        retrieved_docs: list[RetrievedDocInfo] = []
        results_list = []
        if hybrid_result is not None:
            results_list = hybrid_result.results
        elif self.retriever and guardrail_results.get("retrieval", False):
            hybrid_result = self.retriever.retrieve(query, top_k=top_k)
            results_list = hybrid_result.results
        for r in results_list:
            retrieved_docs.append(
                RetrievedDocInfo(
                    chunk_id=r.chunk_id,
                    heading=r.heading,
                    document_title=r.document_title,
                    act_name=r.act_name,
                    vector_score=r.vector_score,
                    bm25_score=r.bm25_score,
                    combined_score=r.combined_score,
                    reranker_score=r.reranker_score,
                )
            )

        return AskResponse(
            answer=response_text,
            confidence=round(confidence_score, 3),
            confidence_details=confidence_details,
            retrieved_documents=retrieved_docs,
            guardrail_results=guardrail_results,
            disclaimer=self.disclaimer.text,
            latency_ms=round(latency, 2),
        )
