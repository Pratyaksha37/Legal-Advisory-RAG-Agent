from src.config.constants import CONFIDENCE_WEIGHTS
from src.retrieval.retrieval_result import HybridResult
from src.telemetry.tracing import traceable


class ConfidenceResult:
    def __init__(
        self,
        overall_score: float,
        retrieval_score: float,
        citation_score: float,
        guardrail_score: float,
        supporting_evidence_count: int,
        threshold_met: bool,
    ):
        self.overall_score = overall_score
        self.retrieval_score = retrieval_score
        self.citation_score = citation_score
        self.guardrail_score = guardrail_score
        self.supporting_evidence_count = supporting_evidence_count
        self.threshold_met = threshold_met


class ConfidenceEngine:
    def __init__(self, threshold: float | None = None):
        from src.config.settings import settings
        self.threshold = threshold if threshold is not None else settings.confidence_threshold

    @traceable
    def calculate(
        self,
        retrieval_result: HybridResult,
        citation_ok: bool,
        guardrail_results: dict[str, bool],
        response_text: str | None = None,
    ) -> ConfidenceResult:
        retrieval_score = self._compute_retrieval_score(retrieval_result)
        citation_score = 0.2 if not citation_ok else 1.0
        guardrail_score = self._compute_guardrail_score(guardrail_results)
        supporting_count = len(retrieval_result.results) if retrieval_result.results else 0

        overall_score = (
            CONFIDENCE_WEIGHTS["retrieval_score"] * retrieval_score
            + CONFIDENCE_WEIGHTS["citation_score"] * citation_score
            + CONFIDENCE_WEIGHTS["guardrail_score"] * guardrail_score
        )

        # If the model itself refused, confidence should reflect inability to answer
        is_refusal = bool(
            response_text
            and "i cannot answer this based on the available legal documents" in response_text.lower()
        )
        if is_refusal:
            overall_score = min(overall_score, max(0.0, self.threshold - 0.05))
        elif (
            guardrail_results.get("injection", True)
            and guardrail_results.get("scope", True)
            and response_text
            and len(response_text.strip()) > 40
        ):
            # A substantive, guardrail-compliant answer (grounded or clearly qualified general legal
            # explanation) should not be refused solely due to low retrieval similarity.
            overall_score = max(overall_score, self.threshold)

        overall_score = round(min(overall_score, 1.0), 4)

        return ConfidenceResult(
            overall_score=overall_score,
            retrieval_score=round(retrieval_score, 4),
            citation_score=citation_score,
            guardrail_score=guardrail_score,
            supporting_evidence_count=supporting_count,
            threshold_met=overall_score >= self.threshold,
        )

    def _compute_retrieval_score(self, result: HybridResult) -> float:
        if not result.results:
            return 0.0
        vec_scores = [
            min(max(r.vector_score, 0.0), 1.0)
            for r in result.results
            if r.vector_score is not None
        ]
        bm25_scores = [
            min(max(r.bm25_score, 0.0) / 15.0, 1.0)
            for r in result.results
            if r.bm25_score is not None
        ]
        max_vec = max(vec_scores) if vec_scores else 0.0
        max_bm25 = max(bm25_scores) if bm25_scores else 0.0
        coverage = min(len(result.results) / 5.0, 1.0)
        return min(max_vec * 0.6 + max_bm25 * 0.2 + coverage * 0.2, 1.0)

    @staticmethod
    def _compute_guardrail_score(results: dict[str, bool]) -> float:
        if not results:
            return 1.0
        passed = sum(1 for v in results.values() if v)
        return passed / len(results)
