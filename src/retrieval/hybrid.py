import gc
import json
import re
import time
from pathlib import Path
from typing import Optional

import numpy as np

from src.telemetry.tracing import traceable

try:
    import faiss
except ImportError:
    faiss = None

from src.config.constants import BM25_CORPUS_FILE, BM25_INDEX_FILE, CHUNKS_FILE, FAISS_INDEX_FILE
from src.config.settings import settings
from src.core.exceptions import RetrievalError
from src.core.logging import logger
from src.embeddings import EmbeddingModel
from src.retrieval.bm25_engine import BM25Engine
from src.retrieval.faiss_index import FAISSIndexManager
from src.retrieval.reranker import Reranker
from src.retrieval.retrieval_config import RetrievalConfig
from src.retrieval.retrieval_result import HybridResult, RetrievalResult
from src.vectorstore.qdrant_store import QdrantVectorStore


class HybridRetriever:
    def __init__(
        self,
        faiss_manager: FAISSIndexManager | None = None,
        bm25_engine: BM25Engine | None = None,
        embedding_model: EmbeddingModel | None = None,
        config: RetrievalConfig | None = None,
        reranker: Optional["Reranker"] = None,
        qdrant_store: QdrantVectorStore | None = None,
    ):
        self.faiss = faiss_manager or FAISSIndexManager()
        self.bm25 = bm25_engine or BM25Engine()
        self.embeddings = embedding_model or EmbeddingModel.get_instance()
        self.config = config or RetrievalConfig(
            vector_weight=settings.vector_weight,
            bm25_weight=settings.bm25_weight,
            top_k=settings.retrieval_top_k,
            fusion_method=settings.fusion_method,
        )
        self.chunks_by_id: dict[str, dict] = {}
        self.reranker = reranker
        self.qdrant = qdrant_store or QdrantVectorStore()

    def load(self) -> None:
        if self._local_artifacts_exist():
            self.faiss.load()
            self.bm25.load()
            self._load_chunks()
            return

        if self.qdrant.is_configured:
            logger.info("Local indexes not found; reconstructing from Qdrant")
            self._reconstruct_from_qdrant()
            return

        self.faiss.load()
        self.bm25.load()
        self._load_chunks()

    def _local_artifacts_exist(self) -> bool:
        faiss_file = self.faiss.index_path / FAISS_INDEX_FILE
        bm25_file = self.bm25.index_path / BM25_INDEX_FILE
        bm25_corpus_file = self.bm25.index_path / BM25_CORPUS_FILE
        chunks_file = Path(settings.corpus_path) / CHUNKS_FILE
        return (
            faiss_file.exists()
            and bm25_file.exists()
            and bm25_corpus_file.exists()
            and chunks_file.exists()
        )

    def _reconstruct_from_qdrant(self) -> None:
        chunks, vectors = self.qdrant.fetch_all_points(with_vectors=True)
        if not chunks or not vectors:
            raise RetrievalError(
                "Qdrant collection is empty or unavailable; run ingestion before starting the API"
            )

        corpus_dir = Path(settings.corpus_path)
        corpus_dir.mkdir(parents=True, exist_ok=True)
        with open(corpus_dir / CHUNKS_FILE, "w", encoding="utf-8") as f:
            json.dump(chunks, f)
        self.chunks_by_id = {c["chunk_id"]: c for c in chunks}

        vectors_dict: dict[str, list[float]] = {}
        chunk_map: dict[str, str] = {}
        for i, (chunk, vec) in enumerate(zip(chunks, vectors)):
            vid = f"vec/{i:08x}"
            vectors_dict[vid] = vec
            chunk_map[vid] = chunk["chunk_id"]

        self.faiss.build(vectors_dict, chunk_map)
        self.faiss.save()
        del vectors, vectors_dict, chunk_map

        self.bm25.build(chunks)
        self.bm25.save()
        gc.collect()

        logger.info(
            "Reconstructed FAISS and BM25 indexes from Qdrant",
            chunks=len(chunks),
            collection=self.qdrant.collection_name,
        )

    def _load_chunks(self) -> None:
        chunks_path = Path(settings.corpus_path) / CHUNKS_FILE
        if chunks_path.exists():
            with open(chunks_path, "r", encoding="utf-8") as f:
                chunks = json.load(f)
            self.chunks_by_id = {c["chunk_id"]: c for c in chunks}

    @traceable(run_type="retriever")
    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        session_vectors: np.ndarray | None = None,
        session_chunks: list[dict] | None = None,
    ) -> HybridResult:
        if not self.faiss.is_loaded:
            raise RetrievalError("FAISS index not loaded. Call load() first.")

        k = top_k or self.config.top_k
        results: dict[str, RetrievalResult] = {}

        vector_start = time.monotonic()
        query_vec = self.embeddings.encode_single(query)
        vector_results = self.faiss.search(query_vec, top_k=k)
        vector_elapsed = (time.monotonic() - vector_start) * 1000

        for rank, (chunk_id, score) in enumerate(vector_results, start=1):
            if score < self.config.min_vector_score:
                continue
            chunk = self.chunks_by_id.get(chunk_id, {})
            results[chunk_id] = RetrievalResult(
                chunk_id=chunk_id,
                text=chunk.get("text", ""),
                heading=chunk.get("heading"),
                chunk_type=chunk.get("chunk_type", ""),
                hierarchy_level=chunk.get("hierarchy_level", 0),
                vector_score=score,
                vector_rank=rank,
                document_title=chunk.get("metadata", {}).get("source_doc_title", ""),
                act_name=chunk.get("metadata", {}).get("act_name"),
                metadata=chunk.get("metadata", {}),
            )

        bm25_start = time.monotonic()
        bm25_results = self.bm25.search(query, top_k=k)
        bm25_elapsed = (time.monotonic() - bm25_start) * 1000

        for rank, (chunk_id, score) in enumerate(bm25_results, start=1):
            if score < self.config.min_bm25_score:
                continue
            if chunk_id in results:
                results[chunk_id].bm25_score = score
                results[chunk_id].bm25_rank = rank
            else:
                chunk = self.chunks_by_id.get(chunk_id, {})
                results[chunk_id] = RetrievalResult(
                    chunk_id=chunk_id,
                    text=chunk.get("text", ""),
                    heading=chunk.get("heading"),
                    chunk_type=chunk.get("chunk_type", ""),
                    hierarchy_level=chunk.get("hierarchy_level", 0),
                    bm25_score=score,
                    bm25_rank=rank,
                    document_title=chunk.get("metadata", {}).get("source_doc_title", ""),
                    act_name=chunk.get("metadata", {}).get("act_name"),
                    metadata=chunk.get("metadata", {}),
                )

        if faiss is not None and session_vectors is not None and session_chunks is not None and len(session_vectors) > 0:
            qv = np.array([query_vec], dtype=np.float32)
            faiss.normalize_L2(qv)
            sv = session_vectors.copy()
            faiss.normalize_L2(sv)
            sims = qv @ sv.T
            top_session = np.argsort(-sims[0])[:max(3, k // 2)]
            for rank, idx in enumerate(top_session, start=1):
                score = float(sims[0][idx])
                if score < 0.1 and rank > 1:
                    continue
                chunk = session_chunks[idx] if idx < len(session_chunks) else {}
                chunk_id = chunk.get("chunk_id", f"session/{idx}")
                if chunk_id in results:
                    if results[chunk_id].vector_score is None or score > results[chunk_id].vector_score:
                        results[chunk_id].vector_score = score
                        results[chunk_id].vector_rank = rank
                    continue
                results[chunk_id] = RetrievalResult(
                    chunk_id=chunk_id,
                    text=chunk.get("text", ""),
                    heading=chunk.get("heading"),
                    chunk_type=chunk.get("chunk_type", "session"),
                    hierarchy_level=chunk.get("hierarchy_level", 0),
                    vector_score=max(score, 0.0),
                    vector_rank=rank,
                    document_title=chunk.get("metadata", {}).get("source_doc_title", chunk.get("document_id", "Uploaded Document")),
                    act_name=chunk.get("metadata", {}).get("act_name", chunk.get("document_id", "Uploaded")),
                    metadata={**chunk.get("metadata", {}), "_is_session": True},
                )

        self._compute_combined_scores(results)

        for r in results.values():
            if r.bm25_score is None and r.vector_score is not None:
                r.combined_score = max(r.combined_score, r.vector_score * 0.8)
            if r.metadata.get("_is_session"):
                r.combined_score += 0.25

        self._boost_exact_match(query, results, self.chunks_by_id)
        self._normalize_combined_scores(results)
        sorted_results = sorted(
            results.values(), key=lambda r: r.combined_score, reverse=True
        )[:k]

        reranker_elapsed = 0.0
        if self.reranker is not None and sorted_results:
            reranker_start = time.monotonic()
            sorted_results = self.reranker.rerank(query, sorted_results, top_k=k)
            reranker_elapsed = (time.monotonic() - reranker_start) * 1000

        return HybridResult(
            results=sorted_results,
            query=query,
            total_results=len(sorted_results),
            vector_latency_ms=round(vector_elapsed, 2),
            bm25_latency_ms=round(bm25_elapsed, 2),
            reranker_latency_ms=round(reranker_elapsed, 2),
        )

    @staticmethod
    def _boost_exact_match(
        query: str,
        results: dict[str, RetrievalResult],
        chunks_by_id: dict[str, dict],
    ) -> None:
        matches = list(re.finditer(r'\b(article|section)\s+(\d+[A-Z]?)\b', query, re.IGNORECASE))
        if not matches:
            return

        seen_targets: set[tuple[str, str]] = set()
        for m in matches:
            kind = m.group(1).lower()
            target_num = m.group(2)
            is_article = kind == "article"
            key = (kind, target_num.upper())
            if key in seen_targets:
                continue
            seen_targets.add(key)

            boosted = False
            for r in results.values():
                if (r.metadata.get("section_number") or "").upper() != target_num.upper():
                    continue
                if is_article and r.act_name != "Constitution of India":
                    continue
                r.combined_score += 0.5
                boosted = True
                break

            if boosted:
                continue

            for cid, chunk in chunks_by_id.items():
                meta = chunk.get("metadata", {})
                if (meta.get("section_number") or "").upper() != target_num.upper():
                    continue
                if is_article and meta.get("act_name") != "Constitution of India":
                    continue
                nr = RetrievalResult(
                    chunk_id=cid,
                    text=chunk.get("text", ""),
                    heading=chunk.get("heading"),
                    chunk_type=chunk.get("chunk_type", ""),
                    hierarchy_level=chunk.get("hierarchy_level", 0),
                    vector_score=0.0,
                    bm25_score=0.0,
                    combined_score=1.0,
                    document_title=meta.get("source_doc_title", ""),
                    act_name=meta.get("act_name"),
                    metadata=meta,
                )
                results[cid] = nr
                break

    @staticmethod
    def _normalize_combined_scores(results: dict[str, RetrievalResult]) -> None:
        scores = [r.combined_score for r in results.values()]
        if not scores:
            return
        mx = max(scores)
        if mx > 1.0:
            for r in results.values():
                r.combined_score = r.combined_score / mx

    def _compute_combined_scores(
        self, results: dict[str, RetrievalResult]
    ) -> None:
        max_vec = max(
            (r.vector_score for r in results.values() if r.vector_score is not None),
            default=1.0,
        )
        max_bm25 = max(
            (r.bm25_score for r in results.values() if r.bm25_score is not None),
            default=1.0,
        )

        for result in results.values():
            vec_norm = (result.vector_score or 0.0) / max_vec if max_vec > 0 else 0.0
            bm25_norm = (result.bm25_score or 0.0) / max_bm25 if max_bm25 > 0 else 0.0

            if self.config.fusion_method == "rrf":
                vec_rank = getattr(result, "vector_rank", 0) or len(results)
                bm25_rank = getattr(result, "bm25_rank", 0) or len(results)
                vec_score_rrf = 1.0 / (self.config.rrf_k + vec_rank) if result.vector_score is not None else 0.0
                bm25_score_rrf = 1.0 / (self.config.rrf_k + bm25_rank) if result.bm25_score is not None else 0.0
                result.combined_score = (
                    self.config.vector_weight * vec_score_rrf
                    + self.config.bm25_weight * bm25_score_rrf
                )
            else:
                result.combined_score = (
                    self.config.vector_weight * vec_norm
                    + self.config.bm25_weight * bm25_norm
                )
