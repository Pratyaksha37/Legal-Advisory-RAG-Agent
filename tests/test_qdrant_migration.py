"""Tests for Qdrant persistence, idempotent ingestion, index reconstruction, health, and API compatibility."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from scripts.ingest_documents import ingest_directory
from src.config.settings import settings
from src.embeddings import EmbeddingModel
from src.retrieval.bm25_engine import BM25Engine
from src.retrieval.faiss_index import FAISSIndexManager
from src.retrieval.hybrid import HybridRetriever
from src.vectorstore import QdrantVectorStore


@pytest.fixture
def memory_qdrant():
    client = QdrantClient(":memory:")
    return QdrantVectorStore(
        url="http://localhost:6333",
        collection_name="legal_documents_test",
        vector_size=384,
        client=client,
    )


class TestQdrantVectorStore:
    def test_unconfigured_health_check_does_not_crash(self, monkeypatch):
        monkeypatch.setattr(settings, "qdrant_url", "")
        monkeypatch.setattr(settings, "qdrant_api_key", "")
        store = QdrantVectorStore(url="", api_key="", collection_name="test")
        assert store.is_configured is False
        health = store.health_check()
        assert health["configured"] is False
        assert health["connected"] is False

    def test_ensure_collection_idempotent(self, memory_qdrant):
        created_first = memory_qdrant.ensure_collection()
        created_second = memory_qdrant.ensure_collection()
        assert created_first is True
        assert created_second is False

    def test_upsert_search_filter_and_metadata_preservation(self, memory_qdrant):
        model = EmbeddingModel.get_instance()
        chunks = [
            {
                "chunk_id": "chk/ipc/000001",
                "document_id": "doc/ipc",
                "text": "Section 302. Punishment for murder. Whoever commits murder shall be punished with death.",
                "heading": "Section 302: Punishment for murder",
                "chunk_type": "section",
                "hierarchy_level": 2,
                "chunk_index": 0,
                "source_filename": "IPC.pdf",
                "document_name": "Indian Penal Code, 1860",
                "page_number": 12,
                "jurisdiction": "India",
                "content_hash": "hash_ipc_1",
                "metadata": {
                    "source_doc_title": "Indian Penal Code, 1860",
                    "act_name": "Indian Penal Code, 1860",
                    "section_number": "302",
                },
            },
            {
                "chunk_id": "chk/const/000001",
                "document_id": "doc/constitution",
                "text": "Article 21. Protection of life and personal liberty.",
                "heading": "Article 21: Protection of life and personal liberty",
                "chunk_type": "article",
                "hierarchy_level": 2,
                "chunk_index": 1,
                "source_filename": "Constitution.pdf",
                "document_name": "Constitution of India",
                "page_number": 5,
                "jurisdiction": "India",
                "content_hash": "hash_const_1",
                "metadata": {
                    "source_doc_title": "Constitution of India",
                    "act_name": "Constitution of India",
                    "section_number": "21",
                },
            },
        ]
        vectors = model.encode([c["text"] for c in chunks])
        count = memory_qdrant.upsert_chunks(chunks, vectors)
        assert count == 2

        # Re-upserting same chunks must not duplicate points
        memory_qdrant.upsert_chunks(chunks, vectors)
        health = memory_qdrant.health_check()
        assert health["connected"] is True
        assert health["collection_exists"] is True
        assert health["points_count"] == 2

        qvec = model.encode_single("punishment for murder")
        results = memory_qdrant.search(qvec, top_k=2, filters={"act_name": "Indian Penal Code, 1860"})
        assert len(results) == 1
        assert results[0]["chunk_id"] == "chk/ipc/000001"
        assert results[0]["page_number"] == 12
        assert results[0]["jurisdiction"] == "India"
        assert results[0]["section_heading"] == "Section 302: Punishment for murder"

    def test_replace_document_removes_stale_chunks(self, memory_qdrant):
        model = EmbeddingModel.get_instance()
        v1 = model.encode(["Old clause text", "Second old clause"])
        c1 = [
            {"chunk_id": "chk/doc/0", "document_id": "doc/test", "text": "Old clause text", "chunk_index": 0, "metadata": {}},
            {"chunk_id": "chk/doc/1", "document_id": "doc/test", "text": "Second old clause", "chunk_index": 1, "metadata": {}},
        ]
        memory_qdrant.upsert_chunks(c1, v1)
        assert memory_qdrant.health_check()["points_count"] == 2

        v2 = model.encode(["Updated single clause"])
        c2 = [
            {"chunk_id": "chk/doc/0", "document_id": "doc/test", "text": "Updated single clause", "chunk_index": 0, "metadata": {}},
        ]
        memory_qdrant.replace_document("doc/test", c2, v2)
        assert memory_qdrant.health_check()["points_count"] == 1


class TestIngestionAndReconstruction:
    def test_idempotent_ingestion_and_hybrid_reconstruction(self, tmp_path, memory_qdrant, monkeypatch):
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        sample_txt = raw_dir / "sample_act.txt"
        sample_txt.write_text(
            "Section 1. Short title and extent.\nThis Act applies to the whole of India.\n\n"
            "Section 2. Punishment for theft.\nWhoever commits theft shall be punished with imprisonment.\n",
            encoding="utf-8",
        )

        corpus_dir = tmp_path / "corpus"
        faiss_dir = tmp_path / "faiss"
        bm25_dir = tmp_path / "bm25"
        monkeypatch.setattr(settings, "corpus_path", str(corpus_dir))
        monkeypatch.setattr(settings, "faiss_index_path", str(faiss_dir))
        monkeypatch.setattr(settings, "bm25_index_path", str(bm25_dir))

        model = EmbeddingModel.get_instance()

        # First ingestion uploads chunks
        summary1 = ingest_directory(raw_dir, memory_qdrant, model, build_local_indexes=False)
        assert summary1["documents_succeeded"] == 1
        assert summary1["chunks_uploaded"] >= 1
        uploaded_count = summary1["chunks_uploaded"]

        # Second ingestion of unchanged file skips it (no duplicates)
        summary2 = ingest_directory(raw_dir, memory_qdrant, model, build_local_indexes=False)
        assert summary2["documents_skipped"] == 1
        assert summary2["chunks_uploaded"] == 0
        assert memory_qdrant.health_check()["points_count"] == uploaded_count

        # Now reconstruct FAISS + BM25 from Qdrant on a fresh container (no local files)
        retriever = HybridRetriever(
            faiss_manager=FAISSIndexManager(index_path=str(faiss_dir)),
            bm25_engine=BM25Engine(index_path=str(bm25_dir)),
            embedding_model=model,
            qdrant_store=memory_qdrant,
        )
        retriever.load()

        assert retriever.faiss.is_loaded
        assert retriever.bm25.bm25 is not None
        assert len(retriever.chunks_by_id) == uploaded_count

        res = retriever.retrieve("punishment for theft", top_k=2)
        assert res.total_results >= 1
        assert any("theft" in r.text.lower() for r in res.results)


class TestAPIHealthAndCORS:
    def test_health_ready_and_cors(self, memory_qdrant):
        from src.main import app

        with (
            patch("src.main.PipelineOrchestrator.initialize", return_value=None),
            patch("src.vectorstore.QdrantVectorStore", return_value=memory_qdrant),
        ):
            with TestClient(app) as client:
                app.state.pipeline.retriever = MagicMock()
                app.state.pipeline.llm = MagicMock()

                r_health = client.get("/health", headers={"Origin": "http://localhost:5173"})
                assert r_health.status_code == 200
                data = r_health.json()
                assert data["status"] == "healthy"
                assert data["indexes_loaded"] is True
                assert r_health.headers.get("access-control-allow-origin") == "http://localhost:5173"

                r_ready = client.get("/health/ready")
                assert r_ready.status_code == 200
                assert r_ready.json()["ready"] is True

                # When retriever is unavailable, /health reports degraded and /health/ready returns 503
                app.state.pipeline.retriever = None
                r_degraded = client.get("/health")
                assert r_degraded.status_code == 200
                assert r_degraded.json()["status"] == "degraded"
                assert r_degraded.json()["indexes_loaded"] is False

                r_not_ready = client.get("/health/ready")
                assert r_not_ready.status_code == 503
                assert r_not_ready.json()["ready"] is False
