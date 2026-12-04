"""Qdrant Cloud persistent vector store integration."""

import uuid
from typing import Any, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from src.config.settings import settings
from src.core.logging import logger

PAYLOAD_INDEX_FIELDS: tuple[str, ...] = (
    "document_id",
    "chunk_id",
    "source_filename",
    "act_name",
    "section_number",
    "jurisdiction",
    "content_hash",
)


class QdrantVectorStore:
    """Manages connection, collection lifecycle, upserts, retrieval, and health checks for Qdrant."""

    def __init__(
        self,
        url: str = "",
        api_key: str = "",
        collection_name: str = "",
        vector_size: int | None = None,
        timeout: float | None = None,
        client: QdrantClient | None = None,
    ):
        self.url = url or settings.qdrant_url
        self.api_key = api_key or settings.qdrant_api_key
        self.collection_name = collection_name or settings.qdrant_collection
        self.vector_size = vector_size or settings.qdrant_vector_size
        self.timeout = timeout if timeout is not None else settings.qdrant_timeout
        self._client: QdrantClient | None = client

    @property
    def is_configured(self) -> bool:
        """Return True when Qdrant connection settings or an injected client are present."""
        return bool(self._client is not None or self.url)

    def get_client(self) -> QdrantClient:
        """Lazily create and return the QdrantClient instance."""
        if self._client is None:
            if not self.url:
                raise ValueError("QDRANT_URL is not configured")
            self._client = QdrantClient(
                url=self.url,
                api_key=self.api_key or None,
                timeout=self.timeout,
            )
        return self._client

    @staticmethod
    def point_id_for_chunk(chunk_id: str, document_id: str = "") -> str:
        """Return a deterministic UUIDv5 point ID for a chunk."""
        key = f"{document_id}:{chunk_id}" if document_id else chunk_id
        return str(uuid.uuid5(uuid.NAMESPACE_URL, key))

    def ensure_collection(self) -> bool:
        """Create the collection and payload indexes only if the collection does not exist.

        Returns True if the collection was newly created, False if it already existed.
        """
        client = self.get_client()
        if client.collection_exists(self.collection_name):
            return False

        client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=self.vector_size,
                distance=Distance.COSINE,
            ),
        )
        for field_name in PAYLOAD_INDEX_FIELDS:
            client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=PayloadSchemaType.KEYWORD,
            )
        logger.info(
            "Created Qdrant collection",
            collection=self.collection_name,
            vector_size=self.vector_size,
        )
        return True

    def get_document_content_hash(self, document_id: str) -> Optional[str]:
        """Return the stored content_hash for a document_id, or None if not present."""
        client = self.get_client()
        if not client.collection_exists(self.collection_name):
            return None

        points, _ = client.scroll(
            collection_name=self.collection_name,
            scroll_filter=Filter(
                must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
            ),
            limit=1,
            with_payload=["content_hash"],
            with_vectors=False,
        )
        if not points:
            return None
        payload = points[0].payload or {}
        return payload.get("content_hash")

    def delete_document(self, document_id: str) -> None:
        """Delete all points belonging to document_id."""
        client = self.get_client()
        if not client.collection_exists(self.collection_name):
            return
        client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
            ),
            wait=True,
        )
        logger.info("Deleted document points from Qdrant", document_id=document_id)

    def upsert_chunks(
        self,
        chunks: list[dict[str, Any]],
        vectors: list[list[float]],
        batch_size: int = 100,
    ) -> int:
        """Upsert chunk payloads and their embedding vectors into Qdrant in batches."""
        if len(chunks) != len(vectors):
            raise ValueError(f"Chunks count ({len(chunks)}) does not match vectors count ({len(vectors)})")
        if not chunks:
            return 0

        self.ensure_collection()
        client = self.get_client()
        total = 0

        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_vectors = vectors[start : start + batch_size]
            points: list[PointStruct] = []

            for offset, (chunk, vec) in enumerate(zip(batch_chunks, batch_vectors)):
                chunk_id = chunk["chunk_id"]
                document_id = chunk.get("document_id", "")
                meta = chunk.get("metadata") or {}
                payload: dict[str, Any] = {
                    "document_id": document_id,
                    "chunk_id": chunk_id,
                    "parent_id": chunk.get("parent_id"),
                    "text": chunk.get("text", ""),
                    "heading": chunk.get("heading"),
                    "section_heading": chunk.get("section_heading") or chunk.get("heading"),
                    "chunk_type": chunk.get("chunk_type", ""),
                    "hierarchy_level": chunk.get("hierarchy_level", 0),
                    "chunk_index": chunk.get("chunk_index", start + offset),
                    "source_filename": chunk.get("source_filename") or meta.get("source_filename", ""),
                    "document_name": chunk.get("document_name") or meta.get("source_doc_title", ""),
                    "page_number": chunk.get("page_number") if chunk.get("page_number") is not None else meta.get("page_number"),
                    "jurisdiction": chunk.get("jurisdiction") or meta.get("jurisdiction"),
                    "act_name": meta.get("act_name"),
                    "section_number": meta.get("section_number"),
                    "cross_references": meta.get("cross_references", []),
                    "content_hash": chunk.get("content_hash") or meta.get("content_hash"),
                    "metadata": meta,
                }
                points.append(
                    PointStruct(
                        id=self.point_id_for_chunk(chunk_id, document_id),
                        vector=[float(v) for v in vec],
                        payload=payload,
                    )
                )

            client.upsert(collection_name=self.collection_name, points=points, wait=True)
            total += len(points)

        logger.info("Upserted chunks to Qdrant", collection=self.collection_name, count=total)
        return total

    def replace_document(
        self,
        document_id: str,
        chunks: list[dict[str, Any]],
        vectors: list[list[float]],
        batch_size: int = 100,
    ) -> int:
        """Delete existing points for document_id and upsert the new chunks."""
        self.ensure_collection()
        self.delete_document(document_id)
        return self.upsert_chunks(chunks, vectors, batch_size=batch_size)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Search Qdrant by vector similarity with optional exact-match metadata filters."""
        client = self.get_client()
        query_filter = self._build_filter(filters) if filters else None
        response = client.query_points(
            collection_name=self.collection_name,
            query=[float(v) for v in query_vector],
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )
        results: list[dict[str, Any]] = []
        for point in response.points:
            payload = dict(point.payload or {})
            payload["score"] = float(point.score)
            payload["point_id"] = str(point.id)
            results.append(payload)
        return results

    def fetch_all_points(
        self,
        batch_size: int = 256,
        with_vectors: bool = True,
    ) -> tuple[list[dict[str, Any]], list[list[float]]]:
        """Scroll through all points in the collection and return (chunks, vectors)."""
        client = self.get_client()
        if not client.collection_exists(self.collection_name):
            return [], []

        chunks: list[dict[str, Any]] = []
        vectors: list[list[float]] = []
        offset = None

        while True:
            points, next_offset = client.scroll(
                collection_name=self.collection_name,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=with_vectors,
            )
            if not points:
                break

            for point in points:
                payload = dict(point.payload or {})
                meta = dict(payload.get("metadata") or {})
                if "source_doc_title" not in meta and payload.get("document_name"):
                    meta["source_doc_title"] = payload["document_name"]
                if "act_name" not in meta and payload.get("act_name") is not None:
                    meta["act_name"] = payload["act_name"]
                if "section_number" not in meta and payload.get("section_number") is not None:
                    meta["section_number"] = payload["section_number"]
                if "cross_references" not in meta and payload.get("cross_references") is not None:
                    meta["cross_references"] = payload["cross_references"]

                chunk = {
                    "chunk_id": payload.get("chunk_id", str(point.id)),
                    "document_id": payload.get("document_id", ""),
                    "parent_id": payload.get("parent_id"),
                    "text": payload.get("text", ""),
                    "heading": payload.get("heading") or payload.get("section_heading"),
                    "hierarchy_level": payload.get("hierarchy_level", 0),
                    "chunk_type": payload.get("chunk_type", ""),
                    "chunk_index": payload.get("chunk_index", len(chunks)),
                    "metadata": meta,
                }
                chunks.append(chunk)
                if with_vectors:
                    vec = point.vector
                    if isinstance(vec, dict):
                        vec = next(iter(vec.values()), [])
                    vectors.append(list(vec or []))

            if next_offset is None:
                break
            offset = next_offset

        # Preserve deterministic ordering by chunk_index / chunk_id
        if chunks and with_vectors:
            paired = sorted(
                zip(chunks, vectors),
                key=lambda item: (item[0].get("chunk_index", 0), item[0].get("chunk_id", "")),
            )
            chunks = [c for c, _ in paired]
            vectors = [v for _, v in paired]
        elif chunks:
            chunks.sort(key=lambda c: (c.get("chunk_index", 0), c.get("chunk_id", "")))

        return chunks, vectors

    def health_check(self) -> dict[str, Any]:
        """Check Qdrant connectivity and collection status without raising."""
        if not self.is_configured:
            return {
                "configured": False,
                "connected": False,
                "collection_exists": False,
                "points_count": None,
                "error": "QDRANT_URL is not configured",
            }
        try:
            client = self.get_client()
            exists = client.collection_exists(self.collection_name)
            points_count: Optional[int] = None
            if exists:
                info = client.get_collection(self.collection_name)
                points_count = info.points_count
            return {
                "configured": True,
                "connected": True,
                "collection_exists": exists,
                "points_count": points_count,
                "error": None,
            }
        except Exception as e:
            logger.warning("Qdrant health check failed", error=str(e))
            return {
                "configured": True,
                "connected": False,
                "collection_exists": False,
                "points_count": None,
                "error": str(e),
            }

    @staticmethod
    def _build_filter(filters: dict[str, Any]) -> Optional[Filter]:
        conditions = [
            FieldCondition(key=k, match=MatchValue(value=v))
            for k, v in filters.items()
            if v is not None
        ]
        return Filter(must=conditions) if conditions else None
