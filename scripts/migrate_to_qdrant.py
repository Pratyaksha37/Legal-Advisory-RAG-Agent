"""Migrate existing FAISS-indexed corpus and chunks.json into Qdrant without re-embedding."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import faiss

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.constants import CHUNKS_FILE
from src.config.settings import settings
from src.retrieval.faiss_index import FAISSIndexManager
from src.vectorstore import QdrantVectorStore


def migrate(batch_size: int = 100) -> int:
    qdrant = QdrantVectorStore()
    if not qdrant.is_configured:
        print("ERROR: QDRANT_URL must be set in environment or .env", file=sys.stderr)
        return 1

    chunks_path = Path(settings.corpus_path) / CHUNKS_FILE
    if not chunks_path.exists():
        print(f"ERROR: Chunks file not found: {chunks_path}", file=sys.stderr)
        return 1

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    faiss_mgr = FAISSIndexManager()
    faiss_mgr.load()

    index = faiss_mgr.index
    if hasattr(index, "id_map") and hasattr(index, "index"):
        inner_index = faiss.downcast_index(index.index)
        id_map = faiss.vector_to_array(index.id_map)
        pos_by_faiss_id = {int(fid): pos for pos, fid in enumerate(id_map)}
        def _get_vec(fid: int) -> list[float]:
            return inner_index.reconstruct(pos_by_faiss_id[fid]).tolist()
    else:
        def _get_vec(fid: int) -> list[float]:
            return index.reconstruct(fid).tolist()

    chunks_by_id = {c["chunk_id"]: c for c in chunks}
    ordered_chunks = []
    ordered_vectors = []

    for idx, (chunk_id, faiss_id) in enumerate(faiss_mgr.chunk_to_id.items()):
        chunk = chunks_by_id.get(chunk_id)
        if not chunk:
            continue
        vec = _get_vec(int(faiss_id))
        enriched = dict(chunk)
        enriched.setdefault("chunk_index", idx)
        meta = dict(enriched.get("metadata") or {})
        enriched.setdefault("document_name", meta.get("source_doc_title", ""))
        enriched.setdefault("jurisdiction", meta.get("jurisdiction", "India"))
        if "content_hash" not in enriched:
            enriched["content_hash"] = hashlib.sha256(
                enriched.get("text", "").encode("utf-8")
            ).hexdigest()
        ordered_chunks.append(enriched)
        ordered_vectors.append(vec)

    if not ordered_chunks:
        print("ERROR: No matching chunks/vectors found to migrate", file=sys.stderr)
        return 1

    qdrant.ensure_collection()
    uploaded = qdrant.upsert_chunks(ordered_chunks, ordered_vectors, batch_size=batch_size)
    health = qdrant.health_check()

    print(f"Migrated {uploaded} chunks from FAISS to Qdrant collection '{qdrant.collection_name}'.")
    print(f"Qdrant collection points_count: {health.get('points_count')}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Migrate existing FAISS corpus to Qdrant")
    parser.add_argument("--batch-size", type=int, default=100, help="Upsert batch size")
    args = parser.parse_args()
    return migrate(batch_size=args.batch_size)


if __name__ == "__main__":
    raise SystemExit(main())
