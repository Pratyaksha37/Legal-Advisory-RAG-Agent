"""Standalone idempotent document ingestion pipeline for Qdrant + local FAISS/BM25 indexes."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.build_indexes import (
    CONST_ALT_NAMES,
    extract_text,
    find_cross_references,
    parse_constitution,
    parse_ipc_bns,
)
from src.chunking import HierarchicalChunker
from src.config.constants import CHUNKS_FILE, SUPPORTED_EXTENSIONS
from src.config.settings import settings
from src.core.logging import logger
from src.embeddings import EmbeddingModel
from src.ingestion import load_document
from src.retrieval import BM25Engine, FAISSIndexManager
from src.schema import CorpusBuilder
from src.vectorstore import QdrantVectorStore

KNOWN_LEGAL_PDFS: dict[str, tuple[str, str]] = {
    "IPC.pdf": ("ipc_bns", "Indian Penal Code, 1860"),
    "Bharatiya Nyaya Sanhita (BNS).pdf": ("ipc_bns", "Bharatiya Nyaya Sanhita, 2023"),
    "Constitution.pdf": ("constitution", "Constitution of India"),
    "CrCP.pdf": ("ipc_bns", "Code of Criminal Procedure, 1973"),
}


def compute_file_hash(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def stable_document_id(act_or_title: str) -> str:
    """Create a deterministic document_id from act/document name."""
    slug = re.sub(r"[^a-z0-9]+", "_", act_or_title.lower()).strip("_")
    return f"doc/{slug}"


def load_and_chunk_file(file_path: Path, content_hash: str) -> tuple[str, list[dict[str, Any]]]:
    """Load and chunk a single document using existing project loaders and chunkers."""
    if file_path.name in KNOWN_LEGAL_PDFS:
        parser_type, act_name = KNOWN_LEGAL_PDFS[file_path.name]
        text = extract_text(str(file_path))
        if parser_type == "constitution":
            provisions = parse_constitution(text)
        else:
            provisions = parse_ipc_bns(text, act_name)

        doc_id = stable_document_id(act_name)
        chunks: list[dict[str, Any]] = []
        for idx, p in enumerate(provisions):
            refs = find_cross_references(p["content"])
            chunk_text = f"{p['title']}. {p['content']}" if p["title"] else p["content"]
            chunk_text = re.sub(r"\s+", " ", chunk_text).strip()
            alt_name = CONST_ALT_NAMES.get(p["number"], "")
            heading = (
                f"Article {p['number']}: {p['title']} {'/ ' + alt_name if alt_name else ''}".strip()
                if act_name == "Constitution of India"
                else f"{p['type'].title()} {p['number']}: {p['title']}"
            )
            chunk_id = f"chk/{doc_id.split('/', 1)[1]}/{idx:06d}"
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": doc_id,
                    "parent_id": None,
                    "text": chunk_text,
                    "heading": heading,
                    "section_heading": heading,
                    "hierarchy_level": 2,
                    "chunk_type": p["type"],
                    "chunk_index": idx,
                    "source_filename": file_path.name,
                    "document_name": act_name,
                    "page_number": p.get("page_number"),
                    "jurisdiction": "India",
                    "content_hash": content_hash,
                    "metadata": {
                        "source_doc_title": act_name,
                        "source_filename": file_path.name,
                        "act_name": act_name,
                        "section_number": p["number"],
                        "cross_references": refs,
                        "jurisdiction": "India",
                        "content_hash": content_hash,
                    },
                }
            )
        return doc_id, chunks

    doc_data = load_document(str(file_path))
    doc = CorpusBuilder().build_document(doc_data)
    doc_id = stable_document_id(doc.title or file_path.stem)
    doc.id = doc_id
    chunk_result = HierarchicalChunker().chunk(doc)

    jurisdiction = getattr(doc, "jurisdiction", None) or doc.metadata.get("jurisdiction") or "India"
    chunks = []
    for idx, c in enumerate(chunk_result.chunks):
        chunk_id = f"chk/{doc_id.split('/', 1)[1]}/{idx:06d}"
        meta = dict(c.metadata or {})
        meta.setdefault("source_doc_title", doc.title or file_path.stem)
        meta["source_filename"] = file_path.name
        meta["jurisdiction"] = jurisdiction
        meta["content_hash"] = content_hash
        chunks.append(
            {
                "chunk_id": chunk_id,
                "document_id": doc_id,
                "parent_id": c.parent_id,
                "text": c.text,
                "heading": c.heading,
                "section_heading": c.heading,
                "hierarchy_level": c.hierarchy_level,
                "chunk_type": c.chunk_type,
                "chunk_index": idx,
                "source_filename": file_path.name,
                "document_name": doc.title or file_path.stem,
                "page_number": meta.get("page_number"),
                "jurisdiction": jurisdiction,
                "content_hash": content_hash,
                "metadata": meta,
            }
        )
    return doc_id, chunks


def ingest_directory(
    input_dir: Path,
    qdrant: QdrantVectorStore,
    embedding_model: EmbeddingModel,
    force: bool = False,
    build_local_indexes: bool = True,
) -> dict[str, Any]:
    """Ingest all supported documents from input_dir into Qdrant and optionally local indexes."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    files = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    qdrant.ensure_collection()

    summary: dict[str, Any] = {
        "documents_found": len(files),
        "documents_processed": 0,
        "documents_skipped": 0,
        "documents_succeeded": 0,
        "documents_failed": 0,
        "chunks_uploaded": 0,
        "errors": [],
    }

    all_chunks_for_local: list[dict[str, Any]] = []
    all_vectors_for_local: dict[str, list[float]] = {}
    all_chunk_map_for_local: dict[str, str] = {}

    for file_path in files:
        summary["documents_processed"] += 1
        try:
            content_hash = compute_file_hash(file_path)
            doc_id, chunks = load_and_chunk_file(file_path, content_hash)
            if not chunks:
                logger.warning("No chunks extracted", file=file_path.name)
                summary["documents_skipped"] += 1
                continue

            existing_hash = qdrant.get_document_content_hash(doc_id)
            if existing_hash == content_hash and not force:
                logger.info("Skipping unchanged document", file=file_path.name, document_id=doc_id)
                summary["documents_skipped"] += 1
                continue

            texts = [c["text"] for c in chunks]
            vectors = embedding_model.encode(texts, batch_size=32)

            uploaded = qdrant.replace_document(doc_id, chunks, vectors)
            summary["documents_succeeded"] += 1
            summary["chunks_uploaded"] += uploaded

            if build_local_indexes:
                base_idx = len(all_chunks_for_local)
                for offset, (chunk, vec) in enumerate(zip(chunks, vectors)):
                    vid = f"vec/{base_idx + offset:08x}"
                    all_chunks_for_local.append(chunk)
                    all_vectors_for_local[vid] = vec
                    all_chunk_map_for_local[vid] = chunk["chunk_id"]

            print(f"[OK] {file_path.name}: {uploaded} chunks uploaded (doc_id={doc_id})")
        except Exception as exc:
            summary["documents_failed"] += 1
            summary["errors"].append({"file": file_path.name, "error": str(exc)})
            logger.error("Failed to ingest document", file=file_path.name, error=str(exc))
            print(f"[FAILED] {file_path.name}: {exc}")

    if build_local_indexes and all_chunks_for_local:
        corpus_dir = Path(settings.corpus_path)
        corpus_dir.mkdir(parents=True, exist_ok=True)
        with open(corpus_dir / CHUNKS_FILE, "w", encoding="utf-8") as f:
            json.dump(all_chunks_for_local, f, indent=2)

        faiss_mgr = FAISSIndexManager()
        faiss_mgr.build(all_vectors_for_local, all_chunk_map_for_local)
        faiss_mgr.save()

        bm25 = BM25Engine()
        bm25.build(all_chunks_for_local)
        bm25.save()
        print(f"[LOCAL INDEXES] Saved {len(all_chunks_for_local)} chunks to FAISS + BM25")

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest legal documents into Qdrant Cloud")
    parser.add_argument("--input-dir", default="data/raw", help="Directory containing source documents")
    parser.add_argument("--force", action="store_true", help="Re-ingest even if file hash is unchanged")
    parser.add_argument(
        "--skip-local-indexes",
        action="store_true",
        help="Only upload to Qdrant without writing local FAISS/BM25 indexes",
    )
    args = parser.parse_args()

    qdrant = QdrantVectorStore()
    if not qdrant.is_configured:
        print("ERROR: QDRANT_URL must be set in environment or .env", file=sys.stderr)
        return 1

    embedding_model = EmbeddingModel.get_instance()
    summary = ingest_directory(
        input_dir=Path(args.input_dir),
        qdrant=qdrant,
        embedding_model=embedding_model,
        force=args.force,
        build_local_indexes=not args.skip_local_indexes,
    )

    print("\nIngestion Summary:")
    print(json.dumps(summary, indent=2))
    return 1 if summary["documents_failed"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
