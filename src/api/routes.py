import os
import shutil
import tempfile

from fastapi import APIRouter, Depends, File, Header, UploadFile

import numpy as np

from src.api.dependencies import get_pipeline
from src.api.request_models import AskRequest, AskResponse, HealthResponse
from src.chunking import HierarchicalChunker
from src.core.logging import logger
from src.embeddings import EmbeddingPipeline
from src.ingestion import load_document
from src.pipeline.ephemeral_store import EphemeralStore
from src.schema import CorpusBuilder

router = APIRouter()

ephemeral_store = EphemeralStore(ttl=1800)


@router.post("/ask", response_model=AskResponse)
async def ask(
    request: AskRequest,
    pipeline = Depends(get_pipeline),
    x_session_id: str = Header(""),
) -> AskResponse:
    session = ephemeral_store.get(x_session_id) if x_session_id else None
    session_vectors = session.vectors if session and session.has_data else None
    session_chunks = session.chunks if session and session.has_data else None
    if session:
        session.touch()
    return pipeline.ask(
        request.query,
        top_k=request.top_k,
        session_vectors=session_vectors,
        session_chunks=session_chunks,
    )


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    x_session_id: str = Header(""),
):
    if not x_session_id:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="X-Session-Id header is required")

    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in (".pdf",):
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}. Only PDF is supported.")

    contents = await file.read()
    if not contents:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="Empty file")

    tmpdir = tempfile.mkdtemp()
    try:
        tmppath = os.path.join(tmpdir, file.filename or "upload.pdf")
        with open(tmppath, "wb") as f:
            f.write(contents)

        data = load_document(tmppath)
        doc = CorpusBuilder().build_document(data)
        chunk_result = HierarchicalChunker().chunk(doc)
        embedding_pipeline = EmbeddingPipeline()
        vector_store = embedding_pipeline.embed_chunks(chunk_result)

        chunk_dicts = [c.model_dump() for c in chunk_result.chunks]
        vec_list = []
        chunk_ids = []
        for vid in vector_store.vector_ids:
            vec_list.append(vector_store.get_vector(vid))
            chunk_ids.append(vector_store.get_chunk_id(vid))
        vectors_array = np.array(vec_list, dtype=np.float32) if vec_list else np.empty((0, 384), dtype=np.float32)

        session = ephemeral_store.get_or_create(x_session_id)
        session.add_document(chunk_dicts, vectors_array, chunk_ids, file.filename or "document.pdf")

        return {
            "status": "ok",
            "file_name": file.filename,
            "chunks": len(chunk_dicts),
            "vectors": len(vec_list),
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


@router.get("/health", response_model=HealthResponse)
async def health(
    pipeline = Depends(get_pipeline),
) -> HealthResponse:
    indexes_loaded = pipeline.retriever is not None
    return HealthResponse(
        status="healthy" if indexes_loaded else "degraded",
        version="0.1.0",
        indexes_loaded=indexes_loaded,
        model_loaded=pipeline.llm is not None,
    )


@router.get("/health/ready")
async def readiness(
    pipeline = Depends(get_pipeline),
):
    from fastapi.responses import JSONResponse
    from src.vectorstore import QdrantVectorStore

    indexes_loaded = pipeline.retriever is not None
    qdrant_status = QdrantVectorStore().health_check()
    ready = indexes_loaded and (not qdrant_status["configured"] or qdrant_status["connected"])
    payload = {
        "ready": ready,
        "indexes_loaded": indexes_loaded,
        "model_loaded": pipeline.llm is not None,
        "qdrant": qdrant_status,
    }
    return JSONResponse(content=payload, status_code=200 if ready else 503)
