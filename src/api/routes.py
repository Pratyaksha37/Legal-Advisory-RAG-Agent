import gc
import os
import secrets
import shutil
import tempfile

from fastapi import APIRouter, Depends, File, HTTPException, Request, Response, UploadFile
import numpy as np

from src.api.dependencies import get_pipeline
from src.api.request_models import AskRequest, AskResponse, HealthResponse
from src.chunking import HierarchicalChunker
from src.config.settings import settings
from src.core.logging import logger
from src.embeddings import EmbeddingPipeline
from src.ingestion import load_document
from src.pipeline.ephemeral_store import EphemeralStore
from src.schema import CorpusBuilder

router = APIRouter()

ephemeral_store = EphemeralStore(ttl=settings.session_ttl_seconds)


def _cookie_params(request: Request) -> dict:
    if settings.session_cookie_secure is not None:
        secure = settings.session_cookie_secure
    else:
        proto = (request.headers.get("x-forwarded-proto") or "").lower()
        secure = request.url.scheme == "https" or proto == "https" or bool(os.environ.get("RENDER"))

    samesite = settings.session_cookie_samesite.strip().lower() if settings.session_cookie_samesite else (
        "none" if secure else "lax"
    )
    return {
        "httponly": True,
        "secure": secure,
        "samesite": samesite,
        "path": "/",
    }


def _set_session_cookie(response: Response, sid: str, request: Request) -> None:
    response.set_cookie(
        key=settings.session_cookie_name,
        value=sid,
        max_age=settings.session_ttl_seconds,
        **_cookie_params(request),
    )


def _clear_session_cookie(response: Response, request: Request) -> None:
    response.delete_cookie(
        key=settings.session_cookie_name,
        **_cookie_params(request),
    )


def _verify_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if not origin:
        return
    allowed = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
    if "*" not in allowed and origin not in allowed:
        raise HTTPException(status_code=403, detail="Origin not allowed")


@router.post("/ask", response_model=AskResponse)
async def ask(
    request: AskRequest,
    http_request: Request,
    http_response: Response,
    pipeline=Depends(get_pipeline),
) -> AskResponse:
    _verify_origin(http_request)

    cookie_sid = http_request.cookies.get(settings.session_cookie_name, "")
    session = ephemeral_store.get(cookie_sid) if cookie_sid else None

    if cookie_sid and session is None:
        # Stale or expired cookie: clear it and do not reuse old session data
        _clear_session_cookie(http_response, http_request)
    elif not cookie_sid:
        # Establish a new session cookie for multi-turn conversation continuity
        new_sid = secrets.token_urlsafe(32)
        session = ephemeral_store.get_or_create(new_sid)
        _set_session_cookie(http_response, new_sid, http_request)

    session_vectors = session.vectors if session and session.has_data else None
    session_chunks = session.chunks if session and session.has_data else None
    history = session.get_recent_history() if session else None
    if session:
        session.touch()

    result = pipeline.ask(
        request.query,
        top_k=request.top_k,
        session_vectors=session_vectors,
        session_chunks=session_chunks,
        conversation_history=history,
    )

    if session and result.guardrail_results.get("injection", True):
        session.add_turn(request.query, result.answer)

    return result


@router.post("/upload")
async def upload_document(
    http_request: Request,
    http_response: Response,
    file: UploadFile = File(...),
):
    _verify_origin(http_request)

    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in (".pdf",):
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}. Only PDF is supported.")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file")

    cookie_sid = http_request.cookies.get(settings.session_cookie_name, "")
    existing = ephemeral_store.get(cookie_sid) if cookie_sid else None
    sid = cookie_sid if existing is not None else secrets.token_urlsafe(32)

    tmpdir = tempfile.mkdtemp()
    try:
        tmppath = os.path.join(tmpdir, file.filename or "upload.pdf")
        with open(tmppath, "wb") as f:
            f.write(contents)
        del contents

        data = load_document(tmppath)
        doc = CorpusBuilder().build_document(data)
        del data
        chunk_result = HierarchicalChunker().chunk(doc)
        del doc
        embedding_pipeline = EmbeddingPipeline()
        vector_store = embedding_pipeline.embed_chunks(chunk_result, batch_size=8)

        chunk_dicts = [c.model_dump() for c in chunk_result.chunks]
        del chunk_result
        vec_list = []
        chunk_ids = []
        for vid in vector_store.vector_ids:
            vec_list.append(vector_store.get_vector(vid))
            chunk_ids.append(vector_store.get_chunk_id(vid))
        del vector_store
        vectors_array = np.array(vec_list, dtype=np.float32) if vec_list else np.empty((0, 384), dtype=np.float32)

        session = ephemeral_store.get_or_create(sid)
        session.add_document(chunk_dicts, vectors_array, chunk_ids, file.filename or "document.pdf")
        _set_session_cookie(http_response, sid, http_request)
        gc.collect()

        return {
            "status": "ok",
            "file_name": file.filename,
            "chunks": len(chunk_dicts),
            "vectors": len(vec_list),
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


@router.get("/session")
async def get_session_status(
    http_request: Request,
    http_response: Response,
):
    cookie_sid = http_request.cookies.get(settings.session_cookie_name, "")
    session = ephemeral_store.get(cookie_sid) if cookie_sid else None
    if cookie_sid and session is None:
        _clear_session_cookie(http_response, http_request)
    if session is None:
        return {"active": False, "file_names": [], "history_length": 0}
    return {
        "active": True,
        "file_names": list(session.file_names),
        "history_length": len(session.history),
    }


@router.delete("/session")
async def delete_session(
    http_request: Request,
    http_response: Response,
):
    _verify_origin(http_request)
    cookie_sid = http_request.cookies.get(settings.session_cookie_name, "")
    if cookie_sid:
        ephemeral_store.remove(cookie_sid)
    _clear_session_cookie(http_response, http_request)
    return {"status": "cleared"}


@router.get("/health", response_model=HealthResponse)
async def health(
    pipeline=Depends(get_pipeline),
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
    pipeline=Depends(get_pipeline),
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
