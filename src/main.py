import os
import threading
import time

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["JOBLIB_START_METHOD"] = "fork"

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.api import router
from src.api.routes import ephemeral_store
from src.config.settings import settings
from src.core.logging import setup_logging, logger
from src.generation.query_rewriter import LegalQueryExpander
from src.pipeline.orchestrator import PipelineOrchestrator
from src.retrieval.reranker import CrossEncoderReranker, NoopReranker
from src.telemetry import TelemetryLogger


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging(settings.log_level)

    reranker: CrossEncoderReranker | NoopReranker | None = None
    if settings.use_cross_encoder:
        try:
            ce = CrossEncoderReranker()
            ce._load_model()
            reranker = ce
            logger.info("Cross-encoder reranker loaded")
        except Exception as e:
            logger.warning("Cross-encoder not available", error=str(e))
            reranker = NoopReranker()
    else:
        logger.info("Cross-encoder disabled, using noop reranker")
        reranker = NoopReranker()

    pipeline = PipelineOrchestrator(
        query_rewriter=LegalQueryExpander(),
        reranker=reranker,
    )
    app.state.pipeline = pipeline
    app.state.telemetry = TelemetryLogger()

    def _init_pipeline() -> None:
        try:
            pipeline.initialize()
        except Exception as e:
            logger.error("Pipeline initialization failed; running in degraded mode", error=str(e))

    if os.environ.get("ASYNC_STARTUP", "0").strip().lower() in ("1", "true", "yes"):
        threading.Thread(target=_init_pipeline, daemon=True).start()
        logger.info("Background pipeline initialization started")
    else:
        _init_pipeline()

    cleanup_stop = threading.Event()
    def _cleanup_loop() -> None:
        while not cleanup_stop.wait(timeout=60):
            n = ephemeral_store.cleanup()
            if n:
                logger.info("Cleaned up expired sessions", count=n)

    cleanup_thread = threading.Thread(target=_cleanup_loop, daemon=True)
    cleanup_thread.start()
    logger.info("Session cleanup thread started")

    logger.info("Application started", app_name=settings.app_name)
    yield
    cleanup_stop.set()
    logger.info("Application shutting down", app_name=settings.app_name)


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="Legal Advisory RAG Platform for Indian Law",
    lifespan=lifespan,
)

cors_origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
allow_credentials = "*" not in cors_origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
