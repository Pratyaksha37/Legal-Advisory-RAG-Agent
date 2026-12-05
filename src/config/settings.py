from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    llm_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("LLM_API_KEY", "GROQ_API_KEY"),
    )
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model_name: str = "openai/gpt-oss-120b"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 4096
    llm_top_p: float = 1.0
    llm_timeout: float = 120.0
    llm_max_retries: int = 3

    use_cross_encoder: bool = False
    embedding_model_name: str = "all-MiniLM-L6-v2"

    corpus_path: str = "data/corpus"
    faiss_index_path: str = "data/indexes/faiss"
    bm25_index_path: str = "data/indexes/bm25"
    embeddings_path: str = "data/embeddings"
    telemetry_path: str = "data/telemetry"

    retrieval_top_k: int = 5
    vector_weight: float = 0.5
    bm25_weight: float = 0.5
    fusion_method: str = "rrf"

    confidence_threshold: float = 0.35

    cors_origins: str = "http://localhost:3000,http://localhost:5173"

    session_ttl_seconds: int = 1800
    session_cookie_name: str = "legal_rag_session"
    session_cookie_secure: bool | None = None
    session_cookie_samesite: str = ""

    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "legal_documents"
    qdrant_vector_size: int = 384
    qdrant_timeout: float = 30.0

    log_level: str = "INFO"
    app_name: str = "legal-rag"


settings = Settings()
