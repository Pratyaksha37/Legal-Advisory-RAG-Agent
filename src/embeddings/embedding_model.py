import os
from typing import Any

from src.config.settings import settings

FASTEMBED_MODEL_ALIASES: dict[str, str] = {
    "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
}


class EmbeddingModel:
    _instance: "EmbeddingModel | None" = None

    def __init__(self, model_name: str = ""):
        self.model_name = model_name or settings.embedding_model_name
        self._model: Any = None
        self._backend: str = ""

    def load(self) -> None:
        if self._model is not None:
            return

        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")

        preferred = os.environ.get("EMBEDDING_BACKEND", "").strip().lower()
        use_fastembed = preferred == "fastembed"
        if not use_fastembed and preferred != "sentence_transformers":
            try:
                import sentence_transformers  # noqa: F401
            except ImportError:
                use_fastembed = True

        if use_fastembed:
            from fastembed import TextEmbedding

            fe_name = FASTEMBED_MODEL_ALIASES.get(self.model_name, self.model_name)
            self._model = TextEmbedding(fe_name, threads=1)
            self._backend = "fastembed"
        else:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")
            self._backend = "sentence_transformers"

    @property
    def model(self) -> Any:
        if self._model is None:
            self.load()
        return self._model

    def encode(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        self.load()
        if self._backend == "fastembed":
            return [vec.tolist() for vec in self.model.embed(texts, batch_size=batch_size)]

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return embeddings.tolist()

    def encode_single(self, text: str) -> list[float]:
        return self.encode([text])[0]

    @classmethod
    def get_instance(cls, model_name: str = "") -> "EmbeddingModel":
        if cls._instance is None:
            cls._instance = cls(model_name)
        return cls._instance
