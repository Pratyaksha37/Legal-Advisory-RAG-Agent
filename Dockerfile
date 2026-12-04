FROM python:3.12-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-cache-dir -e .

FROM python:3.12-slim

WORKDIR /app
COPY --from=builder /usr/local/lib/python3.12/site-packages/ /usr/local/lib/python3.12/site-packages/
COPY --from=builder /app/src/ /app/src/
COPY scripts/ scripts/

# Pre-download NLTK tokenizers/stopwords so BM25 does not depend on runtime downloads
RUN python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True); nltk.download('stopwords', quiet=True)"

ENV TOKENIZERS_PARALLELISM=false
ENV JOBLIB_START_METHOD=fork
ENV USE_CROSS_ENCODER=0
ENV PORT=10000

EXPOSE 10000

CMD ["sh", "-c", "python -m uvicorn src.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
