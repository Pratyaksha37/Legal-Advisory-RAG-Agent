FROM python:3.12-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

FROM python:3.12-slim

WORKDIR /app
COPY --from=builder /usr/local/lib/python3.12/site-packages/ /usr/local/lib/python3.12/site-packages/
COPY src/ src/
COPY scripts/ scripts/

# Pre-download NLTK data and fastembed ONNX model so runtime startup stays fast and under 512Mi
RUN python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True); nltk.download('stopwords', quiet=True)" \
    && python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/all-MiniLM-L6-v2', threads=1)"

ENV PYTHONPATH=/app
ENV TOKENIZERS_PARALLELISM=false
ENV JOBLIB_START_METHOD=fork
ENV OMP_NUM_THREADS=1
ENV MKL_NUM_THREADS=1
ENV USE_CROSS_ENCODER=0
ENV EMBEDDING_BACKEND=fastembed
ENV ASYNC_STARTUP=1
ENV PORT=10000

EXPOSE 10000

CMD ["sh", "-c", "python -m uvicorn src.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
