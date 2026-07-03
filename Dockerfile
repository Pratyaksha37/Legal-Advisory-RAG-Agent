FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
RUN pip install --no-cache-dir .

RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2', device='cpu')"

COPY . .

RUN python scripts/build_indexes.py

EXPOSE 8000

ENV TOKENIZERS_PARALLELISM=false
ENV JOBLIB_START_METHOD=fork
ENV LOKY_MAX_CPU_COUNT=1
ENV OMP_NUM_THREADS=1

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
