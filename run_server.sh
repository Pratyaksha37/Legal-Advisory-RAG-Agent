#!/bin/bash
# Start the Legal RAG server with required environment variables
# Prevents loky multiprocessing crash on Python 3.14

USE_CROSS_ENCODER=false \
TOKENIZERS_PARALLELISM=false \
JOBLIB_START_METHOD=fork \
LOKY_MAX_CPU_COUNT=1 \
OMP_NUM_THREADS=1 \
exec python3 -m uvicorn src.main:app --port 8000 "$@"
