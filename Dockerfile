FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NUMBA_CACHE_DIR=/tmp/numba_cache

COPY pyproject.toml .
RUN pip install --no-cache-dir \
    numpy==1.26.4 \
    numba==0.60.0 \
    pytest==8.3.3 \
    hypothesis==6.115.0

COPY src/ ./src/
COPY tests/ ./tests/
COPY Makefile README.md SUBMISSION.md ./

RUN PYTHONPATH=src pytest -v

CMD ["python", "src/main.py"]
