# Production image: pinned base, pinned wheels, single-threaded numerics => reproducible results.
FROM python:3.12.3-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /app
COPY requirements.lock.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.lock.txt

COPY src ./src
COPY tests ./tests

# Default command = full end-to-end pipeline on the built-in synthetic evaluation data
CMD ["python", "-m", "illiquid.cli", "run", "--seed", "7", "--out", "/app/results"]
