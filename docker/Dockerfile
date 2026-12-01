# One image for the pipeline, the API and the orchestrator worker.
# bookworm (Debian 12) pinned: trixie dropped openjdk-17, and Spark 3.5 supports Java 8/11/17 only
FROM python:3.11-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR=false

# libgomp: LightGBM / FAISS OpenMP; openjdk: optional PySpark engine (features.engine: spark)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 openjdk-17-jre-headless curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/crp
COPY requirements.txt .
# CPU-only torch wheel first (the default PyPI wheel pulls CUDA, several GB), then the rest
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
    && pip install -r requirements.txt

COPY pyproject.toml ./
COPY src ./src
COPY configs ./configs
COPY orchestration ./orchestration
RUN pip install --no-deps -e .

RUN useradd --create-home --uid 1000 crp && chown -R crp /opt/crp
USER crp

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["uvicorn", "crp.serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
