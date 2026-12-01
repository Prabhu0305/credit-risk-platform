# One image for the pipeline, the API and the orchestrator worker.
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR=false

# libgomp: LightGBM / FAISS OpenMP; openjdk: optional PySpark engine (features.engine: spark)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 openjdk-17-jre-headless curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/crp
COPY requirements.txt .
# CPU-only torch wheel keeps the image ~2 GB smaller than the default CUDA build
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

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
