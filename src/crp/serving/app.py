"""Step 7 - FastAPI scoring service. Loads the champion from the MLflow Model Registry.

    uvicorn crp.serving.app:app --port 8000

Endpoints
    GET  /health       liveness + loaded model version
    GET  /model        lineage: registry URI, version, feature version, data hash, cut-off
    POST /score        one applicant (JSON features) -> PD, decision, top reason codes (SHAP)
    POST /batch_score  CSV or Parquet upload -> CSV (default) or JSON scores
"""
from __future__ import annotations

import io
import logging
import time
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from crp.config import load_config
from crp.models.train import model_features, prepare_X

log = logging.getLogger("crp.serving")
MAX_BATCH_ROWS = 200_000


class ScoreRequest(BaseModel):
    applicant_id: int | None = Field(None, description="Optional id echoed back (e.g. SK_ID_CURR)")
    features: dict[str, Any] = Field(..., description="Feature name -> value; omitted features are treated as missing")


class ReasonCode(BaseModel):
    feature: str
    value: str | None
    impact: float = Field(..., description="SHAP contribution in log-odds; > 0 raises risk")


class ScoreResponse(BaseModel):
    applicant_id: int | None
    probability_of_default: float
    decision: str
    threshold: float
    missing_features: int
    reason_codes: list[ReasonCode]
    model_version: str


class ModelService:
    """Wraps the registered champion pipeline, its cut-off and a SHAP explainer."""

    def __init__(self, cfg: dict | None = None, pipe=None, threshold: float | None = None, version: str = "local"):
        self.cfg = cfg or load_config()
        self.feats, self.cats, _ = model_features(self.cfg)
        if pipe is None:
            mc = self.cfg["mlflow"]
            mlflow.set_tracking_uri(mc["tracking_uri"])
            uri = f"models:/{mc['registered_model']}@{mc['champion_alias']}"
            client = mlflow.MlflowClient()
            mv = client.get_model_version_by_alias(mc["registered_model"], mc["champion_alias"])
            pipe = mlflow.sklearn.load_model(uri)
            meta = mlflow.models.get_model_info(uri).metadata or {}
            threshold = float(meta["approval_threshold"])
            version = f"{mc['registered_model']}/v{mv.version}"
            self.lineage = {"uri": uri, **{k: meta.get(k) for k in ("feature_version", "data_hash", "git_sha")}}
        else:
            self.lineage = {"uri": "injected"}
        self.pipe, self.threshold, self.version = pipe, threshold, version
        self.explainer = None
        if "align" in getattr(pipe, "named_steps", {}):
            import shap
            self.explainer = shap.TreeExplainer(pipe.named_steps["model"])

    def check_columns(self, cols) -> None:
        unknown = sorted(set(cols) - set(self.feats) - {"SK_ID_CURR", "TARGET", "dataset"})
        if unknown:
            raise HTTPException(422, f"unknown features: {unknown[:10]}")

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict_proba(prepare_X(df, self.feats, self.cats))[:, 1]

    def reasons(self, df: pd.DataFrame, top: int = 5) -> list[dict]:
        if self.explainer is None:
            return []
        xa = self.pipe.named_steps["align"].transform(prepare_X(df, self.feats, self.cats))
        sv = self.explainer(xa).values
        v = sv[0] if sv.ndim == 2 else sv[0, :, 1]
        order = np.argsort(-np.abs(v))[:top]
        return [{"feature": xa.columns[i], "impact": round(float(v[i]), 4),
                 "value": None if pd.isna(xa.iloc[0, i]) else str(xa.iloc[0, i])} for i in order]


_service: ModelService | None = None


def get_service() -> ModelService:
    global _service
    if _service is None:
        _service = ModelService()
    return _service


app = FastAPI(title="Credit Risk Scoring API", version="1.0.0",
              description="Probability of default for Home Credit applicants, served from the MLflow registry.")


@app.middleware("http")
async def timing(request, call_next):
    t = time.perf_counter()
    resp = await call_next(request)
    resp.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - t) * 1000:.1f}"
    return resp


@app.get("/health")
def health(svc: ModelService = Depends(get_service)):
    return {"status": "ok", "model_version": svc.version}


@app.get("/model")
def model_info(svc: ModelService = Depends(get_service)):
    return {"model_version": svc.version, "threshold": svc.threshold, "n_features": len(svc.feats),
            "features": svc.feats, "approval_rate_target": svc.cfg["model"]["approval_rate"], **svc.lineage}


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest, svc: ModelService = Depends(get_service)):
    svc.check_columns(req.features)
    df = pd.DataFrame([req.features])
    pd_ = float(svc.predict(df)[0])
    return ScoreResponse(
        applicant_id=req.applicant_id, probability_of_default=round(pd_, 6),
        decision="decline" if pd_ > svc.threshold else "approve", threshold=round(svc.threshold, 6),
        missing_features=int(sum(1 for f in svc.feats if req.features.get(f) is None)),
        reason_codes=[ReasonCode(**r) for r in svc.reasons(df)], model_version=svc.version)


@app.post("/batch_score")
async def batch_score(file: UploadFile = File(...), format: str = Query("csv", pattern="^(csv|json)$"),
                      svc: ModelService = Depends(get_service)):
    raw = await file.read()
    name = (file.filename or "").lower()
    try:
        df = pd.read_parquet(io.BytesIO(raw)) if name.endswith(".parquet") else pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        raise HTTPException(400, f"could not parse file as CSV/Parquet: {e}") from e
    if df.empty:
        raise HTTPException(400, "empty file")
    if len(df) > MAX_BATCH_ROWS:
        raise HTTPException(413, f"max {MAX_BATCH_ROWS} rows per request")
    svc.check_columns(df.columns)
    pd_ = svc.predict(df)
    out = pd.DataFrame({"SK_ID_CURR": df["SK_ID_CURR"] if "SK_ID_CURR" in df else np.arange(len(df)),
                        "probability_of_default": pd_.round(6),
                        "decision": np.where(pd_ > svc.threshold, "decline", "approve")})
    if format == "json":
        return {"model_version": svc.version, "rows": len(out), "approval_rate": float((out.decision == "approve").mean()),
                "scores": out.to_dict("records")}
    buf = io.StringIO()
    out.to_csv(buf, index=False)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=scores.csv",
                                      "X-Model-Version": svc.version})
