"""API tests against a real champion trained + registered on synthetic data (tmp MLflow)."""
import copy
import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from crp.features.build import build_features, load_features
from crp.serving.app import ModelService, app, get_service


@pytest.fixture(scope="module")
def client(synth_cfg):
    from crp.models.train import train_all
    cfg = copy.deepcopy(synth_cfg)
    cfg["model"]["lightgbm"].update(n_estimators=60, early_stopping_rounds=20)
    build_features(cfg, force=True)
    res = train_all(cfg)
    svc = ModelService(cfg)                     # real registry load path (models:/...@champion)
    app.dependency_overrides[get_service] = lambda: svc
    yield TestClient(app), cfg, res
    app.dependency_overrides.clear()


def test_health_and_model_info(client):
    c, cfg, res = client
    assert c.get("/health").json()["status"] == "ok"
    info = c.get("/model").json()
    assert info["model_version"].endswith(f"v{res['registered_version']}")
    assert info["threshold"] == pytest.approx(res[res["champion"]]["approval_threshold"])
    assert info["feature_version"] == cfg["features"]["version"] and info["n_features"] == 74


def test_score_one_applicant_matches_batch(client):
    c, cfg, _ = client
    row = load_features(cfg).query("dataset == 'test'").iloc[0]
    feats = {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
             for k, v in row.drop(["TARGET", "dataset", "SK_ID_CURR"]).items()}
    r = c.post("/score", json={"applicant_id": int(row.SK_ID_CURR), "features": feats})
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 <= body["probability_of_default"] <= 1
    assert body["decision"] in ("approve", "decline")
    assert body["applicant_id"] == int(row.SK_ID_CURR)
    assert "X-Process-Time-ms" in r.headers
    # same applicant through /batch_score gives the same PD
    buf = io.BytesIO()
    load_features(cfg).query("dataset == 'test'").head(3).drop(columns=["TARGET", "dataset"]).to_parquet(buf)
    b = c.post("/batch_score?format=json", files={"file": ("x.parquet", buf.getvalue())}).json()
    assert b["rows"] == 3
    assert b["scores"][0]["probability_of_default"] == pytest.approx(body["probability_of_default"], abs=1e-6)


def test_sparse_payload_scores_and_counts_missing(client):
    c, _, _ = client
    r = c.post("/score", json={"features": {"ext_source_mean": 0.2, "contract_type": "Cash loans"}})
    assert r.status_code == 200 and r.json()["missing_features"] == 72


def test_unknown_feature_rejected(client):
    c, _, _ = client
    r = c.post("/score", json={"features": {"ext_sorce_mean": 0.2}})
    assert r.status_code == 422 and "ext_sorce_mean" in r.text


def test_batch_csv_roundtrip_and_bad_file(client):
    c, cfg, _ = client
    df = load_features(cfg).query("dataset == 'test'").head(10).drop(columns=["TARGET", "dataset"])
    r = c.post("/batch_score", files={"file": ("x.csv", df.to_csv(index=False))})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    out = pd.read_csv(io.StringIO(r.text))
    assert len(out) == 10 and set(out.decision) <= {"approve", "decline"}
    assert c.post("/batch_score", files={"file": ("x.csv", "")}).status_code == 400
