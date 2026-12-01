"""Step 5 - applicant embeddings: a small PyTorch autoencoder over the numeric features.

Preprocessing: a quantile transform to N(0,1) on the raw values (NaN passes through) so
heavy-tailed amounts don't dominate the loss, then impute 0 (= the median in normal space) and
append 0/1 missing indicators (absence of history is information). Indicators are added *after*
the transform on purpose: quantile-transforming a binary column stretches it to +-5.2.
The encoder is trained on the train split only, without the target. Artefacts are versioned
under models/embeddings/v<version>/ and logged to MLflow.
"""
from __future__ import annotations

import logging
import time

import joblib
import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from torch import nn

from crp.config import ensure_dir, load_config, p, read_json, set_seed, write_json
from crp.features.build import load_features
from crp.features.registry import feature_names
from crp.split import labelled_splits

log = logging.getLogger(__name__)


class AutoEncoder(nn.Module):
    def __init__(self, n_in: int, hidden: list[int], dim: int):
        super().__init__()
        enc, d = [], n_in
        for h in hidden:
            enc += [nn.Linear(d, h), nn.GELU()]
            d = h
        self.encoder = nn.Sequential(*enc, nn.Linear(d, dim))
        dec, d = [], dim
        for h in reversed(hidden):
            dec += [nn.Linear(d, h), nn.GELU()]
            d = h
        self.decoder = nn.Sequential(*dec, nn.Linear(d, n_in))

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


def make_preprocessor(seed: int) -> Pipeline:
    return Pipeline([("qt", QuantileTransformer(n_quantiles=500, output_distribution="normal",
                                                subsample=200_000, random_state=seed)),
                     ("impute", SimpleImputer(strategy="constant", fill_value=0.0, add_indicator=True))])


def emb_dir(cfg: dict):
    return p(cfg, "models", "embeddings", f"v{cfg['embeddings']['version']}")


def train_embeddings(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    ec = cfg["embeddings"]
    set_seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    feats = feature_names(dtype="numeric")
    splits = labelled_splits(load_features(cfg), cfg)
    pre = make_preprocessor(cfg["seed"]).fit(splits["train"][feats].astype(float))
    Xtr = torch.tensor(pre.transform(splits["train"][feats].astype(float)), dtype=torch.float32)
    Xva = torch.tensor(pre.transform(splits["val"][feats].astype(float)), dtype=torch.float32)
    model = AutoEncoder(Xtr.shape[1], ec["hidden"], ec["dim"])
    opt = torch.optim.Adam(model.parameters(), lr=ec["lr"])
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(cfg["seed"])
    history, best, best_state = [], float("inf"), None
    t = time.time()
    for epoch in range(ec["epochs"]):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen)
        tot = 0.0
        for i in range(0, len(Xtr), ec["batch_size"]):
            xb = Xtr[perm[i:i + ec["batch_size"]]]
            opt.zero_grad()
            loss = loss_fn(model(xb)[0], xb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(Xva)[0], Xva).item()
        history.append({"epoch": epoch + 1, "train_mse": tot / len(Xtr), "val_mse": val})
        if val < best:
            best, best_state = val, {k: v.clone() for k, v in model.state_dict().items()}
        log.info("epoch %2d train %.4f val %.4f", epoch + 1, tot / len(Xtr), val)
    model.load_state_dict(best_state)
    out = ensure_dir(emb_dir(cfg))
    torch.save(model.state_dict(), out / "encoder.pt")
    joblib.dump(pre, out / "preprocessor.joblib")
    fv = cfg["features"]["version"]
    manifest = {"embedding_version": ec["version"], "feature_version": fv,
                "data_hash": read_json(p(cfg, "features", f"v{fv}", "manifest.json"))["data_hash"],
                "n_inputs": int(Xtr.shape[1]), "input_features": feats, "dim": ec["dim"], "hidden": ec["hidden"],
                "epochs": ec["epochs"], "best_val_mse": best, "train_seconds": round(time.time() - t, 1),
                "history": history}
    write_json(manifest, out / "manifest.json")
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"] + "-embeddings")
    with mlflow.start_run(run_name=f"autoencoder-v{ec['version']}"):
        mlflow.log_params({k: ec[k] for k in ("dim", "epochs", "batch_size", "lr")} | {"hidden": str(ec["hidden"]),
                          "n_inputs": int(Xtr.shape[1]), "feature_version": fv})
        mlflow.set_tags({"embedding_version": ec["version"], "data_hash": manifest["data_hash"]})
        for h in history:
            mlflow.log_metrics({"train_mse": h["train_mse"], "val_mse": h["val_mse"]}, step=h["epoch"])
        mlflow.log_artifacts(str(out), artifact_path="embedding")
    return manifest


class Embedder:
    """Load a versioned encoder and turn feature rows into L2-normalised embeddings."""

    def __init__(self, cfg: dict):
        d = emb_dir(cfg)
        self.manifest = read_json(d / "manifest.json")
        self.pre = joblib.load(d / "preprocessor.joblib")
        self.model = AutoEncoder(self.manifest["n_inputs"], self.manifest["hidden"], self.manifest["dim"])
        self.model.load_state_dict(torch.load(d / "encoder.pt", weights_only=True))
        self.model.eval()
        self.features = self.manifest["input_features"]

    def embed(self, df: pd.DataFrame) -> np.ndarray:
        X = df.reindex(columns=self.features).apply(pd.to_numeric, errors="coerce").astype(float)
        with torch.no_grad():
            z = self.model.encoder(torch.tensor(self.pre.transform(X), dtype=torch.float32)).numpy()
        return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)


if __name__ == "__main__":
    train_embeddings()
